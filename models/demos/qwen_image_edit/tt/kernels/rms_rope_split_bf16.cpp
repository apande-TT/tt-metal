// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The precise RMSNorm's tail (rms_apply.cpp, per-row weight) fused into the rotate_half RoPE + bf16 limb split
// (rope_split_bf16.cpp). A work unit is one table row (b, st): the H heads' tile rows of x [B, H, S, D] (Dt tiles
// each) that share the w / cos / sin tiles, which are read once per unit. A row's tiles are taken in pairs
// (c, c' = c + Dt / 2), the two halves rotate_half swaps, so each tile is normalised once and used by both outputs:
//   xn_c  = (x_c  * bcast_col(rs)) * w_c       rms_apply's two float32 SFPU multiplies
//   xn_c' = (x_c' * bcast_col(rs)) * w_c'
//   y_c   = xn_c  * cos_c  + (-xn_c') * sin_c   rope_split_bf16: mul, negative, mul, add<NearestEven>
//   y_c'  = xn_c' * cos_c' + xn_c * sin_c'
//   hi = bf16(y) (round_bf16_packer), lo = bf16(y - hi)
// The same float32 values reach the same SFPU ops as rms_apply + rope_split_bf16, so the limbs are bit-identical,
// without the normalised q / k's float32 tensor written and read back. Seven DEST tiles: dst_full_sync_en.
// row_w: w is a [1, D] row, row-broadcast (unary_bcast<ROW>, as rms_apply's row_w = 0 case). split = 0: the float32
// RoPE output (rope_swap.cpp's y) is packed to cb 16 instead of the limbs (cb 16 / 17).
// The row scale rs = rsqrt(mean(x * x) + eps) is made first from the same row tiles, as rms_scale.cpp makes it, and
// kept on cb 1 (one tile per head) for the broadcast: x is read once. Tiles arrive on cb 0 a unit (H x Dt) at a time,
// and on cb 2 in sixes per pair: w_c, w_c', cos_c, sin_c, cos_c', sin_c'. The unit's H x Dt hi / lo tiles are packed
// head by head in column order (pack_tile<true>) and pushed together (writer_rms_rope.cpp places them).

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "rms_rope_sfpu.h"

void kernel_main() {
    const uint32_t num_units = get_arg_val<uint32_t>(0);
    constexpr uint32_t Dt = get_compile_time_arg_val(0);
    constexpr uint32_t inv_w_bits = get_compile_time_arg_val(1);  // float32 bits of 1 / D
    constexpr uint32_t eps_bits = get_compile_time_arg_val(2);    // float32 bits of eps
    constexpr bool row_w = get_compile_time_arg_val(3) != 0;      // w a [1, D] row (row broadcast), else per-row
    constexpr bool split = get_compile_time_arg_val(4) != 0;      // the bf16 limbs, else the float32 RoPE output
    constexpr uint32_t H = get_compile_time_arg_val(5);           // heads sharing a unit's table tiles
    constexpr uint32_t HD = H * Dt;
    constexpr uint32_t half = Dt / 2;
    constexpr uint32_t G = Dt % 2 == 0 ? 2 : 1;

    constexpr uint32_t cb_x = 0;
    constexpr uint32_t cb_rs = 1;
    constexpr uint32_t cb_tab = 2;
    constexpr uint32_t cb_hi = 16;
    constexpr uint32_t cb_lo = 17;
    CircularBuffer x(cb_x);
    CircularBuffer rs(cb_rs);
    CircularBuffer tab(cb_tab);
    CircularBuffer hi(cb_hi);
    CircularBuffer lo(cb_lo);

    compute_kernel_hw_startup(cb_x, cb_hi);
    for (uint32_t u = 0; u < num_units; ++u) {
        x.wait_front(HD);
        for (uint32_t h = 0; h < H; ++h) {
        // head h's row scale, as rms_scale.cpp (the row's tiles read in place from cb_x: G per step, same fold order)
        tile_regs_acquire();
        reconfig_data_format_srca(cb_x);
        for (uint32_t wt = 0; wt < Dt; wt += G) {
            const uint32_t d = wt == 0 ? 0 : 1;
            copy_init(cb_x);
            for (uint32_t i = 0; i < G; ++i) {
                copy_tile(cb_x, h * Dt + wt + i, d + i);
            }
            square_tile_init();
            for (uint32_t i = 0; i < G; ++i) {
                square_tile(d + i);
            }
            add_binary_tile_init();
            for (uint32_t i = wt == 0 ? 1 : 0; i < G; ++i) {
                add_binary_tile(0, d + i, 0);
            }
        }
        sfpu_reduce_init<ckernel::PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<ckernel::PoolType::SUM, DataFormat::Float32, ckernel::ReduceDim::REDUCE_ROW>(0, 1, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_w_bits);
        fill_tile_init();
        fill_tile_bitcast(1, eps_bits);
        add_binary_tile_init();
        add_binary_tile<ckernel::DstRoundingMode::NearestEven>(0, 1, 0);
        rsqrt_tile_init();
        rsqrt_tile<RsqrtMode::Default>(0);
        tile_regs_commit();
        rs.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_rs);
        pack_tile(0, cb_rs);
        tile_regs_release();
        rs.push_back(1);
        }

        rs.wait_front(H);
        hi.reserve_back(HD);
        if constexpr (split) {
            lo.reserve_back(HD);
        }
        for (uint32_t j = 0; j < half; ++j) {
            tab.wait_front(6);
            for (uint32_t h = 0; h < H; ++h) {
            const uint32_t o = h * Dt;  // head h's tiles in the unit
            tile_regs_acquire();
            reconfig_data_format_srca(cb_rs);
            unary_bcast_init<ckernel::BroadcastType::COL>(cb_rs);
            unary_bcast<ckernel::BroadcastType::COL>(cb_rs, h, 0);
            reconfig_data_format_srca(cb_x);
            // x_c 1, x_c' 2, their weight tiles 3 / 4 -> xn_c 1, xn_c' 2 (one SFPU pass: rms_rope_sfpu.h)
            copy_init(cb_x);
            copy_tile(cb_x, o + j, 1);
            copy_tile(cb_x, o + j + half, 2);
            if constexpr (row_w) {  // rms_apply's row broadcast of a [1, D] weight
                reconfig_data_format_srca(cb_tab);
                unary_bcast_init<ckernel::BroadcastType::ROW>(cb_tab);
                unary_bcast<ckernel::BroadcastType::ROW>(cb_tab, 0, 3);
                unary_bcast<ckernel::BroadcastType::ROW>(cb_tab, 1, 4);
            } else {
                copy_init(cb_tab);
                copy_tile(cb_tab, 0, 3);
                copy_tile(cb_tab, 1, 4);
            }
            rms_rope_sfpu_init();
            rms_norm_pair_tile();
            // the tables: cos_c 3, sin_c 4, cos_c' 5, sin_c' 6 -> the RoPE (and limbs) in one SFPU pass
            reconfig_data_format_srca(cb_tab);
            copy_init(cb_tab);
            copy_tile(cb_tab, 2, 3);
            copy_tile(cb_tab, 3, 4);
            copy_tile(cb_tab, 4, 5);
            copy_tile(cb_tab, 5, 6);
            rms_rope_sfpu_init();
            rope_pair_tile<split>();
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (split) {  // hi_c 3, lo_c 4, hi_c' 5, lo_c' 6
                pack_reconfig_data_format(cb_hi);
                pack_tile<true>(3, cb_hi, o + j);
                pack_tile<true>(5, cb_hi, o + j + half);
                pack_reconfig_data_format(cb_lo);
                pack_tile<true>(4, cb_lo, o + j);
                pack_tile<true>(6, cb_lo, o + j + half);
            } else {  // y_c 3, y_c' 5
                pack_tile<true>(3, cb_hi, o + j);
                pack_tile<true>(5, cb_hi, o + j + half);
            }
            tile_regs_release();
            }
            tab.pop_front(6);
        }
        hi.push_back(HD);
        if constexpr (split) {
            lo.push_back(HD);
        }
        rs.pop_front(H);
        x.pop_front(HD);
    }
}
