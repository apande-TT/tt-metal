// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The precise RMSNorm's tail (rms_apply.cpp, per-row weight) fused into the rotate_half RoPE + bf16 limb split
// (rope_split_bf16.cpp). A work unit is one tile row of x [B, H, S, D] (Dt tiles); its tiles are taken in pairs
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
// kept on cb 1 for the broadcast: x is read once. Tiles arrive on cb 0 a row (Dt) at a time, and on cb 2 in sixes
// per pair: w_c, w_c', cos_c, sin_c, cos_c', sin_c'. The row's Dt hi / lo tiles are packed in column order
// (pack_tile<true>) and pushed together.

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
#include "round_bf16_packer.h"

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    constexpr uint32_t Dt = get_compile_time_arg_val(0);
    constexpr uint32_t inv_w_bits = get_compile_time_arg_val(1);  // float32 bits of 1 / D
    constexpr uint32_t eps_bits = get_compile_time_arg_val(2);    // float32 bits of eps
    constexpr bool row_w = get_compile_time_arg_val(3) != 0;      // w a [1, D] row (row broadcast), else per-row
    constexpr bool split = get_compile_time_arg_val(4) != 0;      // the bf16 limbs, else the float32 RoPE output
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
    for (uint32_t r = 0; r < num_rows; ++r) {
        x.wait_front(Dt);
        // the row scale, as rms_scale.cpp (the row's tiles read in place from cb_x: G per step, same fold order)
        tile_regs_acquire();
        reconfig_data_format_srca(cb_x);
        for (uint32_t wt = 0; wt < Dt; wt += G) {
            const uint32_t d = wt == 0 ? 0 : 1;
            copy_init(cb_x);
            for (uint32_t i = 0; i < G; ++i) {
                copy_tile(cb_x, wt + i, d + i);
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

        rs.wait_front(1);
        hi.reserve_back(Dt);
        if constexpr (split) {
            lo.reserve_back(Dt);
        }
        for (uint32_t j = 0; j < half; ++j) {
            tab.wait_front(6);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_rs);
            unary_bcast_init<ckernel::BroadcastType::COL>(cb_rs);
            unary_bcast<ckernel::BroadcastType::COL>(cb_rs, 0, 0);
            reconfig_data_format_srca(cb_x);
            // xn_c in DEST 1, xn_c' in DEST 2
            copy_init(cb_x);
            copy_tile(cb_x, j, 1);
            copy_tile(cb_x, j + half, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 0, 1);
            mul_binary_tile(2, 0, 2);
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
            mul_binary_tile_init();
            mul_binary_tile(1, 3, 1);
            mul_binary_tile(2, 4, 2);
            // the tables: cos_c 3, sin_c 4, cos_c' 5, sin_c' 6
            copy_init(cb_tab);
            copy_tile(cb_tab, 2, 3);
            copy_tile(cb_tab, 3, 4);
            copy_tile(cb_tab, 4, 5);
            copy_tile(cb_tab, 5, 6);
            // y_c' = xn_c' * cos_c' + xn_c * sin_c' (5), before xn_c' is negated in place for y_c
            mul_binary_tile_init();
            mul_binary_tile(2, 5, 5);
            mul_binary_tile(1, 6, 6);
            add_binary_tile_init();
            add_binary_tile<ckernel::DstRoundingMode::NearestEven>(5, 6, 5);
            // y_c = xn_c * cos_c + (-xn_c') * sin_c (3)
            negative_tile_init();
            negative_tile(2);
            mul_binary_tile_init();
            mul_binary_tile(1, 3, 3);
            mul_binary_tile(2, 4, 4);
            add_binary_tile_init();
            add_binary_tile<ckernel::DstRoundingMode::NearestEven>(3, 4, 3);
            if constexpr (!split) {  // the float32 RoPE output: y_c 3, y_c' 5
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(3, cb_hi, j);
                pack_tile<true>(5, cb_hi, j + half);
                tile_regs_release();
                tab.pop_front(6);
                continue;
            }
            // the limbs: hi_c 4, lo_c 3; hi_c' 6, lo_c' 5
            copy_dest_values_init();
            copy_dest_values<DataFormat::Float32>(3, 4);
            copy_dest_values<DataFormat::Float32>(5, 6);
            round_bf16_packer_tile_init();
            round_bf16_packer_tile(4);
            round_bf16_packer_tile(6);
            sub_binary_tile_init();
            sub_binary_tile<ckernel::DstRoundingMode::NearestEven>(3, 4, 3);
            sub_binary_tile<ckernel::DstRoundingMode::NearestEven>(5, 6, 5);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_hi);
            pack_tile<true>(4, cb_hi, j);
            pack_tile<true>(6, cb_hi, j + half);
            pack_reconfig_data_format(cb_lo);
            pack_tile<true>(3, cb_lo, j);
            pack_tile<true>(5, cb_lo, j + half);
            tile_regs_release();
            tab.pop_front(6);
        }
        hi.push_back(Dt);
        if constexpr (split) {
            lo.push_back(Dt);
        }
        rs.pop_front(1);
        x.pop_front(Dt);
    }
}
