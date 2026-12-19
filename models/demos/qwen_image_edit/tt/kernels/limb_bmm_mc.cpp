// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of the multicast precise limb batched matmul (limb_bmm.fused_limb_bmm_mcast):
// y = ah @ bh + ah @ bl + al @ bh in float32. Per round this core owns R output tile rows x all Nt columns
// (R * Nt <= 8: full-sync float32 DEST). Each output tile has ONE DEST accumulator that its three products
// accumulate into, K tile by K tile, over the whole K (HiFi4); K arrives in chunks of KC tiles:
//   cb 0 (this core's reader, from DRAM): row j: ah[kk] at (2 * j) * KC + kk, al[kk] at (2 * j + 1) * KC + kk;
//   cb 1 (multicast by the group's sender): bh[kk, nt] at kk * Nt + nt, bl[kk, nt] at (KC + kk) * Nt + nt.
// The round's R * Nt tiles are packed once at the end (tile j * Nt + nt).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t R = get_compile_time_arg_val(2);
    constexpr uint32_t KC = get_compile_time_arg_val(3);
    constexpr uint32_t rounds = get_compile_time_arg_val(4);
    // 0: the al @ bh product is dropped (a's lo limb below the product's rounding, e.g. softmax P in [0, 1] whose lo
    // limb is ~2^-9 of it: P @ V as bf16 P, as stock attention runs it); 1: all three products
    constexpr uint32_t A_LO = get_compile_time_arg_val(5);
    // 0: the ah @ bl product is dropped too (b's lo limb neither multicast nor read): bf16 a @ bf16 b
    constexpr uint32_t B_LO = get_compile_time_arg_val(6);
    // 1: matmul_block over the round's R x Nt block per K tile (srcA / srcB reuse); 0: one matmul_tiles per tile
    constexpr uint32_t BLOCK = get_compile_time_arg_val(7);
    // 1: each output row j of a round is multiplied by its float32 factor tile (cb 3, column 0: broadcast over the
    // row's columns) -- the round packed unscaled to cb 24, then copied back to DEST with the factor beside it and
    // multiplied with mul_binary_tile, ttnn.multiply(y, scale)'s float32 SFPU multiply on the same operands
    constexpr uint32_t SCALE = get_compile_time_arg_val(8);
    // b tiles per multicast chunk (both limbs only when B_LO: the lo half is not allocated otherwise)
    constexpr uint32_t BCH = (B_LO ? 2 : 1) * KC * Nt;
    constexpr uint32_t cb_scale = 3;
    constexpr uint32_t cb_raw = 24;

    constexpr uint32_t cb_a = 0;
    constexpr uint32_t cb_b = 1;
    constexpr uint32_t cb_out = 16;
    CircularBuffer a(cb_a);
    CircularBuffer b(cb_b);
    CircularBuffer out(cb_out);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_out);

    for (uint32_t r = 0; r < rounds; ++r) {
        if constexpr (SCALE) {
            if (r > 0) {
                reconfig_data_format(cb_b, cb_a);  // back from the scale pass's float32 operands
            }
        }
        tile_regs_acquire();
        fill_tile_init();
        for (uint32_t d = 0; d < R * Nt; ++d) {
            fill_tile(d, 0.0f);
        }
        if constexpr (BLOCK) {
            // one R x Nt block per K tile: a's R rows (stride 2 * KC in cb 0) x b's Nt columns, srcA/srcB reused across
            // the block; every DEST tile still takes its products K tile by K tile in the same order
            matmul_block_init(cb_a, cb_b, 0, Nt, R, 2 * KC);
        } else {
            matmul_init(cb_a, cb_b, 0);
        }
        for (uint32_t k0 = 0; k0 < Kt; k0 += KC) {
            a.wait_front(2 * R * KC);
            b.wait_front(BCH);
            if constexpr (BLOCK) {
                for (uint32_t kk = 0; kk < KC; ++kk) {
                    matmul_block(cb_a, cb_b, kk, kk * Nt, 0, false, Nt, R, 2 * KC);  // ah @ bh
                    if constexpr (B_LO) {
                        matmul_block(cb_a, cb_b, kk, (KC + kk) * Nt, 0, false, Nt, R, 2 * KC);  // ah @ bl
                    }
                    if constexpr (A_LO) {
                        matmul_block(cb_a, cb_b, KC + kk, kk * Nt, 0, false, Nt, R, 2 * KC);  // al @ bh
                    }
                }
            } else {
                for (uint32_t j = 0; j < R; ++j) {
                    const uint32_t ah = 2 * j * KC;
                    const uint32_t al = ah + KC;
                    for (uint32_t nt = 0; nt < Nt; ++nt) {
                        const uint32_t d = j * Nt + nt;
                        for (uint32_t kk = 0; kk < KC; ++kk) {
                            const uint32_t bh = kk * Nt + nt;
                            matmul_tiles(cb_a, cb_b, ah + kk, bh, d);  // ah @ bh
                            if constexpr (B_LO) {
                                matmul_tiles(cb_a, cb_b, ah + kk, KC * Nt + bh, d);  // ah @ bl
                            }
                            if constexpr (A_LO) {
                                matmul_tiles(cb_a, cb_b, al + kk, bh, d);  // al @ bh
                            }
                        }
                    }
                }
            }
            a.pop_front(2 * R * KC);
            b.pop_front(BCH);
        }
        tile_regs_commit();
        if constexpr (SCALE) {
            CircularBuffer raw(cb_raw);
            CircularBuffer sc(cb_scale);
            raw.reserve_back(R * Nt);
            tile_regs_wait();
            for (uint32_t d = 0; d < R * Nt; ++d) {
                pack_tile(d, cb_raw);
            }
            tile_regs_release();
            raw.push_back(R * Nt);
            raw.wait_front(R * Nt);
            sc.wait_front(R);
            reconfig_data_format(cb_raw, cb_raw);
            for (uint32_t j = 0; j < R; ++j) {
                tile_regs_acquire();
                copy_init(cb_raw);
                for (uint32_t nt = 0; nt < Nt; ++nt) {
                    copy_tile(cb_raw, j * Nt + nt, nt);
                }
                unary_bcast_init<ckernel::BroadcastType::COL>(cb_scale);
                unary_bcast<ckernel::BroadcastType::COL>(cb_scale, j, Nt);
                mul_binary_tile_init();
                for (uint32_t nt = 0; nt < Nt; ++nt) {
                    mul_binary_tile(nt, Nt, nt);
                }
                tile_regs_commit();
                out.reserve_back(Nt);
                tile_regs_wait();
                for (uint32_t nt = 0; nt < Nt; ++nt) {
                    pack_tile(nt, cb_out);
                }
                tile_regs_release();
                out.push_back(Nt);
            }
            raw.pop_front(R * Nt);
            sc.pop_front(R);
        } else {
            out.reserve_back(R * Nt);
            tile_regs_wait();
            for (uint32_t d = 0; d < R * Nt; ++d) {
                pack_tile(d, cb_out);
            }
            tile_regs_release();
            out.push_back(R * Nt);
        }
    }
}
