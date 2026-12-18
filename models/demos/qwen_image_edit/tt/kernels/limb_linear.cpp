// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Two-limb linear y = hi @ w + lo @ w in one program: per work unit (mb row tiles held in cb 0 with both limbs'
// full K) and output block (mb x nb tiles), every K chunk of the multicast weight (cb 1) is multiplied by both
// limbs, each into its own float32 DEST tiles (hi: tile i, lo: tile mb * nb + i), so the weight is streamed once
// for both limbs and each product's whole K reduction stays in DEST in K order -- the fp32 sum the stock matmul
// forms (its partial reloads are UnpackToDestFp32, exact). The two products are then added with the SFPU
// float32 add (round to nearest even), the add of the separate-matmul path, so the result is the same. With a
// bias (has_bias), the block's float32 bias tiles (cb 2, the bias row replicated over a tile's rows) are then
// unpacked to DEST as float32 and added the same way: (hi @ w + lo @ w) + b, the separate bias add's order.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t mb = get_compile_time_arg_val(2);
    constexpr uint32_t nb = get_compile_time_arg_val(3);
    constexpr uint32_t kc = get_compile_time_arg_val(4);
    constexpr uint32_t units = get_compile_time_arg_val(5);
    constexpr bool has_bias = get_compile_time_arg_val(6) != 0;
    constexpr bool hi_only = get_compile_time_arg_val(7) != 0;  // lo is known zero: hi @ w only (hi @ w + 0 exactly)
    // gelu_out: gelu_tanh of the (biased) float32 sum in DEST, packed to a bf16 cb 16 (the packer's narrowing: the
    // hi limb kernels/gelu_hi_bf16.cpp makes of the float32 output)
    constexpr bool gelu_out = get_compile_time_arg_val(8) != 0;
    // hi_only: one matmul_block per K tile over the mb x nb output block (srcA / srcB reuse) instead of one
    // matmul_tiles per output tile; every DEST tile still takes its products K tile by K tile in the same order
    constexpr bool block = hi_only && get_compile_time_arg_val(9) != 0;
    // weight-stationary (hi_only, block, kc == Kt, no bias / GELU): all units' hi rows resident in cb 0, each column
    // block's weight chunk applied to every unit before the next chunk (the weight streamed once, not once per unit)
    constexpr bool wstat = block && get_compile_time_arg_val(10) != 0;

    constexpr uint32_t cb_a = 0;
    constexpr uint32_t cb_w = 1;
    constexpr uint32_t cb_bias = 2;
    constexpr uint32_t cb_out = 16;
    CircularBuffer a(cb_a);
    CircularBuffer w(cb_w);
    CircularBuffer out(cb_out);
    CircularBuffer bias(cb_bias);

    constexpr uint32_t lo_dst = mb * nb;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_w, cb_out);
    if constexpr (wstat) {
        a.wait_front(units * mb * Kt);
        for (uint32_t nblk = 0; nblk < Nt / nb; ++nblk) {
            w.wait_front(Kt * nb);
            for (uint32_t u = 0; u < units; ++u) {
                matmul_block_init(cb_a, cb_w, 0, nb, mb, Kt);
                tile_regs_acquire();
                for (uint32_t kt = 0; kt < Kt; ++kt) {
                    matmul_block(cb_a, cb_w, u * mb * Kt + kt, kt * nb, 0, false, nb, mb, Kt);
                }
                tile_regs_commit();
                tile_regs_wait();
                out.reserve_back(mb * nb);
                for (uint32_t i = 0; i < mb * nb; ++i) {
                    pack_tile(i, cb_out);
                }
                tile_regs_release();
                out.push_back(mb * nb);
            }
            w.pop_front(Kt * nb);
        }
        a.pop_front(units * mb * Kt);
        return;
    }
    for (uint32_t u = 0; u < units; ++u) {
        a.wait_front(2 * mb * Kt);
        for (uint32_t nblk = 0; nblk < Nt / nb; ++nblk) {
            if constexpr (block) {
                matmul_block_init(cb_a, cb_w, 0, nb, mb, Kt);
            } else {
                matmul_init(cb_a, cb_w, 0);
            }
            tile_regs_acquire();
            for (uint32_t kch = 0; kch < Kt / kc; ++kch) {
                w.wait_front(kc * nb);
                for (uint32_t kk = 0; kk < kc; ++kk) {
                    const uint32_t kt = kch * kc + kk;
                    if constexpr (block) {
                        matmul_block(cb_a, cb_w, kt, kk * nb, 0, false, nb, mb, Kt);
                        continue;
                    }
                    for (uint32_t r = 0; r < mb; ++r) {
                        for (uint32_t c = 0; c < nb; ++c) {
                            matmul_tiles(cb_a, cb_w, r * Kt + kt, kk * nb + c, r * nb + c);
                            if constexpr (!hi_only) {
                                matmul_tiles(cb_a, cb_w, (mb + r) * Kt + kt, kk * nb + c, lo_dst + r * nb + c);
                            }
                        }
                    }
                }
                w.pop_front(kc * nb);
            }
            if constexpr (!hi_only) {
                add_binary_tile_init();
                for (uint32_t i = 0; i < mb * nb; ++i) {
                    add_binary_tile<ckernel::DstRoundingMode::NearestEven>(i, lo_dst + i, i);
                }
            }
            if constexpr (has_bias) {
                bias.wait_front(nb);
                reconfig_data_format_srca(cb_w, cb_bias);
                copy_init(cb_bias);
                for (uint32_t r = 0; r < mb; ++r) {
                    for (uint32_t c = 0; c < nb; ++c) {
                        copy_tile(cb_bias, c, lo_dst + r * nb + c);
                    }
                }
                add_binary_tile_init();
                for (uint32_t i = 0; i < mb * nb; ++i) {
                    add_binary_tile<ckernel::DstRoundingMode::NearestEven>(i, lo_dst + i, i);
                }
                bias.pop_front(nb);
                reconfig_data_format_srca(cb_bias, cb_w);
            }
            if constexpr (gelu_out) {
                gelu_tanh_tile_init();
                for (uint32_t i = 0; i < mb * nb; ++i) {
                    gelu_tanh_tile(i);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            out.reserve_back(mb * nb);
            for (uint32_t i = 0; i < mb * nb; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            out.push_back(mb * nb);
        }
        a.pop_front(2 * mb * Kt);
    }
}
