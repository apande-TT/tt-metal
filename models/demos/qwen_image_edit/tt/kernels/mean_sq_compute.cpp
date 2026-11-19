// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// ttnn.mean(ttnn.multiply(x, x), dim=-1, keepdim=True) for float32 x (fp32 DEST, accurate) in one pass, per tile row:
// x * x with binary_ng's float32 SFPU multiply (mul_binary_tile), the squares folded across the row's Ct tiles with
// add_binary_tile in column order, the intra-tile row sum sfpu_reduce<SUM, Float32, REDUCE_ROW>, then the post-multiply
// by 1/D (mul_unary_tile) -- the sequence ttnn's accurate fp32 SFPU mean runs (reduce_helpers_compute.inl: AVG
// lowered to SUM + post-mul). Bit-identical. c_0 x tiles in, c_16 one output tile per tile row.
// Compile-time: Ct, the 1/D float32 bits. Runtime: num_rows.

#include <cstdint>

#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    constexpr uint32_t ct = get_compile_time_arg_val(0);
    constexpr uint32_t inv_d_bits = get_compile_time_arg_val(1);
    constexpr uint32_t cb_x = 0, cb_out = 16;
    constexpr uint32_t ACC = 0, WORK = 1;

    compute_kernel_hw_startup(cb_x, cb_out);
    for (uint32_t r = 0; r < num_rows; ++r) {
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        for (uint32_t c = 0; c < ct; ++c) {
            cb_wait_front(cb_x, 1);
            copy_init(cb_x);
            if (c == 0) {
                copy_tile(cb_x, 0, ACC);
                mul_binary_tile_init();
                mul_binary_tile(ACC, ACC, ACC);  // x * x
            } else {
                copy_tile(cb_x, 0, WORK);
                mul_binary_tile_init();
                mul_binary_tile(WORK, WORK, WORK);  // x * x
                add_binary_tile_init();
                add_binary_tile(ACC, WORK, ACC);  // fold
            }
            cb_pop_front(cb_x, 1);
        }
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(ACC, 1, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(ACC, inv_d_bits);  // the mean's post-multiply
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(ACC, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
}
