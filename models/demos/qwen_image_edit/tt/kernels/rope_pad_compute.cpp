// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The vision attention's padded rotary embedding in one pass: o = add(multiply(x, cos), multiply(rot, sin)) per tile,
// rot = rotate_half_padded(x) formed by rope_pad_reader.cpp -- the same SFPU float32 multiplies and add in the same
// order, so bit-identical to the ttnn spelling. Runtime: row count, Dt.

#include <cstdint>

#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    const uint32_t rows = get_arg_val<uint32_t>(0);
    const uint32_t dt = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_x = 0, cb_c = 1, cb_s = 2, cb_r = 3, cb_out = 16;
    constexpr uint32_t X = 0, C = 1, R = 2, S = 3;

    compute_kernel_hw_startup(cb_x, cb_out);
    for (uint32_t g = 0; g < rows; ++g) {
        cb_wait_front(cb_x, dt);
        cb_wait_front(cb_c, dt);
        cb_wait_front(cb_s, dt);
        cb_wait_front(cb_r, dt);
        for (uint32_t c = 0; c < dt; ++c) {
            cb_reserve_back(cb_out, 1);
            tile_regs_acquire();
            copy_init(cb_x);
            copy_tile(cb_x, c, X);
            copy_init(cb_c);
            copy_tile(cb_c, c, C);
            copy_init(cb_r);
            copy_tile(cb_r, c, R);
            copy_init(cb_s);
            copy_tile(cb_s, c, S);
            mul_binary_tile_init();
            mul_binary_tile(X, C, X);  // x * cos
            mul_binary_tile(R, S, R);  // rot * sin
            add_binary_tile_init();
            add_binary_tile(X, R, X);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(X, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_x, dt);
        cb_pop_front(cb_c, dt);
        cb_pop_front(cb_s, dt);
        cb_pop_front(cb_r, dt);
    }
}
