// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The text encoder's rotate_half rotary embedding in one pass, per tile row and column pair (c, c + h), h = Dt / 2:
//
//     o[c]     = x[c] * cos[c]         + (-x[c + h]) * sin[c]
//     o[c + h] = x[c + h] * cos[c + h] + x[c] * sin[c + h]
//
// -- add(multiply(x, cos), multiply(rotate_half(x), sin)) with rotate_half = cat(-x2, x1): the same SFPU float32
// negate / multiplies / add, so bit-identical to it. Runtime: row count, Dt.

#include <cstdint>

#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/negative.h"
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
    const uint32_t h = dt / 2;
    constexpr uint32_t cb_x = 0, cb_c = 1, cb_s = 2, cb_out = 16;
    constexpr uint32_t X1 = 0, X2 = 1, C = 2, S = 3, T = 4, U = 5, V = 6;

    compute_kernel_hw_startup(cb_x, cb_out);
    for (uint32_t g = 0; g < rows; ++g) {
        cb_wait_front(cb_x, dt);
        cb_wait_front(cb_c, dt);
        cb_wait_front(cb_s, dt);
        cb_reserve_back(cb_out, dt);
        for (uint32_t c = 0; c < h; ++c) {
            tile_regs_acquire();
            copy_init(cb_x);
            copy_tile(cb_x, c, X1);
            copy_tile(cb_x, c + h, X2);
            copy_tile(cb_x, c + h, U);
            copy_init(cb_c);
            copy_tile(cb_c, c, C);
            copy_init(cb_s);
            copy_tile(cb_s, c, S);
            mul_binary_tile_init();
            mul_binary_tile(X1, C, T);  // x1 * cos
            negative_tile_init();
            negative_tile(U);  // -x2
            mul_binary_tile_init();
            mul_binary_tile(U, S, U);  // (-x2) * sin
            add_binary_tile_init();
            add_binary_tile(T, U, T);  // o[c]
            copy_init(cb_c);
            copy_tile(cb_c, c + h, C);
            copy_init(cb_s);
            copy_tile(cb_s, c + h, S);
            mul_binary_tile_init();
            mul_binary_tile(X2, C, U);  // x2 * cos
            mul_binary_tile(X1, S, V);  // x1 * sin
            add_binary_tile_init();
            add_binary_tile(U, V, U);  // o[c + h]
            tile_regs_commit();

            tile_regs_wait();
            pack_tile<true>(T, cb_out, c);
            pack_tile<true>(U, cb_out, c + h);
            tile_regs_release();
        }
        cb_push_back(cb_out, dt);
        cb_pop_front(cb_x, dt);
        cb_pop_front(cb_c, dt);
        cb_pop_front(cb_s, dt);
    }
}
