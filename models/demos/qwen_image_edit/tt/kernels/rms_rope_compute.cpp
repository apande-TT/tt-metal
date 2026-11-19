// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The denoiser attention's q / k RMS-norm tail + rotary embedding in one pass, per tile row of x and each column
// pair (c, c + h) of its two halves (h = Dt / 2):
//
//     y1 = (x[c] * r) * w[c]          y2 = (x[c + h] * r) * w[c + h]
//     o[c]     = y1 * cos[c] - y2 * sin[c]
//     o[c + h] = y1 * sin[c] + y2 * cos[c]
//
// (cos = f[c], sin = f[h + c]) -- the same SFPU float32 multiplies / subtract / add, in the same order, as the
// ttnn spelling (multiply(multiply(x, r), w), then the half slices' products), so bit-identical to it.
// c_2 (the weight's Dt row-broadcast tiles) is held for the whole run. Runtime: row count, Dt.

#include <cstdint>

#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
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
    // from_ms: c_1 carries the row's mean square; r = rsqrt(ms + eps) (c_5: eps) is formed once per tile row into c_6
    // with the SFPU add / rsqrt of ttnn.add / ttnn.rsqrt, and the pairs read it there
    constexpr uint32_t from_ms = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ms = 1, cb_eps = 5, cb_rr = 6;
    constexpr uint32_t cb_x = 0, cb_r = from_ms ? cb_rr : 1, cb_w = 2, cb_f = 3, cb_out = 16;
    constexpr uint32_t X1 = 0, X2 = 1, R = 2, W = 3, C = 4, S = 5, T = 6, U = 7;

    compute_kernel_hw_startup(cb_x, cb_out);
    cb_wait_front(cb_w, dt);
    if constexpr (from_ms) {
        cb_wait_front(cb_eps, 1);
    }
    for (uint32_t g = 0; g < rows; ++g) {
        if constexpr (from_ms) {
            cb_wait_front(cb_ms, 1);
            cb_reserve_back(cb_rr, 1);
            tile_regs_acquire();
            copy_init(cb_ms);
            copy_tile(cb_ms, 0, R);
            copy_init(cb_eps);
            copy_tile(cb_eps, 0, W);
            add_binary_tile_init();
            add_binary_tile(R, W, R);  // ms + eps
            rsqrt_tile_init();
            rsqrt_tile(R);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(R, cb_rr);
            tile_regs_release();
            cb_push_back(cb_rr, 1);
            cb_pop_front(cb_ms, 1);
        }
        cb_wait_front(cb_x, dt);
        cb_wait_front(cb_r, 1);
        cb_wait_front(cb_f, dt);
        cb_reserve_back(cb_out, dt);
        for (uint32_t c = 0; c < h; ++c) {
            tile_regs_acquire();
            copy_init(cb_x);
            copy_tile(cb_x, c, X1);
            copy_tile(cb_x, c + h, X2);
            copy_init(cb_r);
            copy_tile(cb_r, 0, R);
            copy_init(cb_w);
            copy_tile(cb_w, c, W);
            mul_binary_tile_init();
            mul_binary_tile(X1, R, X1);  // x1 * r
            mul_binary_tile(X1, W, X1);  // y1 = (x1 * r) * w1
            copy_init(cb_w);
            copy_tile(cb_w, c + h, W);
            mul_binary_tile_init();
            mul_binary_tile(X2, R, X2);  // x2 * r
            mul_binary_tile(X2, W, X2);  // y2 = (x2 * r) * w2
            copy_init(cb_f);
            copy_tile(cb_f, c, C);      // cos
            copy_tile(cb_f, h + c, S);  // sin
            mul_binary_tile_init();
            mul_binary_tile(X1, C, T);  // y1 * cos
            mul_binary_tile(X2, S, U);  // y2 * sin
            sub_binary_tile_init();
            sub_binary_tile(T, U, T);  // o1 = y1 * cos - y2 * sin
            mul_binary_tile_init();
            mul_binary_tile(X1, S, U);   // y1 * sin
            mul_binary_tile(X2, C, X1);  // y2 * cos
            add_binary_tile_init();
            add_binary_tile(U, X1, U);  // o2 = y1 * sin + y2 * cos
            tile_regs_commit();

            tile_regs_wait();
            pack_tile<true>(T, cb_out, c);
            pack_tile<true>(U, cb_out, c + h);
            tile_regs_release();
        }
        cb_push_back(cb_out, dt);
        cb_pop_front(cb_x, dt);
        cb_pop_front(cb_r, 1);
        cb_pop_front(cb_f, dt);
    }
    cb_pop_front(cb_w, dt);
    if constexpr (from_ms) {
        cb_pop_front(cb_eps, 1);
    }
}
