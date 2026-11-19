// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// (norm_ms: c_1 carries the row's MEAN SQUARE; the row factor r = rsqrt(ms + eps) -- the SFPU add and rsqrt of
// ttnn.add / ttnn.rsqrt -- is formed once per tile row into c_4 and reused for the row's tiles; c_3: eps.)
// The precise RMS norm's tail in one pass:
//
//     y = silu((x * r) * s)        (r: c_1, the row factor's column-broadcast tile, held for a whole tile row;
//                                   s: c_2, the channel scale's row-broadcast tile)
//
// the same SFPU float32 multiplies binary_ng makes for x * r and (x * r) * s, in the same order, and the same
// SFPU silu as ttnn.silu, so y is bit-identical to the three ttnn passes. Compile-time: has_silu.
// Runtime: tile count, first tile index, Ct (a tile row starts at every multiple of Ct, and at the first tile).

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
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t ct = get_arg_val<uint32_t>(2);
    constexpr uint32_t has_silu = get_compile_time_arg_val(0);
    constexpr uint32_t cb_x = 0, cb_ms = 1, cb_s = 2, cb_eps = 3, cb_r = 4, cb_out = 16;
    constexpr uint32_t X = 0, R = 1, S = 2;

    compute_kernel_hw_startup(cb_x, cb_out);
    cb_wait_front(cb_eps, 1);
    for (uint32_t i = start; i < start + count; ++i) {
        const uint32_t c = i % ct;
        if (i == start || c == 0) {
            cb_wait_front(cb_ms, 1);
            cb_reserve_back(cb_r, 1);
            tile_regs_acquire();
            copy_init(cb_ms);
            copy_tile(cb_ms, 0, R);
            copy_init(cb_eps);
            copy_tile(cb_eps, 0, S);
            add_binary_tile_init();
            add_binary_tile(R, S, R);  // ms + eps
            rsqrt_tile_init();
            rsqrt_tile(R);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(R, cb_r);
            tile_regs_release();
            cb_push_back(cb_r, 1);
            cb_pop_front(cb_ms, 1);
            cb_wait_front(cb_r, 1);
        }
        cb_wait_front(cb_x, 1);
        cb_wait_front(cb_s, 1);
        cb_reserve_back(cb_out, 1);

        tile_regs_acquire();
        copy_init(cb_x);
        copy_tile(cb_x, 0, X);
        copy_init(cb_r);
        copy_tile(cb_r, 0, R);
        copy_init(cb_s);
        copy_tile(cb_s, 0, S);

        mul_binary_tile_init();
        mul_binary_tile(X, R, X);  // x * r
        mul_binary_tile(X, S, X);  // (x * r) * s
        if constexpr (has_silu) {  // (unused here: 0)
            silu_tile_init();
            silu_tile(X);
        }
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(X, cb_out);
        tile_regs_release();

        cb_push_back(cb_out, 1);
        cb_pop_front(cb_x, 1);
        cb_pop_front(cb_s, 1);
        if (i + 1 == start + count || c + 1 == ct) {
            cb_pop_front(cb_r, 1);
        }
    }
    cb_pop_front(cb_eps, 1);
}
