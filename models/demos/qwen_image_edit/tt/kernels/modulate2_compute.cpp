// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// modulate_compute.cpp fed raw operands (modulate2_reader.cpp): y = ((xc * r) * (s + 1)) + h, the 1 + scale formed
// here with the SFPU float32 add ttnn's add(scale, 1.0) makes; the rest as modulate_compute.cpp (bit-identical to the
// ttnn spelling). c_1 (the row factor) is held for a whole tile row; c_4 (1.0f) for the whole run.
// Runtime: tile count, first tile index, Ct.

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
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t ct = get_arg_val<uint32_t>(2);
    // from_ss: c_1 carries the row's sum of squared deviations ss; r = rsqrt(ss * (1 / D) + eps) -- the SFPU multiply,
    // add and rsqrt of multiply(ss, 1 / D), add(var, eps), rsqrt -- formed once per tile row into c_7 (c_5: 1 / D,
    // c_6: eps) and read there by the row's tiles
    constexpr uint32_t from_ss = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ss = 1, cb_inv = 5, cb_eps = 6, cb_rr = 7;
    constexpr uint32_t cb_x = 0, cb_r = from_ss ? cb_rr : 1, cb_s = 2, cb_h = 3, cb_one = 4, cb_out = 16;
    constexpr uint32_t ACC = 0, OPD = 1, ONE = 2;

    compute_kernel_hw_startup(cb_x, cb_out);
    cb_wait_front(cb_one, 1);
    if constexpr (from_ss) {
        cb_wait_front(cb_inv, 1);
        cb_wait_front(cb_eps, 1);
    }
    for (uint32_t i = start; i < start + num_tiles; ++i) {
        const uint32_t c = i % ct;
        if (i == start || c == 0) {
            if constexpr (from_ss) {
                cb_wait_front(cb_ss, 1);
                cb_reserve_back(cb_rr, 1);
                tile_regs_acquire();
                copy_init(cb_ss);
                copy_tile(cb_ss, 0, ACC);
                copy_init(cb_inv);
                copy_tile(cb_inv, 0, OPD);
                mul_binary_tile_init();
                mul_binary_tile(ACC, OPD, ACC);  // var = ss * (1 / D)
                copy_init(cb_eps);
                copy_tile(cb_eps, 0, OPD);
                add_binary_tile_init();
                add_binary_tile(ACC, OPD, ACC);  // var + eps
                rsqrt_tile_init();
                rsqrt_tile(ACC);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(ACC, cb_rr);
                tile_regs_release();
                cb_push_back(cb_rr, 1);
                cb_pop_front(cb_ss, 1);
            }
            cb_wait_front(cb_r, 1);
        }
        cb_wait_front(cb_x, 1);
        cb_wait_front(cb_s, 1);
        cb_wait_front(cb_h, 1);
        cb_reserve_back(cb_out, 1);

        tile_regs_acquire();
        copy_init(cb_x);
        copy_tile(cb_x, 0, ACC);
        copy_init(cb_r);
        copy_tile(cb_r, 0, OPD);
        mul_binary_tile_init();
        mul_binary_tile(ACC, OPD, ACC);  // xc * (1 / std)
        copy_init(cb_s);
        copy_tile(cb_s, 0, OPD);
        copy_init(cb_one);
        copy_tile(cb_one, 0, ONE);
        add_binary_tile_init();
        add_binary_tile(OPD, ONE, OPD);  // 1 + scale (scale + 1.0, as add(scale, 1.0))
        mul_binary_tile_init();
        mul_binary_tile(ACC, OPD, ACC);  // * (1 + scale)
        copy_init(cb_h);
        copy_tile(cb_h, 0, OPD);
        add_binary_tile_init();
        add_binary_tile(ACC, OPD, ACC);  // + shift
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(ACC, cb_out);
        tile_regs_release();

        cb_push_back(cb_out, 1);
        cb_pop_front(cb_x, 1);
        cb_pop_front(cb_s, 1);
        cb_pop_front(cb_h, 1);
        if (i + 1 == start + num_tiles || c + 1 == ct) {
            cb_pop_front(cb_r, 1);
        }
    }
    cb_pop_front(cb_one, 1);
    if constexpr (from_ss) {
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_eps, 1);
    }
}
