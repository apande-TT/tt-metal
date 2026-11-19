// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// y = ((h + l) + lo) / sm, one tile at a time, with the SFPU add / div binary_ng runs for float32 (add_binary_tile,
// div_binary_tile) in ttnn's order -- bit-identical to ttnn.divide(ttnn.add(ttnn.add(h, l), lo), sm) with sm's
// column broadcast filled by the reader. Operands c_0 h, c_1 l, c_2 lo, c_3 sm (float32, unpacked straight to DST).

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
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_h = 0, cb_l = 1, cb_lo = 2, cb_sm = 3, cb_out = 16;

    compute_kernel_hw_startup(cb_h, cb_out);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        cb_wait_front(cb_h, 1);
        cb_wait_front(cb_l, 1);
        cb_wait_front(cb_lo, 1);
        cb_wait_front(cb_sm, 1);
        cb_reserve_back(cb_out, 1);

        tile_regs_acquire();
        copy_init(cb_h);
        copy_tile(cb_h, 0, 0);
        copy_init(cb_l);
        copy_tile(cb_l, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);  // h + l
        copy_init(cb_lo);
        copy_tile(cb_lo, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);  // + lo
        copy_init(cb_sm);
        copy_tile(cb_sm, 0, 1);
        div_binary_tile_init();
        div_binary_tile(0, 1, 0);  // / sm
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();

        cb_push_back(cb_out, 1);
        cb_pop_front(cb_h, 1);
        cb_pop_front(cb_l, 1);
        cb_pop_front(cb_lo, 1);
        cb_pop_front(cb_sm, 1);
    }
}
