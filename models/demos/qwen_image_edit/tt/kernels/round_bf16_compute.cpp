// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// float32 x -> bf16(x) widened back to float32, one tile at a time:
//
//     y = float32(bf16(x))
//
// as typecast(typecast(x, bf16), float32) spells it, with the same SFPU rounding (typecast_tile<Float32, Float16_b>)
// on x unpacked straight to the float32 DST. The rounded value is exactly a bf16, held in the float32 DST (the
// split_limbs kernel subtracts it there as the hi limb), so packing it to the float32 output CB is the exact
// widening: one read of x and one float32 write, no bf16 round trip through DRAM.

#include <cstdint>

#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"

constexpr uint32_t F32 = (uint32_t)DataFormat::Float32, BF16 = (uint32_t)DataFormat::Float16_b;

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_x = 0, cb_y = 16;

    compute_kernel_hw_startup(cb_x, cb_y);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        cb_wait_front(cb_x, 1);
        cb_reserve_back(cb_y, 1);

        tile_regs_acquire();
        copy_init(cb_x);  // (inits per tile, as split_limbs_compute.cpp runs them)
        copy_tile(cb_x, 0, 0);
        typecast_tile_init<F32, BF16>();
        typecast_tile<F32, BF16>(0);  // bf16(x), held as float32
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_y);
        tile_regs_release();

        cb_push_back(cb_y, 1);
        cb_pop_front(cb_x, 1);
    }
}
