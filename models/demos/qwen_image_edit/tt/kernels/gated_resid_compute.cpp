// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// out = addcmul(r, g, y + b) = r + 1.0f * g * (y + b), one tile at a time: the SFPU float32 add binary_ng uses for
// y + b, then the SFPU addcmul ttnn's float32 ternary kernel (ternary_addc_ops_sfpu.cpp) runs, with the same DST
// operand order (a = r in 0, b = g in 1, c = y + b in 2, out in 0) and value bits -- bit-identical to
// ttnn.addcmul(r, g, ttnn.add(y, b)). Operands c_0 y, c_3 r (one tile each), c_1 b (Ct row tiles, read at page i %
// Ct for the whole range), c_2 g (the current sample's Ct row tiles), float32, unpacked straight to DST.

#include <cstdint>

#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    const uint32_t start_id = get_arg_val<uint32_t>(1);
    const uint32_t st = get_arg_val<uint32_t>(2);
    constexpr uint32_t ct = get_compile_time_arg_val(0);
    constexpr uint32_t cb_y = 0, cb_b = 1, cb_g = 2, cb_r = 3, cb_out = 16;
    constexpr uint32_t kOne = 0x3f800000u;  // 1.0f: ttnn.addcmul's default value

    compute_kernel_hw_startup(cb_y, cb_out);
    cb_wait_front(cb_b, ct);  // the bias row tiles (all of them, for the whole range)
    uint32_t cur = 0xffffffffu;
    for (uint32_t i = start_id; i < start_id + num_tiles; ++i) {
        const uint32_t row = i / ct;
        const uint32_t c = i - row * ct;
        const uint32_t b = row / st;
        if (b != cur) {  // the next sample's gate row tiles
            if (cur != 0xffffffffu) {
                cb_pop_front(cb_g, ct);
            }
            cb_wait_front(cb_g, ct);
            cur = b;
        }
        cb_wait_front(cb_y, 1);
        cb_wait_front(cb_r, 1);
        cb_reserve_back(cb_out, 1);

        tile_regs_acquire();
        copy_init(cb_y);
        copy_tile(cb_y, 0, 2);
        copy_init(cb_b);
        copy_tile(cb_b, c, 1);
        add_binary_tile_init();
        add_binary_tile(2, 1, 2);  // y + b
        copy_init(cb_r);
        copy_tile(cb_r, 0, 0);
        copy_init(cb_g);
        copy_tile(cb_g, c, 1);
        addcmul_tile_init();
        addcmul_tile<DataFormat::Float32>(0, 1, 2, 0, kOne);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();

        cb_push_back(cb_out, 1);
        cb_pop_front(cb_y, 1);
        cb_pop_front(cb_r, 1);
    }
    if (cur != 0xffffffffu) {
        cb_pop_front(cb_g, ct);
    }
    cb_pop_front(cb_b, ct);
}
