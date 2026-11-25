// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// float32 x -> hi = bf16(gelu_tanh(x)) only (the feed-forward's GELU feeding its down projection as one bf16 limb;
// the lo limb is dropped and the down projection runs hi @ w only): x (cb 0, float32 -> DEST as float32),
// gelu_tanh_tile (the SFPU GELU ttnn.gelu(variant=Tanh) runs), packed to hi (cb 16, bf16) by the packer's
// narrowing -- the same hi as kernels/gelu_split_bf16.cpp. BLOCK tiles per DEST acquire (float32 half-sync DEST
// holds 4), the inits made once.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    constexpr uint32_t BLOCK = get_compile_time_arg_val(0);

    constexpr uint32_t cb_x = 0;
    constexpr uint32_t cb_hi = 16;
    CircularBuffer x(cb_x);
    CircularBuffer hi(cb_hi);

    compute_kernel_hw_startup(cb_x, cb_hi);
    copy_init(cb_x);
    gelu_tanh_tile_init();

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t n = (num_tiles - t) < BLOCK ? (num_tiles - t) : BLOCK;
        x.wait_front(n);
        hi.reserve_back(n);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(cb_x, i, i);
        }
        for (uint32_t i = 0; i < n; ++i) {
            gelu_tanh_tile(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_hi);
        }
        tile_regs_release();
        hi.push_back(n);
        x.pop_front(n);
    }
}
