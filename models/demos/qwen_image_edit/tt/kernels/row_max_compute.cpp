// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// ttnn.max(s, dim=-1, keepdim=True) for float32 s (fp32 DEST: ttnn's accurate SFPU max) in one pass, per tile row: the
// row's Ct tiles folded with binary_max_tile (reduce_helpers_compute.inl's MAX fold), then
// sfpu_reduce<MAX, Float32, REDUCE_ROW>; MAX's post-multiply scaler is 1 (skipped there too). The padding arrives as
// -inf from the reader (ttnn.max's FillPad). Max is exact: bit-identical. c_0 in, c_16 one tile per tile row.
// Compile-time: Ct. Runtime: num_rows.

#include <cstdint>

#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    constexpr uint32_t ct = get_compile_time_arg_val(0);
    constexpr uint32_t cb_s = 0, cb_out = 16;
    constexpr uint32_t ACC = 0, WORK = 1;

    compute_kernel_hw_startup(cb_s, cb_out);
    for (uint32_t r = 0; r < num_rows; ++r) {
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        cb_wait_front(cb_s, ct);
        copy_init(cb_s);
        copy_tile(cb_s, 0, ACC);
        for (uint32_t c = 1; c < ct; ++c) {
            copy_init(cb_s);
            copy_tile(cb_s, c, WORK);
            binary_max_tile_init();
            binary_max_tile(ACC, WORK, ACC);
        }
        cb_pop_front(cb_s, ct);
        sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
        sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_ROW>(ACC, 1, 1);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(ACC, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
}
