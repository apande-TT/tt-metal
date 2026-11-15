// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The compute kernel of the compact attention scores (see tt/cpp_scores_diag.py): per unit (a query tile row)
// its TT score tiles q @ k^T as ONE 1 x TT output subblock of the stock matmul (bmm_large_block_zm with
// IN1_TRANSPOSE_TILE, in0_block_w = DT): matmul_block over the inner dim, in0 index + 1 and in1 index + TT a step,
// HiFi4 into fp32 DEST, packed once -- the same tile products summed in the same order.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

void kernel_main() {
    const uint32_t nu = get_arg_val<uint32_t>(0);

    constexpr uint32_t DT = get_compile_time_arg_val(0);
    constexpr uint32_t TT = get_compile_time_arg_val(1);

    constexpr auto cb_q = tt::CBIndex::c_0;
    constexpr auto cb_k = tt::CBIndex::c_1;
    constexpr auto cb_s = tt::CBIndex::c_16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_s);
    matmul_block_init(cb_q, cb_k, true, TT, 1, DT);
    cb_wait_front(cb_k, TT * DT);
    for (uint32_t u = 0; u < nu; ++u) {
        cb_wait_front(cb_q, DT);
        tile_regs_acquire();
        for (uint32_t dt = 0; dt < DT; ++dt) {
            matmul_block(cb_q, cb_k, dt, dt * TT, 0, true, TT, 1, DT);
        }
        tile_regs_commit();
        cb_reserve_back(cb_s, TT);
        tile_regs_wait();
        for (uint32_t t = 0; t < TT; ++t) {
            pack_tile(t, cb_s);
        }
        tile_regs_release();
        cb_push_back(cb_s, TT);
        cb_pop_front(cb_q, DT);
    }
    cb_pop_front(cb_k, TT * DT);
}
