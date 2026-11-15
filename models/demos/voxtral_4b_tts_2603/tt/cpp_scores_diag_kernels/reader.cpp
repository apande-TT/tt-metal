// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The input stream of the compact attention scores (see tt/cpp_scores_diag.py), straight from the fused QKV
// projection `[rows, (H + 2 NKV) * D]`: the core's (group, kv head) keys once -- tile (dt, t) of the CB is key
// token t's head-dim tile dt, the stock transpose_b matmul's in1 block -- then each unit's DT query tiles.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t qkv_addr = get_arg_val<uint32_t>(0);
    const uint32_t u0 = get_arg_val<uint32_t>(1);
    const uint32_t nu = get_arg_val<uint32_t>(2);

    constexpr uint32_t DT = get_compile_time_arg_val(0);   // head-dim tiles
    constexpr uint32_t TT = get_compile_time_arg_val(1);   // token tiles a group (key tiles)
    constexpr uint32_t QT = get_compile_time_arg_val(2);   // query token tiles a head (TT, or 1 at the readout)
    constexpr uint32_t MT = get_compile_time_arg_val(3);   // query tile rows a (group, kv head): REP * QT
    constexpr uint32_t REP = get_compile_time_arg_val(4);  // query heads a kv head
    constexpr uint32_t H = get_compile_time_arg_val(5);    // query heads
    constexpr uint32_t NKV = get_compile_time_arg_val(6);
    constexpr uint32_t WT = get_compile_time_arg_val(7);  // tiles a QKV row
    constexpr auto aq = TensorAccessorArgs<8>();
    const auto sq = TensorAccessor(aq, qkv_addr);

    constexpr uint32_t cb_q = 0;
    constexpr uint32_t cb_k = 1;
    const uint32_t tile = get_tile_size(cb_q);

    const uint32_t g = (u0 / MT) / NKV;
    const uint32_t j = (u0 / MT) % NKV;
    cb_reserve_back(cb_k, TT * DT);
    uint32_t l1 = get_write_ptr(cb_k);
    for (uint32_t dt = 0; dt < DT; ++dt) {
        for (uint32_t t = 0; t < TT; ++t) {
            noc_async_read_page((g * TT + t) * WT + (H + j) * DT + dt, sq, l1);
            l1 += tile;
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_k, TT * DT);

    for (uint32_t u = u0; u < u0 + nu; ++u) {
        const uint32_t r = u % MT;
        const uint32_t hq = j * REP + r / QT;
        const uint32_t t = r % QT;
        cb_reserve_back(cb_q, DT);
        l1 = get_write_ptr(cb_q);
        for (uint32_t dt = 0; dt < DT; ++dt) {
            noc_async_read_page((g * TT + t) * WT + hq * DT + dt, sq, l1);
            l1 += tile;
        }
        noc_async_read_barrier();
        cb_push_back(cb_q, DT);
    }
}
