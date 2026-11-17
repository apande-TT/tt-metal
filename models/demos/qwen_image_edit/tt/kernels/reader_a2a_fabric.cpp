// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Reader of the fabric all_to_all (a2a_fabric.py): streams this core's input pages into cb 0 in the order the
// sender (sender_a2a_fabric.cpp) consumes them -- first its share of the device's own block, then its share of
// block e for each remote destination e in the order of the runtime args. A core's share of a block is the
// block-local pages u = link, link + L, ... (u = b * T + t: item b, page t of its row block); block e of item b is
// source pages b * n * T + e * T .. + T.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = 0;
    constexpr auto src_args = TensorAccessorArgs<0>();

    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t page_size = get_arg_val<uint32_t>(1);
    const uint32_t T = get_arg_val<uint32_t>(2);  // pages of one item's row block
    const uint32_t me = get_arg_val<uint32_t>(3);
    const uint32_t link = get_arg_val<uint32_t>(4);
    const uint32_t L = get_arg_val<uint32_t>(5);
    const uint32_t BT = get_arg_val<uint32_t>(6);  // pages per block: B items x T pages
    const uint32_t nT = get_arg_val<uint32_t>(7);  // pages per item in the source (n blocks of T)
    const uint32_t n_dests = get_arg_val<uint32_t>(8);  // then (e, hops, forward) per destination

    const auto src = TensorAccessor(src_args, src_addr, page_size);

    for (uint32_t i = 0; i <= n_dests; ++i) {
        const uint32_t e = i == 0 ? me : get_arg_val<uint32_t>(9 + 3 * (i - 1));
        for (uint32_t u = link; u < BT; u += L) {
            cb_reserve_back(cb_in, 1);
            noc_async_read_page((u / T) * nT + e * T + u % T, src, get_write_ptr(cb_in));
            noc_async_read_barrier();
            cb_push_back(cb_in, 1);
        }
    }
}
