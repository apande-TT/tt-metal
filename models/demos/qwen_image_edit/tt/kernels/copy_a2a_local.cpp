// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The fabric all_to_all's own-block copy (a2a_fabric.py), on the cores that hold no fabric link: block-local
// pages u in [u0, u1) of this device's own block (source page (u / T) * nT + me * T + u % T) to output page
// me * BT + u, `batch` pages per read / write round through cb 0 (used as a plain L1 scratch buffer).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_buf = 0;
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr auto src_args = TensorAccessorArgs<1>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t page_size = get_arg_val<uint32_t>(2);
    const uint32_t T = get_arg_val<uint32_t>(3);
    const uint32_t nT = get_arg_val<uint32_t>(4);
    const uint32_t BT = get_arg_val<uint32_t>(5);
    const uint32_t me = get_arg_val<uint32_t>(6);
    const uint32_t u0 = get_arg_val<uint32_t>(7);
    const uint32_t u1 = get_arg_val<uint32_t>(8);

    const auto src = TensorAccessor(src_args, src_addr, page_size);
    const auto dst = TensorAccessor(dst_args, dst_addr, page_size);
    const uint32_t buf = get_write_ptr(cb_buf);

    for (uint32_t u = u0; u < u1; u += batch) {
        const uint32_t k = u1 - u < batch ? u1 - u : batch;
        for (uint32_t j = 0; j < k; ++j) {
            const uint32_t v = u + j;
            noc_async_read_page((v / T) * nT + me * T + v % T, src, buf + j * page_size);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < k; ++j) {
            noc_async_write_page(me * BT + u + j, dst, buf + j * page_size);
        }
        noc_async_write_barrier();
    }
}
