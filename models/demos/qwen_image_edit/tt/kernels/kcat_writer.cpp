// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// split_limbs' two limb CBs (c_16 hi, c_17 lo; bf16) written side by side along the last dim of ONE [.., M, 2D]
// tensor: input tile i (row r = i / Ct, column c = i % Ct; Ct = D / 32) -> hi at page r * 2Ct + c, and at page
// r * 2Ct + Ct + c either hi again (mode 0: [hi | hi]) or lo (mode 1: [hi | lo]) -- the pages
// ttnn.concat([hi, hi or lo], dim=-1) writes. Compile-time: Ct, mode, the output's accessor args. Runtime: the
// output address, num_pages, start_id.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_pages = get_arg_val<uint32_t>(1);
    const uint32_t start_id = get_arg_val<uint32_t>(2);
    constexpr uint32_t ct = get_compile_time_arg_val(0);
    constexpr uint32_t mode = get_compile_time_arg_val(1);
    constexpr auto dst_args = TensorAccessorArgs<2>();
    const auto dst = TensorAccessor(dst_args, dst_addr);
    constexpr uint32_t cb_hi = 16, cb_lo = 17;
    const uint32_t bytes = get_local_cb_interface(cb_hi).fifo_page_size;

    for (uint32_t i = start_id; i < start_id + num_pages; ++i) {
        const uint32_t r = i / ct;
        const uint32_t p0 = r * 2 * ct + (i - r * ct);
        cb_wait_front(cb_hi, 1);
        cb_wait_front(cb_lo, 1);
        const uint32_t l1_hi = get_read_ptr(cb_hi);
        noc_async_write(l1_hi, dst.get_noc_addr(p0), bytes);
        noc_async_write(mode == 0 ? l1_hi : get_read_ptr(cb_lo), dst.get_noc_addr(p0 + ct), bytes);
        noc_async_writes_flushed();
        cb_pop_front(cb_hi, 1);
        cb_pop_front(cb_lo, 1);
    }
    noc_async_write_barrier();
}
