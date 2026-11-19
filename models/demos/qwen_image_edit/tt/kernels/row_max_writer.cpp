// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// row_max's writer: output tile r (one per input tile row) from c_16 to page r. In an entry's last tile row (r % Mt ==
// Mt - 1) with valid_rows != 0, rows valid_rows..31 are set to -inf first: those rows are all padding, which ttnn.max
// fills with -inf, so their max is -inf -- the reader leaves them unfilled (the max of their garbage is replaced here).
// Compile-time: Mt, valid_rows, the output's accessor args. Runtime: the output address, num_rows, start_row.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);
    const uint32_t start_row = get_arg_val<uint32_t>(2);
    constexpr uint32_t mt = get_compile_time_arg_val(0);
    constexpr uint32_t valid_rows = get_compile_time_arg_val(1);
    constexpr auto dst_args = TensorAccessorArgs<2>();
    const auto dst = TensorAccessor(dst_args, dst_addr);
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t kNegInf = 0xff800000u;
    constexpr uint32_t bytes = 4096;

    for (uint32_t r = start_row; r < start_row + num_rows; ++r) {
        cb_wait_front(cb_out, 1);
        const uint32_t l1 = get_read_ptr(cb_out);
        if (valid_rows != 0 && (r % mt) == mt - 1) {
            auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
            for (uint32_t row = valid_rows; row < 32; ++row) {
                const uint32_t base = (row < 16 ? 0 : 512) + (row % 16) * 16;  // faces 0/1 (rows < 16) or 2/3
                for (uint32_t col = 0; col < 16; ++col) {
                    p[base + col] = kNegInf;
                    p[base + 256 + col] = kNegInf;
                }
            }
        }
        noc_async_write(l1, dst.get_noc_addr(r), bytes);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
}
