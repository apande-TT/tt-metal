// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// mean_sq's reader: for each output tile row r of a float32 [.., M, D] tensor (Ct = D / 32 tiles per tile row, Mt
// tile rows per entry), its Ct tiles (pages r * Ct ..) into c_0, one at a time. In an entry's last tile row, the rows
// past the logical M (M % 32 of them valid; 0 = all) are zeroed -- the FillPad ttnn.mean runs on x * x before its
// reduce (0 * 0 = 0). Compile-time: x's accessor args, then Ct, Mt, valid rows of the last tile row (0 = 32).
// Runtime: x's address, num_rows, start_row.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t addr_x = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);
    const uint32_t start_row = get_arg_val<uint32_t>(2);
    constexpr auto args_x = TensorAccessorArgs<0>();
    constexpr uint32_t ct = get_compile_time_arg_val(args_x.next_compile_time_args_offset());
    constexpr uint32_t mt = get_compile_time_arg_val(args_x.next_compile_time_args_offset() + 1);
    constexpr uint32_t valid = get_compile_time_arg_val(args_x.next_compile_time_args_offset() + 2);
    const auto src_x = TensorAccessor(args_x, addr_x);
    constexpr uint32_t cb_x = 0;
    constexpr uint32_t bytes = 4096;

    for (uint32_t r = start_row; r < start_row + num_rows; ++r) {
        const bool pad_row = valid != 0 && (r % mt) == mt - 1;
        for (uint32_t c = 0; c < ct; ++c) {
            cb_reserve_back(cb_x, 1);
            const uint32_t l1 = get_write_ptr(cb_x);
            noc_async_read(src_x.get_noc_addr(r * ct + c), l1, bytes);
            noc_async_read_barrier();
            if (pad_row) {
                auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
                for (uint32_t row = valid; row < 32; ++row) {
                    // row's two 16-wide halves: faces 0 / 1 for rows 0..15, faces 2 / 3 for rows 16..31
                    const uint32_t base = (row < 16 ? 0 : 512) + (row % 16) * 16;
                    for (uint32_t col = 0; col < 16; ++col) {
                        p[base + col] = 0;
                        p[base + 256 + col] = 0;
                    }
                }
            }
            cb_push_back(cb_x, 1);
        }
    }
}
