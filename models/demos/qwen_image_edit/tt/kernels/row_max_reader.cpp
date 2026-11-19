// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// row_max's reader: for each output tile row r of a float32 [.., M, N] tensor (Ct tiles per tile row, Mt tile rows per
// entry), its Ct tiles (pages r * Ct ..) into c_0, one at a time, with the implicit tile padding set to -inf as the
// FillPad ttnn.max runs before its reduce: in the last column tile, the columns at or past N % 32 (valid_cols; 0 = all
// valid). Padding ROWS are left as they are: the writer sets their max to -inf (what ttnn's -inf fill gives).
// Compile-time: s's accessor args, then Ct, Mt, valid_rows, valid_cols. Runtime: s's address, num_rows, start_row.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t kNegInf = 0xff800000u;

// element (row, col) of a 32 x 32 float32 tile: faces of 16 x 16, row-major within a face, faces 0 1 / 2 3
FORCE_INLINE uint32_t tile_index(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}

}  // namespace

void kernel_main() {
    const uint32_t addr_s = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);
    const uint32_t start_row = get_arg_val<uint32_t>(2);
    constexpr auto args_s = TensorAccessorArgs<0>();
    constexpr uint32_t ct = get_compile_time_arg_val(args_s.next_compile_time_args_offset());
    constexpr uint32_t valid_cols = get_compile_time_arg_val(args_s.next_compile_time_args_offset() + 3);
    const auto src_s = TensorAccessor(args_s, addr_s);
    constexpr uint32_t cb_s = 0;
    constexpr uint32_t bytes = 4096;

    for (uint32_t r = start_row; r < start_row + num_rows; ++r) {
        // the whole tile row in flight at once (one barrier), then the -inf padding written in L1
        cb_reserve_back(cb_s, ct);
        const uint32_t l1 = get_write_ptr(cb_s);
        for (uint32_t c = 0; c < ct; ++c) {
            noc_async_read(src_s.get_noc_addr(r * ct + c), l1 + c * bytes, bytes);
        }
        noc_async_read_barrier();
        if (valid_cols != 0) {  // the last column tile's padding columns, row by row (contiguous runs per face)
            auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + (ct - 1) * bytes);
            for (uint32_t row = 0; row < 32; ++row) {
                const uint32_t base = (row < 16 ? 0 : 512) + (row % 16) * 16;  // faces 0/1 (rows < 16) or 2/3
                for (uint32_t col = valid_cols; col < 32; ++col) {
                    p[base + (col < 16 ? col : 256 + col - 16)] = kNegInf;
                }
            }
        }
        cb_push_back(cb_s, ct);
    }
}
