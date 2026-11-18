// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// An elementwise pass over a ROW-MAJOR float32 tensor, reader side: blocks of `rows_per_block` row pages packed
// back to back into `tiles_per_block` CB pages of c_0 (rows_per_block x row_bytes = tiles_per_block x 4096: an
// elementwise SFPU op does not care how a tile's 1024 values map to rows and columns). A short last block leaves
// the rest of its CB pages stale (the writer never writes them back).
// Compile-time: the source's accessor args, then row_bytes, rows_per_block, tiles_per_block.
// Runtime: source addr, first block, block count, total rows.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t total_rows = get_arg_val<uint32_t>(3);

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr uint32_t off = src_args.next_compile_time_args_offset();
    constexpr uint32_t row_bytes = get_compile_time_arg_val(off);
    constexpr uint32_t rows_per_block = get_compile_time_arg_val(off + 1);
    constexpr uint32_t tiles_per_block = get_compile_time_arg_val(off + 2);
    const auto src = TensorAccessor(src_args, src_addr);

    Noc noc;
    CircularBuffer cb(0);
    for (uint32_t b = 0; b < count; ++b) {
        const uint32_t row0 = (first + b) * rows_per_block;
        const uint32_t n = total_rows - row0 < rows_per_block ? total_rows - row0 : rows_per_block;
        cb.reserve_back(tiles_per_block);
        for (uint32_t j = 0; j < n; ++j) {
            noc.async_read(src, cb, row_bytes, {.page_id = row0 + j}, {.offset_bytes = j * row_bytes});
        }
        noc.async_read_barrier();
        cb.push_back(tiles_per_block);
    }
}
