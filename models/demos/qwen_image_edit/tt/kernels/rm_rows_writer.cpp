// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// An elementwise pass over a ROW-MAJOR float32 tensor, writer side: rm_rows_reader.cpp's packing undone -- each
// block's `tiles_per_block` c_16 pages written back as its row pages (only the rows that exist in a short last block).
// Compile-time: the destination's accessor args, then row_bytes, rows_per_block, tiles_per_block.
// Runtime: destination addr, first block, block count, total rows.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t total_rows = get_arg_val<uint32_t>(3);

    constexpr auto dst_args = TensorAccessorArgs<0>();
    constexpr uint32_t off = dst_args.next_compile_time_args_offset();
    constexpr uint32_t row_bytes = get_compile_time_arg_val(off);
    constexpr uint32_t rows_per_block = get_compile_time_arg_val(off + 1);
    constexpr uint32_t tiles_per_block = get_compile_time_arg_val(off + 2);
    const auto dst = TensorAccessor(dst_args, dst_addr);

    Noc noc;
    CircularBuffer cb(16);
    for (uint32_t b = 0; b < count; ++b) {
        const uint32_t row0 = (first + b) * rows_per_block;
        const uint32_t n = total_rows - row0 < rows_per_block ? total_rows - row0 : rows_per_block;
        cb.wait_front(tiles_per_block);
        for (uint32_t j = 0; j < n; ++j) {
            noc.async_write(cb, dst, row_bytes, {.offset_bytes = j * row_bytes}, {.page_id = row0 + j});
        }
        noc.async_writes_flushed();
        cb.pop_front(tiles_per_block);
    }
    noc.async_write_barrier();
}
