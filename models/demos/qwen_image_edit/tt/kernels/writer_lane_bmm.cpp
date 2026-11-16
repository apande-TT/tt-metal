// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the one-lane exact-lane product (lane_bmm.cpp) over row groups: the single float32 output from cb 16,
// one tile at a time as the stock writer_unary_interleaved_start_id.cpp does, in the compute order of this core's
// units (unit u = rows [(u / chunks) * R, + R), columns [nt0, nt1) of chunk u % chunks, see reader_lane_bmm.cpp):
// per column nt, tile (rb + r) * Nt + nt of each row r.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_unit = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t chunks = get_compile_time_arg_val(1);
    constexpr uint32_t csize = get_compile_time_arg_val(2);
    constexpr uint32_t R = get_compile_time_arg_val(3);
    constexpr auto dst_args = TensorAccessorArgs<4>();

    constexpr uint32_t cb_out = 16;
    const uint32_t page = get_local_cb_interface(cb_out).fifo_page_size;
    const auto s = TensorAccessor(dst_args, dst_addr);

    Noc noc;
    DataflowBuffer dfb(cb_out);
    for (uint32_t u = start_unit; u < start_unit + num_units; ++u) {
        const uint32_t rb = (u / chunks) * R;
        const uint32_t nt0 = (u % chunks) * csize;
        const uint32_t nt1 = nt0 + csize < Nt ? nt0 + csize : Nt;
        for (uint32_t nt = nt0; nt < nt1; ++nt) {
            for (uint32_t r = 0; r < R; ++r) {
                dfb.wait_front(1);
                noc.async_write(dfb, s, page, {}, {.page_id = (rb + r) * Nt + nt});
                noc.async_writes_flushed();
                dfb.pop_front(1);
            }
        }
    }
    noc.async_write_barrier();
}
