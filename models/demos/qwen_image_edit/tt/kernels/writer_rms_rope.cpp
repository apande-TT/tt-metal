// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of rms_rope_split_bf16.cpp: for each unit u = (b, st) of this core, the H x Dt output tiles in the order the
// compute kernel pushes them (head h, column c) to out page ((b * H + h) * St + st) * Dt + c: cb 16 -> out0 and,
// with two outputs (the limbs), cb 17 -> out1.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t dst0_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst1_addr = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);
    const uint32_t start_unit = get_arg_val<uint32_t>(3);

    constexpr uint32_t Dt = get_compile_time_arg_val(0);
    constexpr uint32_t St = get_compile_time_arg_val(1);
    constexpr uint32_t H = get_compile_time_arg_val(2);
    constexpr bool two = get_compile_time_arg_val(3) != 0;
    constexpr auto dst0_args = TensorAccessorArgs<4>();
    constexpr auto dst1_args = TensorAccessorArgs<dst0_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb0 = 16;
    constexpr uint32_t cb1 = 17;
    const uint32_t page0 = get_local_cb_interface(cb0).fifo_page_size;
    const auto s0 = TensorAccessor(dst0_args, dst0_addr);
    const auto s1 = TensorAccessor(dst1_args, dst1_addr);

    Noc noc;
    DataflowBuffer d0(cb0);
    DataflowBuffer d1(two ? cb1 : cb0);  // (no cb 17 with one output)
    for (uint32_t u = start_unit; u < start_unit + num_units; ++u) {
        const uint32_t b = u / St, st = u % St;
        for (uint32_t h = 0; h < H; ++h) {
            const uint32_t t0 = ((b * H + h) * St + st) * Dt;
            for (uint32_t c = 0; c < Dt; ++c) {
                d0.wait_front(1);
                noc.async_write(d0, s0, page0, {}, {.page_id = t0 + c});
                if constexpr (two) {
                    d1.wait_front(1);
                    noc.async_write(d1, s1, get_local_cb_interface(cb1).fifo_page_size, {}, {.page_id = t0 + c});
                }
                noc.async_writes_flushed();
                d0.pop_front(1);
                if constexpr (two) {
                    d1.pop_front(1);
                }
            }
        }
    }
    noc.async_write_barrier();
}
