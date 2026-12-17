// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of rms_rope_split_bf16.cpp: for each unit u = (b, st) of this core (x [B, H, S, D] tiled, Dt = D / 32 tiles
// per row, St tile rows per head) the H heads' row st (H x Dt x tiles) on cb 0, then per column pair (j, j + Dt / 2)
// six tiles on cb 2 shared by the heads: both weight tiles (per-row w [1, 1, S, D] or a [1, D] row), cos / sin of j,
// then cos / sin of j + Dt / 2.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t cos_addr = get_arg_val<uint32_t>(2);
    const uint32_t sin_addr = get_arg_val<uint32_t>(3);
    const uint32_t num_units = get_arg_val<uint32_t>(4);
    const uint32_t start_unit = get_arg_val<uint32_t>(5);

    constexpr uint32_t Dt = get_compile_time_arg_val(0);
    constexpr uint32_t St = get_compile_time_arg_val(1);
    constexpr uint32_t row_w = get_compile_time_arg_val(2);  // w a [1, D] row: its tiles are the columns
    constexpr uint32_t H = get_compile_time_arg_val(3);      // heads per unit (x [B, H, S, D])
    constexpr auto x_args = TensorAccessorArgs<4>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_tab = 2;
    const uint32_t page = get_local_cb_interface(cb_in).fifo_page_size;
    const auto x = TensorAccessor(x_args, x_addr);
    const auto ws = TensorAccessor(w_args, w_addr);
    const auto cs = TensorAccessor(cos_args, cos_addr);
    const auto sn = TensorAccessor(sin_args, sin_addr);

    Noc noc;
    DataflowBuffer xb(cb_in);
    DataflowBuffer tb(cb_tab);
    for (uint32_t u = start_unit; u < start_unit + num_units; ++u) {
        const uint32_t b = u / St, st = u % St;
        const uint32_t r0 = st * Dt;  // the tables' first tile of the row
        xb.reserve_back(H * Dt);
        for (uint32_t h = 0; h < H; ++h) {
            const uint32_t t0 = ((b * H + h) * St + st) * Dt;  // head h's first x tile of the row
            for (uint32_t c = 0; c < Dt; ++c) {
                noc.async_read(x, xb, page, {.page_id = t0 + c}, {.offset_bytes = (h * Dt + c) * page});
            }
        }
        noc.async_read_barrier();
        xb.push_back(H * Dt);
        for (uint32_t j = 0; j < Dt / 2; ++j) {
            const uint32_t j2 = j + Dt / 2;
            const uint32_t w0 = row_w ? 0 : r0;
            tb.reserve_back(6);
            noc.async_read(ws, tb, page, {.page_id = w0 + j}, {.offset_bytes = 0});
            noc.async_read(ws, tb, page, {.page_id = w0 + j2}, {.offset_bytes = page});
            noc.async_read(cs, tb, page, {.page_id = r0 + j}, {.offset_bytes = 2 * page});
            noc.async_read(sn, tb, page, {.page_id = r0 + j}, {.offset_bytes = 3 * page});
            noc.async_read(cs, tb, page, {.page_id = r0 + j2}, {.offset_bytes = 4 * page});
            noc.async_read(sn, tb, page, {.page_id = r0 + j2}, {.offset_bytes = 5 * page});
            noc.async_read_barrier();
            tb.push_back(6);
        }
    }
}
