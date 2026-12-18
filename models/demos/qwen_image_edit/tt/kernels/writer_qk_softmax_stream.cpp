// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the fused QK^T + softmax with deferred normalisation (qk_softmax_stream.cpp, `defer`): per tile row r of
// this core: the max fold swap with the group (as writer_softmax_stream.cpp), then the row's bf16 e tiles [w0, w1)
// (cb 16 -> e page r * Wt + wt; the compute kernel makes them in its exp pass, before the sum), then the sum fold
// swap, then the row's 1 / den tile (cb 17), written to the r tensor's page r by the group's first core only.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t e_addr = get_arg_val<uint32_t>(0);
    const uint32_t r_addr = get_arg_val<uint32_t>(1);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    const uint32_t start_row = get_arg_val<uint32_t>(3);
    const uint32_t w0 = get_arg_val<uint32_t>(4);
    const uint32_t w1 = get_arg_val<uint32_t>(5);
    const uint32_t gi = get_arg_val<uint32_t>(6);  // this core's index in its group
    // then the group's cores' NOC (x, y), in group order

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t group = get_compile_time_arg_val(1);
    constexpr uint32_t sem_max_id = get_compile_time_arg_val(2);
    constexpr uint32_t sem_sum_id = get_compile_time_arg_val(3);
    constexpr auto e_args = TensorAccessorArgs<4>();
    constexpr auto r_args = TensorAccessorArgs<e_args.next_compile_time_args_offset()>();
    // cb 16's page count: e tiles go out up to e_pages / 2 per flush, a batch never crossing the fifo's wrap (the writer
    // tracks its own read index; 2: one tile per flush)
    constexpr uint32_t e_pages = get_compile_time_arg_val(r_args.next_compile_time_args_offset());
    constexpr uint32_t cb_e = 16;
    constexpr uint32_t cb_r = 17;
    constexpr uint32_t cb_part = 7;
    constexpr uint32_t cb_gmax = 8;
    constexpr uint32_t cb_gsum = 9;

    const uint32_t epage = get_local_cb_interface(cb_e).fifo_page_size;
    const uint32_t rpage = get_local_cb_interface(cb_r).fifo_page_size;
    const auto e = TensorAccessor(e_args, e_addr);
    const auto rt = TensorAccessor(r_args, r_addr);

    uint32_t gx[group];
    uint32_t gy[group];
    for (uint32_t i = 0; i < group; ++i) {
        gx[i] = get_arg_val<uint32_t>(7 + 2 * i);
        gy[i] = get_arg_val<uint32_t>(8 + 2 * i);
    }
    const uint32_t sem_max = get_semaphore(sem_max_id);
    const uint32_t sem_sum = get_semaphore(sem_sum_id);
    uint32_t gmax_base = 0;
    uint32_t gsum_base = 0;
    if constexpr (group > 1) {
        gmax_base = get_write_ptr(cb_gmax);
        gsum_base = get_write_ptr(cb_gsum);
    }
    const uint32_t fpage = 4096;  // one float32 fold tile

    auto swap = [&](uint32_t cb_g, uint32_t base, uint32_t sem, uint32_t round) {
        cb_wait_front(cb_part, 1);
        const uint32_t src = get_read_ptr(cb_part);
        for (uint32_t i = 0; i < group; ++i) {
            noc_async_write(src, get_noc_addr(gx[i], gy[i], base + gi * fpage), fpage);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < group; ++i) {
            noc_semaphore_inc(get_noc_addr(gx[i], gy[i], sem), 1);
        }
        cb_pop_front(cb_part, 1);
        cb_reserve_back(cb_g, group);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), group * (round + 1));
        cb_push_back(cb_g, group);
    };

    Noc noc;
    DataflowBuffer de(cb_e);
    DataflowBuffer dr(cb_r);
    uint32_t e_idx = 0;  // cb 16 read index (pages), for the batches' wrap
    for (uint32_t k = 0; k < num_rows; ++k) {
        const uint32_t r = start_row + k;
        if constexpr (group > 1) {
            swap(cb_gmax, gmax_base, sem_max, k);
        }
        if constexpr (e_pages > 2) {
            for (uint32_t wt = w0; wt < w1;) {
                uint32_t n = w1 - wt < e_pages / 2 ? w1 - wt : e_pages / 2;
                n = n < e_pages - e_idx ? n : e_pages - e_idx;
                de.wait_front(n);
                for (uint32_t j = 0; j < n; ++j) {
                    noc.async_write(de, e, epage, {.offset_bytes = j * epage}, {.page_id = r * Wt + wt + j});
                }
                noc.async_writes_flushed();
                de.pop_front(n);
                e_idx = (e_idx + n) % e_pages;
                wt += n;
            }
        } else {
            for (uint32_t wt = w0; wt < w1; ++wt) {
                de.wait_front(1);
                noc.async_write(de, e, epage, {}, {.page_id = r * Wt + wt});
                noc.async_writes_flushed();
                de.pop_front(1);
            }
        }
        if constexpr (group > 1) {
            swap(cb_gsum, gsum_base, sem_sum, k);
        }
        dr.wait_front(1);
        if (gi == 0) {
            noc.async_write(dr, rt, rpage, {}, {.page_id = r});
            noc.async_writes_flushed();
        }
        dr.pop_front(1);
    }
    noc.async_write_barrier();
    if constexpr (group > 1) {
        noc_async_atomic_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_max) = 0;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_sum) = 0;
    }
}
