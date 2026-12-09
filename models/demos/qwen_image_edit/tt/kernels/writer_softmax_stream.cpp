// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the streamed attention softmax (softmax_stream.cpp): for each of this core's tile rows r it writes the
// row's tiles [w0, w1) (cb 16 -> out0 page r * Wt + wt, and with `split` cb 17 -> out1 at the same page).
// With `group` > 1 (a row split over `group` cores, this core at group index `gi`) it first swaps the row's max fold
// tile and then its sum fold tile with the group: the tile the compute kernel pushed on cb_part goes into slot gi of
// every group core's cb_gmax / cb_gsum (the CB base: those CBs are exactly `group` tiles, so every round starts
// there), then a semaphore increment; once all `group` increments of the round have landed here, the slots are
// pushed to the compute kernel. A core sends round k + 1 into a slot only after every group core sent it round k
// of the other buffer, which each did after its compute kernel consumed round k of this one: no slot is
// overwritten early. The semaphores count up over the rows and are left at 0.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t dst0_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst1_addr = get_arg_val<uint32_t>(1);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    const uint32_t start_row = get_arg_val<uint32_t>(3);
    const uint32_t w0 = get_arg_val<uint32_t>(4);
    const uint32_t w1 = get_arg_val<uint32_t>(5);
    const uint32_t gi = get_arg_val<uint32_t>(6);  // this core's index in its group
    // then the group's cores' NOC (x, y), in group order

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    // 1: p's limbs hi (cb 16) and lo (cb 17); 2: the hi limb alone; 0: p
    constexpr bool split = get_compile_time_arg_val(1) == 1;
    constexpr uint32_t group = get_compile_time_arg_val(2);
    constexpr uint32_t sem_max_id = get_compile_time_arg_val(3);
    constexpr uint32_t sem_sum_id = get_compile_time_arg_val(4);
    constexpr auto dst0_args = TensorAccessorArgs<5>();
    constexpr auto dst1_args = TensorAccessorArgs<dst0_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb0 = 16;
    constexpr uint32_t cb1 = 17;
    constexpr uint32_t cb_part = 7;
    constexpr uint32_t cb_gmax = 8;
    constexpr uint32_t cb_gsum = 9;

    const uint32_t page0 = get_local_cb_interface(cb0).fifo_page_size;
    const auto s0 = TensorAccessor(dst0_args, dst0_addr);
    const auto s1 = TensorAccessor(dst1_args, dst1_addr);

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
    DataflowBuffer d0(cb0);
    for (uint32_t k = 0; k < num_rows; ++k) {
        const uint32_t r = start_row + k;
        if constexpr (group > 1) {
            swap(cb_gmax, gmax_base, sem_max, k);
            swap(cb_gsum, gsum_base, sem_sum, k);
        }
        for (uint32_t wt = w0; wt < w1; ++wt) {
            const uint32_t t = r * Wt + wt;
            d0.wait_front(1);
            noc.async_write(d0, s0, page0, {}, {.page_id = t});
            if constexpr (split) {
                DataflowBuffer d1(cb1);
                d1.wait_front(1);
                noc.async_write(d1, s1, get_local_cb_interface(cb1).fifo_page_size, {}, {.page_id = t});
                noc.async_writes_flushed();
                d0.pop_front(1);
                d1.pop_front(1);
            } else {
                noc.async_writes_flushed();
                d0.pop_front(1);
            }
        }
    }
    noc.async_write_barrier();
    if constexpr (group > 1) {
        noc_async_atomic_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_max) = 0;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_sum) = 0;
    }
}
