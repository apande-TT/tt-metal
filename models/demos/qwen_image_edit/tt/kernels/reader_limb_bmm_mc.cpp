// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Receiver reader of the multicast precise limb batched matmul (limb_bmm_mc.cpp). Round r (first_round + i) of
// this core: batch bt = r / rpb, output tile rows [r0, r0 + R) with r0 = ((r % rpb) * C + core_index) * R.
// Per K chunk (KC tiles) it reads this core's rows of both a limbs from DRAM into cb 0 (row j: ah[kk] at
// (2 * j) * KC + kk, al[kk] at (2 * j + 1) * KC + kk), then takes the chunk of both b limbs that the group's
// sender multicasts into cb 1 (credit protocol of reader_limb_linear.cpp: one credit counter per cb 1 slot).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"

void kernel_main() {
    const uint32_t ah_addr = get_arg_val<uint32_t>(0);
    const uint32_t al_addr = get_arg_val<uint32_t>(1);
    const uint32_t first_round = get_arg_val<uint32_t>(2);
    const uint32_t core_index = get_arg_val<uint32_t>(3);
    const uint32_t sender_x = get_arg_val<uint32_t>(4);
    const uint32_t sender_y = get_arg_val<uint32_t>(5);
    // 0: a's lo limb is not read (limb_bmm_mc.cpp A_LO 0: ah @ bh + ah @ bl only; its cb 0 slots are left unread)
    const uint32_t read_al = get_arg_val<uint32_t>(6);
    const uint32_t scale_addr = get_arg_val<uint32_t>(7);  // has_scale: the rows' float32 factors [.., M, 1]

    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Nt = get_compile_time_arg_val(2);
    constexpr uint32_t R = get_compile_time_arg_val(3);
    constexpr uint32_t KC = get_compile_time_arg_val(4);
    constexpr uint32_t rounds = get_compile_time_arg_val(5);
    constexpr uint32_t rpb = get_compile_time_arg_val(6);  // rounds per batch item
    constexpr uint32_t C = get_compile_time_arg_val(7);    // cores per group
    constexpr auto ah_args = TensorAccessorArgs<8>();
    constexpr auto al_args = TensorAccessorArgs<ah_args.next_compile_time_args_offset()>();
    constexpr uint32_t sem_base = al_args.next_compile_time_args_offset();
    constexpr uint32_t credit0_id = get_compile_time_arg_val(sem_base);
    constexpr uint32_t credit1_id = get_compile_time_arg_val(sem_base + 1);
    constexpr uint32_t credit2_id = get_compile_time_arg_val(sem_base + 2);
    constexpr uint32_t receiver_sem_id = get_compile_time_arg_val(sem_base + 3);
    // the output rows' scale tiles (limb_bmm_mc.cpp SCALE), R per round into cb 3
    constexpr bool has_scale = get_compile_time_arg_val(sem_base + 5) != 0;
    constexpr auto sc_args = TensorAccessorArgs<sem_base + 6>();
    constexpr uint32_t tail = sc_args.next_compile_time_args_offset();
    // b senders per group (2: chunk i from sender i % 2 -- the group's first core, then its last -- four cb 1 slots,
    // slot j's credits on sender j % 2, each sender's delivered count on its own receiver semaphore)
    constexpr uint32_t NS = get_compile_time_arg_val(tail);
    constexpr uint32_t B_LO = get_compile_time_arg_val(tail + 1);
    constexpr uint32_t credit3_id = get_compile_time_arg_val(tail + 2);
    constexpr uint32_t receiver1_sem_id = get_compile_time_arg_val(tail + 3);

    constexpr uint32_t cb_a = 0;
    constexpr uint32_t cb_b = 1;
    const uint32_t page = get_local_cb_interface(cb_a).fifo_page_size;
    const auto ah = TensorAccessor(ah_args, ah_addr);
    const auto al = TensorAccessor(al_args, al_addr);

    Noc noc;
    DataflowBuffer da(cb_a);
    DataflowBuffer db(cb_b);
    Semaphore<> receiver_sem(receiver_sem_id);
    Semaphore<> receiver1_sem(receiver1_sem_id);
    const uint32_t credit_ids[4] = {credit0_id, credit1_id, credit2_id, credit3_id};
    const uint32_t sender1_x = get_arg_val<uint32_t>(8);
    const uint32_t sender1_y = get_arg_val<uint32_t>(9);

    constexpr uint32_t slots = NS == 1 ? 3 : 4;  // cb 1 holds three (one sender) / four (two senders) chunks
    constexpr uint32_t chunk = (B_LO ? 2 : 1) * KC * Nt;
    constexpr uint32_t cpr = Kt / KC;  // chunks per round
    constexpr uint32_t total = rounds * cpr;
    uint32_t granted = 0;
    uint32_t got = 0;
    auto grant = [&]() {
        while (granted < total && granted < got + slots) {
            db.reserve_back((granted - got + 1) * chunk);
            if (NS == 1 || granted % 2 == 0) {
                Semaphore<>(credit_ids[granted % slots]).up(noc, sender_x, sender_y, 1);
            } else {
                Semaphore<>(credit_ids[granted % slots]).up(noc, sender1_x, sender1_y, 1);
            }
            ++granted;
        }
    };
    grant();
    for (uint32_t i = 0; i < rounds; ++i) {
        const uint32_t r = first_round + i;
        const uint32_t bt = r / rpb;
        const uint32_t r0 = ((r % rpb) * C + core_index) * R;
        if constexpr (has_scale) {
            const auto sc = TensorAccessor(sc_args, scale_addr);
            DataflowBuffer ds(3);
            const uint32_t spage = get_local_cb_interface(3).fifo_page_size;
            ds.reserve_back(R);
            for (uint32_t j = 0; j < R; ++j) {
                noc.async_read(sc, ds, spage, {.page_id = bt * Mt + r0 + j}, {.offset_bytes = j * spage});
            }
            noc.async_read_barrier();
            ds.push_back(R);
        }
        for (uint32_t c = 0; c < cpr; ++c) {
            const uint32_t k0 = c * KC;
            da.reserve_back(2 * R * KC);
            for (uint32_t j = 0; j < R; ++j) {
                const uint32_t base = (bt * Mt + r0 + j) * Kt + k0;
                for (uint32_t kk = 0; kk < KC; ++kk) {
                    noc.async_read(ah, da, page, {.page_id = base + kk}, {.offset_bytes = (2 * j * KC + kk) * page});
                    if (read_al) {
                        noc.async_read(
                            al, da, page, {.page_id = base + kk}, {.offset_bytes = ((2 * j + 1) * KC + kk) * page});
                    }
                }
            }
            noc.async_read_barrier();
            da.push_back(2 * R * KC);

            if (NS == 1) {
                receiver_sem.wait_min(got + 1);  // the sender has delivered chunk `got`
            } else if (got % 2 == 0) {
                receiver_sem.wait_min(got / 2 + 1);  // sender 0 has delivered chunk `got`
            } else {
                receiver1_sem.wait_min(got / 2 + 1);  // sender 1 has delivered chunk `got`
            }
            db.push_back(chunk);
            ++got;
            grant();
        }
    }
    // the sender's last count has landed: leave the semaphore at 0 for the next program on this core
    receiver_sem.set(0);
    if constexpr (NS > 1) {
        receiver1_sem.set(0);
    }
}
