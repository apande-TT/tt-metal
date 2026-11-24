// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Weight sender of the two-limb linear (limb_linear.cpp), on one core outside the compute rectangle. For every
// work unit round it streams its column group's slice of the weight (Ntg columns from n0) once, column block
// (nb tiles) outer and K chunk (kc tiles) inner, each chunk read from DRAM into one of three cb 1 slots
// (tile kk * nb + c = w[k0 + kk, n0 + c]) and multicast to the same L1 address on every compute core of its
// group once all of them have freed that slot; the next chunk's DRAM reads overlap this one's wait and multicast.
// The sender's own cb 1 is only a staging ring (no consumer here): its slots sit at the receivers' cb 1 addresses.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"

void kernel_main() {
    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t x_start = get_arg_val<uint32_t>(1);
    const uint32_t y_start = get_arg_val<uint32_t>(2);
    const uint32_t x_end = get_arg_val<uint32_t>(3);
    const uint32_t y_end = get_arg_val<uint32_t>(4);
    const uint32_t n0 = get_arg_val<uint32_t>(5);  // first output column tile of this sender's column group

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Ntg = get_compile_time_arg_val(2);  // column tiles of this column group
    constexpr uint32_t nb = get_compile_time_arg_val(3);
    constexpr uint32_t kc = get_compile_time_arg_val(4);
    constexpr uint32_t rounds = get_compile_time_arg_val(5);
    constexpr uint32_t num_dests = get_compile_time_arg_val(6);
    constexpr auto w_args = TensorAccessorArgs<7>();
    constexpr uint32_t sender_sem_id = get_compile_time_arg_val(w_args.next_compile_time_args_offset());
    constexpr uint32_t receiver_sem_id = get_compile_time_arg_val(w_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t slot1_sem_id = get_compile_time_arg_val(w_args.next_compile_time_args_offset() + 2);
    constexpr uint32_t slot2_sem_id = get_compile_time_arg_val(w_args.next_compile_time_args_offset() + 3);
    // this core is sender s_idx of n_send: it streams chunks s_idx, s_idx + n_send, ... (its own credit counters and
    // delivered count; the receivers track each sender's count)
    constexpr uint32_t s_idx = get_compile_time_arg_val(w_args.next_compile_time_args_offset() + 4);
    constexpr uint32_t n_send = get_compile_time_arg_val(w_args.next_compile_time_args_offset() + 5);

    constexpr uint32_t cb_w = 1;
    const uint32_t page = get_local_cb_interface(cb_w).fifo_page_size;
    constexpr uint32_t chunk_tiles = kc * nb;
    const uint32_t chunk_bytes = chunk_tiles * page;
    const auto w = TensorAccessor(w_args, w_addr);

    Noc noc;
    DataflowBuffer dw(cb_w);
    const uint32_t base = dw.get_write_ptr();
    Semaphore<> receiver_sem(receiver_sem_id);
    // credits, one counter per slot: each receiver grants slot s once per use, and only after it has received the
    // slot's previous chunk (which went out once every receiver had granted that use), so slot s's counter reaches
    // num_dests * (use + 1) exactly when every receiver has freed it; the count of delivered chunks (receiver_sem,
    // local copy) is multicast after each chunk
    Semaphore<> credit[3] = {Semaphore<>(sender_sem_id), Semaphore<>(slot1_sem_id), Semaphore<>(slot2_sem_id)};

    // three staging slots, the receivers' cb 1 three chunks deep: chunk i + 1 is read from DRAM into the slot whose
    // multicast (chunk i - 2) has left L1 while chunk i waits for the receivers and is multicast
    constexpr uint32_t slots = 3;
    constexpr uint32_t chunks_per_round = (Ntg / nb) * (Kt / kc);
    constexpr uint32_t total = rounds * chunks_per_round;
    auto read_chunk = [&](uint32_t i) {
        const uint32_t c = i % chunks_per_round;
        const uint32_t nblk = c / (Kt / kc);
        const uint32_t kch = c % (Kt / kc);
        const uint32_t off = (i % slots) * chunk_bytes;
        for (uint32_t kk = 0; kk < kc; ++kk) {
            for (uint32_t cc = 0; cc < nb; ++cc) {
                const uint32_t id = (kch * kc + kk) * Nt + n0 + nblk * nb + cc;
                noc.async_read(w, dw, page, {.page_id = id}, {.offset_bytes = off + (kk * nb + cc) * page});
            }
        }
    };
    static_assert(n_send == 1 || n_send == 2, "slot / sender pairs repeat every slots * n_send chunks");
    if (s_idx < total) {
        read_chunk(s_idx);
    }
    uint32_t sent = 0;  // chunks this core has delivered
    for (uint32_t i = s_idx; i < total; i += n_send) {
        noc.async_read_barrier();   // chunk i has landed
        noc.async_write_barrier();  // this core's multicasts so far have left L1
        if (i + n_send < total) {
            read_chunk(i + n_send);  // into a slot none of this core's in-flight multicasts uses
        }
        // every receiver has freed chunk i's slot: this (sender, slot) pair's use i / (slots * n_send)
        credit[i % slots].wait_min(num_dests * (i / (slots * n_send) + 1));
        const uint32_t addr = base + (i % slots) * chunk_bytes;
        const MulticastEndpoint mcast_dst;
        noc.async_write_multicast(
            CoreLocalMem<uint32_t>(addr),
            mcast_dst,
            chunk_bytes,
            num_dests,
            {},
            {.noc_x_start = x_start, .noc_y_start = y_start, .noc_x_end = x_end, .noc_y_end = y_end, .addr = addr},
            true);
#ifdef ARCH_BLACKHOLE
        noc.async_writes_flushed();
#endif
        receiver_sem.set(++sent);  // the previous count's multicast has left L1 (write barrier above)
        receiver_sem.set_multicast(noc, x_start, y_start, x_end, y_end, num_dests);
    }
    noc.async_write_barrier();
    // every credit has arrived (the last wait counted them all) and every count has left: leave both semaphores at
    // 0 for the next program on these cores (a cached program's semaphores keep their last values)
    for (auto& c : credit) {
        c.set(0);
    }
    receiver_sem.set(0);
}
