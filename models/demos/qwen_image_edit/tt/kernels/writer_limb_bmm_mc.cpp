// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer (and, on each group's first core, b sender) of the multicast precise limb batched matmul
// (limb_bmm_mc.cpp).
// Sender (is_sender): for every round of its group (batch bt = r / rpb) it streams both b limbs of bt once, K chunk
// by K chunk (KC tiles x Nt columns x 2 limbs; tile (l * KC + kk) * Nt + nt), each read from DRAM into one of three
// cb 2 staging slots and multicast (loopback: this core computes too) to the same slot of cb 1 on every core of the
// group once all of them have freed it (sender_limb_linear.cpp's per-slot credit counters). The delivered-chunk
// count is relayed from a staging semaphore to every core's receiver semaphore after the chunk (same NOC, linked),
// so it never lands before the data -- on this core too.
// Every core then writes its float32 output from cb 16: per round, tile (bt * Mt + r0 + j) * Nt + nt.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t first_round = get_arg_val<uint32_t>(1);
    const uint32_t core_index = get_arg_val<uint32_t>(2);
    const uint32_t bh_addr = get_arg_val<uint32_t>(3);
    const uint32_t bl_addr = get_arg_val<uint32_t>(4);
    const uint32_t x_start = get_arg_val<uint32_t>(5);
    const uint32_t y_start = get_arg_val<uint32_t>(6);
    const uint32_t x_end = get_arg_val<uint32_t>(7);
    const uint32_t y_end = get_arg_val<uint32_t>(8);
    // 0: b's lo limb is neither read nor multicast (limb_bmm_mc.cpp B_LO 0): each chunk's hi half alone goes out
    const uint32_t send_bl = get_arg_val<uint32_t>(9);
    // the output tensor's tile rows per batch item and this call's first tile row in it (a row block written in place
    // into a taller tensor; Mt and 0 for an output of its own)
    const uint32_t out_mt = get_arg_val<uint32_t>(10);
    const uint32_t out_row0 = get_arg_val<uint32_t>(11);

    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Nt = get_compile_time_arg_val(2);
    constexpr uint32_t R = get_compile_time_arg_val(3);
    constexpr uint32_t KC = get_compile_time_arg_val(4);
    constexpr uint32_t rounds = get_compile_time_arg_val(5);
    constexpr uint32_t rpb = get_compile_time_arg_val(6);
    constexpr uint32_t C = get_compile_time_arg_val(7);
    constexpr bool is_sender = get_compile_time_arg_val(8) != 0;
    constexpr auto dst_args = TensorAccessorArgs<9>();
    constexpr auto bh_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();
    constexpr auto bl_args = TensorAccessorArgs<bh_args.next_compile_time_args_offset()>();
    constexpr uint32_t sem_base = bl_args.next_compile_time_args_offset();
    constexpr uint32_t credit0_id = get_compile_time_arg_val(sem_base);
    constexpr uint32_t credit1_id = get_compile_time_arg_val(sem_base + 1);
    constexpr uint32_t credit2_id = get_compile_time_arg_val(sem_base + 2);
    constexpr uint32_t receiver_sem_id = get_compile_time_arg_val(sem_base + 3);
    constexpr uint32_t staging_sem_id = get_compile_time_arg_val(sem_base + 4);
    // b senders per group and this sender's index (it sends chunks i with i % NS == sidx), B_LO (chunk = both limbs)
    constexpr uint32_t NS = get_compile_time_arg_val(sem_base + 5);
    constexpr uint32_t sidx = get_compile_time_arg_val(sem_base + 6);
    constexpr uint32_t B_LO = get_compile_time_arg_val(sem_base + 7);
    constexpr uint32_t credit3_id = get_compile_time_arg_val(sem_base + 8);
    constexpr uint32_t receiver1_sem_id = get_compile_time_arg_val(sem_base + 9);

    constexpr uint32_t cb_b = 1;
    constexpr uint32_t cb_stage = 2;
    constexpr uint32_t cb_out = 16;
    Noc noc;

    if constexpr (is_sender) {
        const uint32_t page = get_local_cb_interface(cb_b).fifo_page_size;
        constexpr uint32_t chunk_tiles = (B_LO ? 2 : 1) * KC * Nt;
        const uint32_t chunk_bytes = chunk_tiles * page;
        const auto bh = TensorAccessor(bh_args, bh_addr);
        const auto bl = TensorAccessor(bl_args, bl_addr);
        DataflowBuffer ds(cb_stage);
        DataflowBuffer db(cb_b);
        const uint32_t stage_base = ds.get_write_ptr();
        const uint32_t dst_base = db.get_write_ptr();  // cb 1's base: the same address on every core of the group
        Semaphore<> receiver_sem(sidx == 0 ? receiver_sem_id : receiver1_sem_id);
        Semaphore<> staging_sem(staging_sem_id);
        Semaphore<> credit[4] = {
            Semaphore<>(credit0_id), Semaphore<>(credit1_id), Semaphore<>(credit2_id), Semaphore<>(credit3_id)};

        constexpr uint32_t slots = NS == 1 ? 3 : 4;
        constexpr uint32_t cpr = Kt / KC;
        constexpr uint32_t total = rounds * cpr;
        auto read_chunk = [&](uint32_t i) {
            const uint32_t bt = (first_round + i / cpr) / rpb;
            const uint32_t k0 = (i % cpr) * KC;
            const uint32_t off = (i % slots) * chunk_bytes;
            for (uint32_t kk = 0; kk < KC; ++kk) {
                for (uint32_t nt = 0; nt < Nt; ++nt) {
                    const uint32_t id = (bt * Kt + k0 + kk) * Nt + nt;
                    noc.async_read(bh, ds, page, {.page_id = id}, {.offset_bytes = off + (kk * Nt + nt) * page});
                    if (B_LO && send_bl) {
                        noc.async_read(
                            bl, ds, page, {.page_id = id}, {.offset_bytes = off + ((KC + kk) * Nt + nt) * page});
                    }
                }
            }
        };
        if (sidx < total) {
            read_chunk(sidx);
        }
        for (uint32_t i = sidx; i < total; i += NS) {
            noc.async_read_barrier();   // chunk i has landed in staging
            noc.async_write_barrier();  // this sender's multicasts so far have left L1
            if (i + NS < total) {
                read_chunk(i + NS);  // into this sender's other staging slot (its chunk i - NS's, already sent)
            }
            credit[i % slots].wait_min(C * (i / slots + 1));  // every core of the group has freed chunk i's slot
            const uint32_t off = (i % slots) * chunk_bytes;
            const MulticastEndpoint mcast_dst;
            noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
                CoreLocalMem<uint32_t>(stage_base + off),
                mcast_dst,
                (B_LO && !send_bl) ? chunk_bytes / 2 : chunk_bytes,  // the hi limb is the chunk's first half
                C,
                {},
                {.noc_x_start = x_start,
                 .noc_y_start = y_start,
                 .noc_x_end = x_end,
                 .noc_y_end = y_end,
                 .addr = dst_base + off},
                true);
            staging_sem.set(i / NS + 1);  // this sender's delivered count (its previous relay left L1 above)
            staging_sem.relay_multicast<NocOptions::MCAST_INCL_SRC>(
                noc, receiver_sem, x_start, y_start, x_end, y_end, C);
        }
        noc.async_write_barrier();
        for (auto& c : credit) {
            c.set(0);
        }
        staging_sem.set(0);
    }

    const uint32_t opage = get_local_cb_interface(cb_out).fifo_page_size;
    const auto s = TensorAccessor(dst_args, dst_addr);
    DataflowBuffer dfb(cb_out);
    for (uint32_t i = 0; i < rounds; ++i) {
        const uint32_t r = first_round + i;
        const uint32_t bt = r / rpb;
        const uint32_t r0 = ((r % rpb) * C + core_index) * R;
        dfb.wait_front(R * Nt);
        for (uint32_t j = 0; j < R; ++j) {
            for (uint32_t nt = 0; nt < Nt; ++nt) {
                noc.async_write(
                    dfb, s, opage, {.offset_bytes = (j * Nt + nt) * opage}, {.page_id = (bt * out_mt + out_row0 + r0 + j) * Nt + nt});
            }
        }
        noc.async_write_barrier();
        dfb.pop_front(R * Nt);
    }
}
