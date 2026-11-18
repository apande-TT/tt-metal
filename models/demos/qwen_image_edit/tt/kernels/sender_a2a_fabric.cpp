// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Sender of the fabric all_to_all (a2a_fabric.py). One core per (fabric link, direction) on every device of the
// cluster axis, each holding that one connection; its ready / done signals go to the PARTNER core (same link, other
// direction) of the other chips, the core that serves the reverse route. Output block d of device e holds source
// device d's block e (B items of T pages), so block-local page u lands at output page me * B * T + u on device e
// (the output is replicated with one layout on every device).
//   1. ready: atomic-inc the partner's ready semaphore on every chip that sends to this one over that partner -- it may
//      now write into this device's output.
//   2. (the device's own block is copied by copy_a2a_local.cpp on the cores that hold no link)
//   3. wait for a ready from every destination, then unicast this core's share of block e to each destination e
//      (num_hops = |e - me|, one packet per page, over the connection toward e).
//   4. done: atomic-inc the partner's done semaphore on every destination; wait for a done from every chip that sends
//      here (their pages to this device have landed), reset both semaphores.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"

void kernel_main() {
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_hdr = 1;
    constexpr uint32_t n_hdr = get_compile_time_arg_val(0);  // header slots = pages in flight before a flush
    constexpr uint32_t cb_pages = get_compile_time_arg_val(1);  // cb 0 capacity in pages
    constexpr uint32_t hdr_size = get_compile_time_arg_val(2);  // header slot stride in bytes
    constexpr auto dst_args = TensorAccessorArgs<3>();

    uint32_t a = 0;
    const uint32_t dst_addr = get_arg_val<uint32_t>(a++);
    const uint32_t page_size = get_arg_val<uint32_t>(a++);
    a++;  // T (the reader's)
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t link = get_arg_val<uint32_t>(a++);
    const uint32_t L = get_arg_val<uint32_t>(a++);
    const uint32_t BT = get_arg_val<uint32_t>(a++);  // pages per output block (B items x T pages)
    a++;  // nT (the reader's)
    const uint32_t n_dests = get_arg_val<uint32_t>(a++);
    const uint32_t dests_at = a;  // (e, hops, forward) per destination
    a += 3 * n_dests;
    const uint32_t n_in = get_arg_val<uint32_t>(a++);  // devices that send to this one over the partner core
    const uint32_t in_at = a;                          // (hops, forward) per such device
    a += 2 * n_in;
    const uint32_t ready_sem = get_arg_val<uint32_t>(a++);
    const uint32_t done_sem = get_arg_val<uint32_t>(a++);
    const uint32_t partner_x = get_arg_val<uint32_t>(a++);  // the core that signals / is signalled on the other chips
    const uint32_t partner_y = get_arg_val<uint32_t>(a++);
    size_t conn_idx = a;  // has_forward, [forward args], has_backward, [backward args]

    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(conn_idx);

    const auto dst = TensorAccessor(dst_args, dst_addr, page_size);
    const uint32_t cb_base = get_read_ptr(cb_in);  // nothing popped yet: the fifo start
    uint32_t popped = 0;  // pages popped so far (the read pointer is cb_base + popped % cb_pages pages)

    cb_reserve_back(cb_hdr, 1);
    const uint32_t hdr_base = get_write_ptr(cb_hdr);  // n_hdr data headers + 1 semaphore header
    cb_push_back(cb_hdr, 1);
    auto* sem_hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + n_hdr * hdr_size);

    fabric.open_finish();

    auto conn_to = [&](uint32_t i) -> tt::tt_fabric::WorkerToFabricEdmSender& {
        return get_arg_val<uint32_t>(dests_at + 3 * i + 2) ? fabric.get_forward_connection()
                                                            : fabric.get_backward_connection();
    };
    // an atomic inc of the partner core's semaphore `sem_addr` on the chip `hops` away over the given connection
    auto send_inc = [&](uint32_t hops, bool forward, uint32_t sem_addr) {
        const uint64_t noc = get_noc_addr(partner_x, partner_y, sem_addr);
        fabric_set_unicast_route<false>((tt::tt_fabric::LowLatencyPacketHeader*)sem_hdr, hops);
        sem_hdr->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{noc, 1});
        auto& c = forward ? fabric.get_forward_connection() : fabric.get_backward_connection();
        c.wait_for_empty_write_slot();
        c.send_payload_flush_blocking_from_address((uint32_t)sem_hdr, sizeof(PACKET_HEADER_TYPE));
    };

    // 1. ready: to the partner core of every chip that sends to this one (its writes may now land here)
    for (uint32_t i = 0; i < n_in; ++i) {
        send_inc(get_arg_val<uint32_t>(in_at + 2 * i), get_arg_val<uint32_t>(in_at + 2 * i + 1) != 0, ready_sem);
    }

    // 3. remote blocks
    auto* ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem);
    noc_semaphore_wait(ready_ptr, n_dests);
    noc_semaphore_set(ready_ptr, 0);
    uint32_t in_flight = 0;
    for (uint32_t i = 0; i < n_dests; ++i) {
        const uint32_t hops = get_arg_val<uint32_t>(dests_at + 3 * i + 1);
        auto& c = conn_to(i);
        for (uint32_t u = link; u < BT; u += L) {
            cb_wait_front(cb_in, in_flight + 1);
            const uint32_t l1 = cb_base + ((popped + in_flight) % cb_pages) * page_size;
            auto* hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + in_flight * hdr_size);
            fabric_set_unicast_route<false>((tt::tt_fabric::LowLatencyPacketHeader*)hdr, hops);
            tt::tt_fabric::linear::to_noc_unicast_write(page_size, hdr, me * BT + u, dst);
            perform_payload_send<false, false>(c, l1, page_size, hdr);
            if (++in_flight == n_hdr) {
                noc_async_writes_flushed();
                for (uint32_t k = 0; k < n_hdr; ++k) {  // one page at a time: the fifo wraps on a page boundary
                    cb_pop_front(cb_in, 1);
                }
                popped += n_hdr;
                in_flight = 0;
            }
        }
    }
    if (in_flight) {
        noc_async_writes_flushed();
        for (uint32_t k = 0; k < in_flight; ++k) {
            cb_pop_front(cb_in, 1);
        }
    }

    // 4. done: to the partner core of every destination (behind its pages on the same route); then wait for a done
    // from every chip that sends to this one
    for (uint32_t i = 0; i < n_dests; ++i) {
        send_inc(get_arg_val<uint32_t>(dests_at + 3 * i + 1), get_arg_val<uint32_t>(dests_at + 3 * i + 2) != 0, done_sem);
    }
    auto* done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_sem);
    noc_semaphore_wait(done_ptr, n_in);
    noc_semaphore_set(done_ptr, 0);
    fabric.close();
    noc_async_write_barrier();
}
