// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the fused QK^T + streamed softmax (qk_softmax_stream.cpp): instead of the float32 logits s = q @ k^T
// (written to DRAM by a QK^T program and streamed back three times), it streams q's bf16 hi limb, one tile row of Kt
// tiles per logit tile row, and keeps the bf16 hi limb of k for this core's logit columns [w0, w1) -- Kt tiles per
// column, one (n, h) head at a time -- resident in cb_k: the compute kernel forms each s tile itself.
// The mask (row 0 of each tile only, as reader_softmax_stream.cpp) is streamed for the two passes that add it (max,
// exp + sum); the fill_pad padding masks are written once.
// Row r is (n, h, ht) with r = (n * H + h) * Ht + ht; q's tile (r, kt) is page r * Kt + kt, k's tile (wt, kt) of head
// nh = r / Ht is page (nh * Wt + wt) * Kt + kt; the mask batch is n, or 0 for a mask shared by all.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_dataflow_common.hpp"

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t mask_addr = get_arg_val<uint32_t>(2);
    const uint32_t num_rows = get_arg_val<uint32_t>(3);
    const uint32_t start_row = get_arg_val<uint32_t>(4);
    const uint32_t mask_tiles = get_arg_val<uint32_t>(5);  // the mask can be non-zero only in tiles [0, mask_tiles)
    const uint32_t w0 = get_arg_val<uint32_t>(6);  // this core's logit tiles of each row: [w0, w1) (multiples of batch)
    const uint32_t w1 = get_arg_val<uint32_t>(7);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t Ht = get_compile_time_arg_val(1);
    constexpr uint32_t H = get_compile_time_arg_val(2);
    constexpr uint32_t mask_batches = get_compile_time_arg_val(3);
    constexpr bool has_mask = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t w_mod = get_compile_time_arg_val(5);  // Sk % 32
    constexpr uint32_t h_mod = get_compile_time_arg_val(6);  // Sq % 32
    constexpr uint32_t batch = get_compile_time_arg_val(7);
    constexpr uint32_t Kt = get_compile_time_arg_val(8);  // head dim tiles
    // the passes that add the mask (2: max and exp; 1: the compute kernel adds it once, into its cached x)
    constexpr uint32_t mask_passes = get_compile_time_arg_val(9);
    constexpr auto q_args = TensorAccessorArgs<10>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_mask = 1;
    constexpr uint32_t cb_pad = 5;
    constexpr uint32_t cb_q = 11;
    constexpr uint32_t cb_k = 12;
    const uint32_t mpage = get_local_cb_interface(cb_mask).fifo_page_size;
    const uint32_t bpage = get_local_cb_interface(cb_q).fifo_page_size;
    const auto q = TensorAccessor(q_args, q_addr);
    const auto k = TensorAccessor(k_args, k_addr);
    const auto mask = TensorAccessor(mask_args, mask_addr);
    const uint32_t span = w1 - w0;

    Noc noc;
    DataflowBuffer m(cb_mask);
    DataflowBuffer qb(cb_q);
    DataflowBuffer kb(cb_k);
    if constexpr (w_mod != 0 || h_mod != 0) {  // right, bottom, corner (those present), as fill_pad's masks
        constexpr uint32_t one = 0x3F800000u;  // fill_pad's MASK_VALUE for float32
        constexpr uint32_t num_pad = (w_mod != 0) + (h_mod != 0) + (w_mod != 0 && h_mod != 0);
        DataflowBuffer pad(cb_pad);
        pad.reserve_back(num_pad);
        auto* p = reinterpret_cast<uint32_t*>(pad.get_write_ptr());
        constexpr uint32_t tile = 1024;
        if constexpr (w_mod != 0) {
            generate_mask_tile<uint32_t, w_mod, 32, 32>(p, one);
            p += tile;
        }
        if constexpr (h_mod != 0) {
            generate_mask_tile<uint32_t, 32, h_mod, 32>(p, one);
            p += tile;
        }
        if constexpr (w_mod != 0 && h_mod != 0) {
            generate_mask_tile<uint32_t, w_mod, h_mod, 32>(p, one);
        }
        pad.push_back(num_pad);
    }
    if constexpr (has_mask) {  // zero the 2 * batch mask tiles once (only row 0 is ever written below)
        auto* z = reinterpret_cast<volatile uint32_t*>(m.get_write_ptr());
        for (uint32_t i = 0; i < 2 * batch * (mpage / 4); ++i) {
            z[i] = 0;
        }
    }
    uint32_t head = 0xFFFFFFFFu;
    for (uint32_t r = start_row; r < start_row + num_rows; ++r) {
        const uint32_t nh = r / Ht;
        if (nh != head) {  // this head's k columns [w0, w1) (the compute kernel pops the previous head's first)
            head = nh;
            kb.reserve_back(span * Kt);
            for (uint32_t wt = w0; wt < w1; ++wt) {
                for (uint32_t kt = 0; kt < Kt; ++kt) {
                    noc.async_read(
                        k,
                        kb,
                        bpage,
                        {.page_id = (nh * Wt + wt) * Kt + kt},
                        {.offset_bytes = ((wt - w0) * Kt + kt) * bpage});
                }
            }
            noc.async_read_barrier();
            kb.push_back(span * Kt);
        }
        qb.reserve_back(Kt);
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            noc.async_read(q, qb, bpage, {.page_id = r * Kt + kt}, {.offset_bytes = kt * bpage});
        }
        noc.async_read_barrier();
        qb.push_back(Kt);
        if constexpr (has_mask) {
            const uint32_t key = mask_batches == 1 ? 0 : r / Ht / H;
            for (uint32_t pass = 0; pass < mask_passes; ++pass) {
                for (uint32_t wt = w0; wt < w1 && wt < mask_tiles; wt += batch) {
                    m.reserve_back(batch);
                    for (uint32_t j = 0; j < batch; ++j) {  // row 0 of face 0 (cols 0..15) and face 1 (cols 16..31)
                        const uint32_t pid = key * Wt + wt + j;
                        noc.async_read(mask, m, 64, {.page_id = pid, .offset_bytes = 0}, {.offset_bytes = j * mpage});
                        noc.async_read(
                            mask, m, 64, {.page_id = pid, .offset_bytes = 1024}, {.offset_bytes = j * mpage + 1024});
                    }
                    noc.async_read_barrier();
                    m.push_back(batch);
                }
            }
        }
    }
}
