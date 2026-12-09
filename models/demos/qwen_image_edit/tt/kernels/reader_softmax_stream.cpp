// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the streamed attention softmax (softmax_stream.cpp), for rows too long to keep in L1: each tile row r
// of this core is streamed three times (max pass, exp + sum pass, divide pass), `batch` logit tiles per barrier
// through a 2 * batch tile buffer. With a mask, each logit batch's mask tiles come with it through their own
// 2 * batch tile buffer, read as only the tile row the ROW broadcast uses (row 0 of faces 0 and 1: 2 x 64 bytes
// of each float32 tile); that buffer is zeroed once, so its other rows are 0, never stale data.
// Row r is (n, h, ht) with r = (n * H + h) * Ht + ht; the mask batch is n, or 0 for a mask shared by all.
// With implicit tile padding it first writes fill_pad's right / bottom / corner padding mask tiles once.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_dataflow_common.hpp"

void kernel_main() {
    const uint32_t s_addr = get_arg_val<uint32_t>(0);
    const uint32_t mask_addr = get_arg_val<uint32_t>(1);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    const uint32_t start_row = get_arg_val<uint32_t>(3);
    // the first `cached` tiles of each row (of [w0, w1)) are kept in L1 (cb_cache) by pass 1 and re-read from there by passes
    // 2 and 3 (a multiple of batch): fewer DRAM reads of the row, the same bits
    const uint32_t cached = get_arg_val<uint32_t>(4);
    // the mask can be non-zero only in tiles [0, mask_tiles) (a multiple of batch): no mask read past them
    const uint32_t mask_tiles = get_arg_val<uint32_t>(5);
    // this core's tiles of each row, [w0, w1) (multiples of batch): a row split over a core group (softmax_stream.cpp)
    const uint32_t w0 = get_arg_val<uint32_t>(6);
    const uint32_t w1 = get_arg_val<uint32_t>(7);
    // all of [w0, w1) cached and pass 2 packs e over it (softmax_stream.cpp's ecache): pass 3 reads nothing, and a
    // row's cache writes wait for the previous row's token on cb_row to be popped (its pass 3 done with the cache)
    const bool ecache = get_arg_val<uint32_t>(8) != 0;
    constexpr uint32_t cb_row = 10;

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t Ht = get_compile_time_arg_val(1);
    constexpr uint32_t H = get_compile_time_arg_val(2);
    constexpr uint32_t mask_batches = get_compile_time_arg_val(3);
    constexpr bool has_mask = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t w_mod = get_compile_time_arg_val(5);  // Sk % 32
    constexpr uint32_t h_mod = get_compile_time_arg_val(6);  // Sq % 32
    constexpr uint32_t batch = get_compile_time_arg_val(7);
    constexpr auto s_args = TensorAccessorArgs<8>();
    constexpr auto mask_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_s = 2;  // streamed logit tiles
    constexpr uint32_t cb_mask = 1;
    constexpr uint32_t cb_pad = 5;
    constexpr uint32_t cb_cache = 6;  // the row's cached tiles (never pushed: the compute kernel does not see it)
    const uint32_t page = get_local_cb_interface(cb_s).fifo_page_size;
    const auto s = TensorAccessor(s_args, s_addr);
    const auto mask = TensorAccessor(mask_args, mask_addr);

    Noc noc;
    DataflowBuffer in(cb_s);
    DataflowBuffer m(cb_mask);
    const uint32_t cache_base = cached ? get_write_ptr(cb_cache) : 0;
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
        for (uint32_t i = 0; i < 2 * batch * (page / 4); ++i) {
            z[i] = 0;
        }
    }
    for (uint32_t r = start_row; r < start_row + num_rows; ++r) {
        const uint32_t key = mask_batches == 1 ? 0 : r / Ht / H;
        if (ecache) {
            cb_reserve_back(cb_row, 1);
            cb_push_back(cb_row, 1);
        }
        for (uint32_t pass = 0; pass < (ecache ? 2u : 3u); ++pass) {
            for (uint32_t wt = w0; wt < w1; wt += batch) {
                const bool masked = wt < mask_tiles;
                if (has_mask && masked) {
                    m.reserve_back(batch);
                    for (uint32_t k = 0; k < batch; ++k) {  // row 0 of face 0 (cols 0..15) and face 1 (cols 16..31)
                        const uint32_t pid = key * Wt + wt + k;
                        noc.async_read(mask, m, 64, {.page_id = pid, .offset_bytes = 0}, {.offset_bytes = k * page});
                        noc.async_read(
                            mask, m, 64, {.page_id = pid, .offset_bytes = 1024}, {.offset_bytes = k * page + 1024});
                    }
                }
                in.reserve_back(batch);
                const bool hit = wt - w0 < cached;  // cached is a multiple of batch: a whole batch hits or misses
                if (hit && pass > 0) {
                    const uint32_t dst = get_write_ptr(cb_s);
                    noc_async_read(get_noc_addr(cache_base + (wt - w0) * page), dst, batch * page);
                    noc_async_read_barrier();
                } else {
                    for (uint32_t k = 0; k < batch; ++k) {
                        noc.async_read(s, in, page, {.page_id = r * Wt + wt + k}, {.offset_bytes = k * page});
                    }
                }
                noc.async_read_barrier();
                if (hit && pass == 0) {
                    const uint32_t src = get_write_ptr(cb_s);
                    noc_async_write(src, get_noc_addr(cache_base + (wt - w0) * page), batch * page);
                    noc_async_write_barrier();
                }
                if (has_mask && masked) {
                    m.push_back(batch);
                }
                in.push_back(batch);
            }
        }
    }
}
