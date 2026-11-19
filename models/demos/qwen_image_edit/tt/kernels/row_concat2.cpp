// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// row_concat.cpp's splice (concat([a, b], dim=-2) of float32 tile tensors a [E, La, D], b [E, Lb, D], La off a tile
// boundary) with each output tile ASSEMBLED BY THE NOC straight from DRAM: output row r of tile (e, t, c) is row r of
// a (r < La), row r - La of b (La <= r < La + Lb) or 0.0 padding. A tile's face rows are 64 B each and consecutive
// rows of one face are contiguous, so every run of output rows that maps to consecutive rows of one source face is
// ONE read per column half (at most ~12 reads per tile; a tile wholly inside a is one 4 KB read) -- no word copies in
// L1. Two output buffers: tile i+1's reads are issued while tile i's write drains. Same bytes as row_concat.cpp.
// Compile-time: a, b, y accessor args. Runtime: addr a, b, y, first tile, tile count, La, Lb, Lat, Lbt, Lyt, Dt.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t addr_a = get_arg_val<uint32_t>(0);
    const uint32_t addr_b = get_arg_val<uint32_t>(1);
    const uint32_t addr_y = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    const uint32_t la = get_arg_val<uint32_t>(5);
    const uint32_t lb = get_arg_val<uint32_t>(6);
    const uint32_t lat = get_arg_val<uint32_t>(7);
    const uint32_t lbt = get_arg_val<uint32_t>(8);
    const uint32_t lyt = get_arg_val<uint32_t>(9);
    const uint32_t dt = get_arg_val<uint32_t>(10);

    constexpr auto args_a = TensorAccessorArgs<0>();
    constexpr auto args_b = TensorAccessorArgs<args_a.next_compile_time_args_offset()>();
    constexpr auto args_y = TensorAccessorArgs<args_b.next_compile_time_args_offset()>();
    const auto s_a = TensorAccessor(args_a, addr_a);
    const auto s_b = TensorAccessor(args_b, addr_b);
    const auto s_y = TensorAccessor(args_y, addr_y);
    constexpr uint32_t bytes = 4096, face = 1024, row = 64;

    // two output tiles (c_0's two pages, never pushed)
    cb_reserve_back(0, 2);
    const uint32_t l1_base = get_write_ptr(0);
    const uint32_t ly = la + lb;

    for (uint32_t n = 0; n < count; ++n) {
        const uint32_t i = first + n;
        const uint32_t l1_y = l1_base + (n & 1) * bytes;
        if (n >= 2) {
            noc_async_writes_flushed();  // (this buffer's write, two tiles back, has left L1)
        }
        const uint32_t e = i / (lyt * dt);
        const uint32_t rem = i - e * lyt * dt;
        const uint32_t t = rem / dt;
        const uint32_t c = rem - t * dt;
        const uint32_t r0 = 32 * t;
        if (r0 + 32 <= la) {  // wholly inside a: the tile itself
            noc_async_read(s_a.get_noc_addr((e * lat + t) * dt + c), l1_y, bytes);
        } else {
            uint32_t k = 0;
            while (k < 32) {
                const uint32_t r = r0 + k;
                const uint32_t dst = (k < 16 ? 0 : 2 * face) + (k % 16) * row;  // output row k, column half 0
                const uint32_t left_out = 16 - k % 16;                           // rows left in this output face
                if (r < la) {  // rows of a: same tile, same row
                    uint32_t run = la - r < left_out ? la - r : left_out;
                    const uint64_t src = s_a.get_noc_addr((e * lat + t) * dt + c, dst);
                    noc_async_read(src, l1_y + dst, run * row);
                    noc_async_read(src + face, l1_y + dst + face, run * row);
                    k += run;
                } else if (r < ly) {  // rows of b, shifted by La
                    const uint32_t rb = r - la;
                    const uint32_t tb = rb / 32, kb = rb % 32;
                    const uint32_t left_src = 16 - kb % 16;  // rows left in this source face
                    uint32_t run = left_out < left_src ? left_out : left_src;
                    if (ly - r < run) {
                        run = ly - r;
                    }
                    const uint32_t src_off = (kb < 16 ? 0 : 2 * face) + (kb % 16) * row;
                    const uint64_t src = s_b.get_noc_addr((e * lbt + tb) * dt + c, src_off);
                    noc_async_read(src, l1_y + dst, run * row);
                    noc_async_read(src + face, l1_y + dst + face, run * row);
                    k += run;
                } else {  // padding rows: 0.0 (as tilize_with_val_padding writes)
                    auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_y + dst);
                    for (uint32_t w = 0; w < 16; ++w) {
                        d[w] = 0;
                        d[w + face / 4] = 0;
                    }
                    k += 1;
                }
            }
        }
        noc_async_read_barrier();
        noc_async_write(l1_y, s_y.get_noc_addr(i), bytes);
    }
    noc_async_write_barrier();
}
