// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// concat([a, b], dim=-2) of float32 tile tensors a [E, La, D], b [E, Lb, D] whose join La is OFF a tile boundary, as
// one data-movement pass (ttnn.concat untilizes both, concatenates row-major and re-tilizes -- four ops). Output tile
// (e, t, c) holds rows 32t .. 32t + 31 of the joined sequence: row r < La is row r of a (a's tile t, the same row
// in the tile), La <= r < La + Lb is row r - La of b (one of b's tiles t0, t0 + 1), any later row is the 0.0 padding
// tilize_with_val_padding writes. Each row is two 64 B face rows (faces 0/1 for rows 0-15, 2/3 for rows 16-31),
// copied in L1 from the source tiles into the output tile, which is then written out.
// Compile-time: a, b, y accessor args. Runtime: addr a, b, y, first tile, tile count, La, Lb, Lat (a's tile rows),
// Lbt, Lyt (y's tile rows), Dt.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void copy_row(uint32_t dst, uint32_t drow, uint32_t src, uint32_t srow) {
    // one tile row of a float32 tile: 16 words in each of its two faces
    const uint32_t dbase = (drow < 16 ? 0 : 512) + (drow % 16) * 16;
    const uint32_t sbase = (srow < 16 ? 0 : 512) + (srow % 16) * 16;
    auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    auto* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    for (uint32_t k = 0; k < 16; ++k) {
        d[dbase + k] = s[sbase + k];
        d[dbase + 256 + k] = s[sbase + 256 + k];
    }
}

FORCE_INLINE void zero_row(uint32_t dst, uint32_t drow) {
    const uint32_t dbase = (drow < 16 ? 0 : 512) + (drow % 16) * 16;
    auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t k = 0; k < 16; ++k) {
        d[dbase + k] = 0;
        d[dbase + 256 + k] = 0;
    }
}

}  // namespace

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
    constexpr uint32_t bytes = 4096;

    // scratch: a's tile, b's two tiles, the output tile (c_0's four pages, never pushed)
    cb_reserve_back(0, 4);
    const uint32_t l1_a = get_write_ptr(0);
    const uint32_t l1_b0 = l1_a + bytes, l1_b1 = l1_a + 2 * bytes, l1_y = l1_a + 3 * bytes;
    const uint32_t ly = la + lb;

    for (uint32_t i = first; i < first + count; ++i) {
        const uint32_t e = i / (lyt * dt);
        const uint32_t rem = i - e * lyt * dt;
        const uint32_t t = rem / dt;
        const uint32_t c = rem - t * dt;
        const uint32_t r0 = 32 * t;
        // the source tiles this output tile needs
        const bool need_a = r0 < la;
        uint32_t tb0 = 0;
        bool need_b0 = false, need_b1 = false;
        if (r0 + 32 > la && r0 < ly) {
            const uint32_t first_b = r0 > la ? r0 - la : 0;                 // b's first row here
            const uint32_t last_b = (r0 + 32 < ly ? r0 + 32 : ly) - la - 1;  // b's last row here
            tb0 = first_b / 32;
            need_b0 = true;
            need_b1 = last_b / 32 != tb0;
        }
        if (need_a) {
            noc_async_read(s_a.get_noc_addr((e * lat + t) * dt + c), l1_a, bytes);
        }
        if (need_b0) {
            noc_async_read(s_b.get_noc_addr((e * lbt + tb0) * dt + c), l1_b0, bytes);
        }
        if (need_b1) {
            noc_async_read(s_b.get_noc_addr((e * lbt + tb0 + 1) * dt + c), l1_b1, bytes);
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < 32; ++k) {
            const uint32_t r = r0 + k;
            if (r < la) {
                copy_row(l1_y, k, l1_a, k);
            } else if (r < ly) {
                const uint32_t rb = r - la;
                copy_row(l1_y, k, (rb / 32 == tb0) ? l1_b0 : l1_b1, rb % 32);
            } else {
                zero_row(l1_y, k);
            }
        }
        noc_async_write(l1_y, s_y.get_noc_addr(i), bytes);
        noc_async_write_barrier();
    }
}
