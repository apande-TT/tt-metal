// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// (norm_ms: as norm_tail_reader.cpp, plus a constant tile of eps (float32 bits, runtime arg 7) into c_3, once, and the
// row factor slot carrying the row's mean square instead of its 1/rms.)
// The precise RMS norm's tail, reader side: x (float32 tiles [lead, Mt, Ct]) into c_0 tile by tile; its row factor
// r [lead, M, 1] into c_1 as a column-broadcast tile, one per tile row (pushed when the output's tile row starts);
// the channel scale s [1, C] into c_2 as a row-broadcast tile, one per output tile, only its first row read from
// DRAM (two 64 B face rows). The broadcasts are binary_ng's reader fills, so the products are its products.
// Output tile i = (b, r, c) with i = b * Mt * Ct + r * Ct + c; r's page b * Mt + r, s's page c.
// Compile-time: x, r, s accessor args. Runtime: addr x, r, s, count, start, Mt, Ct.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {

// The first column of a float32 tile (faces 0 and 2) across every column of its row (as binary_ng's reader).
FORCE_INLINE void fill_first_column(uint32_t l1) {
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    for (uint32_t k = 0, fo = 0; k < 2; ++k, fo += 512) {
        for (uint32_t row = 0, ro = 0; row < 16; ++row, ro += 16) {
            const uint32_t l = fo + ro, r = l + 256;
            const uint32_t v = p[l];
            for (uint32_t col = 0; col < 16; ++col) {
                p[l + col] = v;
                p[r + col] = v;
            }
        }
    }
}

// The first row of a float32 tile (row 0 of faces 0 and 1) down every row (as binary_ng's reader).
FORCE_INLINE void fill_first_row(uint32_t l1) {
    constexpr uint32_t kFace = 1024, kRow = 64;
    const uint32_t f0 = l1, f1 = l1 + kFace;
    for (uint32_t n = kRow; n < kFace; n <<= 1) {
        noc_async_read(get_noc_addr(f0), f0 + n, n);
        noc_async_read(get_noc_addr(f1), f1 + n, n);
        noc_async_read_barrier();
    }
    noc_async_read(get_noc_addr(f0), f0 + 2 * kFace, 2 * kFace);
    noc_async_read_barrier();
}

}  // namespace

void kernel_main() {
    const uint32_t addr_x = get_arg_val<uint32_t>(0);
    const uint32_t addr_r = get_arg_val<uint32_t>(1);
    const uint32_t addr_s = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    const uint32_t start = get_arg_val<uint32_t>(4);
    const uint32_t mt = get_arg_val<uint32_t>(5);
    const uint32_t ct = get_arg_val<uint32_t>(6);
    const uint32_t eps_bits = get_arg_val<uint32_t>(7);

    constexpr auto args_x = TensorAccessorArgs<0>();
    constexpr auto args_r = TensorAccessorArgs<args_x.next_compile_time_args_offset()>();
    constexpr auto args_s = TensorAccessorArgs<args_r.next_compile_time_args_offset()>();
    const auto s_x = TensorAccessor(args_x, addr_x);
    const auto s_r = TensorAccessor(args_r, addr_r);
    const auto s_s = TensorAccessor(args_s, addr_s);

    constexpr uint32_t cb_x = 0, cb_r = 1, cb_s = 2, cb_eps = 3;
    constexpr uint32_t bytes = 4096;

    cb_reserve_back(cb_eps, 1);
    {
        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t k = 0; k < 1024; ++k) {
            p[k] = eps_bits;
        }
    }
    cb_push_back(cb_eps, 1);

    for (uint32_t i = start; i < start + count; ++i) {
        const uint32_t row = i / ct;  // the global tile row: b * Mt + r
        const uint32_t c = i - row * ct;
        const bool new_row = (i == start) || (c == 0);

        uint32_t l1_r = 0;
        if (new_row) {
            cb_reserve_back(cb_r, 1);
            l1_r = get_write_ptr(cb_r);
            noc_async_read(s_r.get_noc_addr(row), l1_r, bytes);
        }
        cb_reserve_back(cb_x, 1);
        noc_async_read(s_x.get_noc_addr(i), get_write_ptr(cb_x), bytes);
        cb_reserve_back(cb_s, 1);
        const uint32_t l1_s = get_write_ptr(cb_s);
        noc_async_read(s_s.get_noc_addr(c, 0), l1_s, 64);            // row 0 of face 0
        noc_async_read(s_s.get_noc_addr(c, 1024), l1_s + 1024, 64);  // row 0 of face 1
        noc_async_read_barrier();

        if (new_row) {
            fill_first_column(l1_r);
            cb_push_back(cb_r, 1);
        }
        fill_first_row(l1_s);
        cb_push_back(cb_x, 1);
        cb_push_back(cb_s, 1);
    }
}
