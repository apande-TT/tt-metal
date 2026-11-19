// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The denoiser attention's q / k RMS-norm tail + rotary embedding, reader side. Per tile row g of x
// ([B, H, S, D] float32 tiles, Dt = D / 32 tiles per row): x's Dt tiles into c_0; the row factor r [B, H, S, 1]
// (page g) into c_1 as a column-broadcast tile; the [cos | sin] table f [S, D] row (S tile s = g % St, pages
// s * Dt .. s * Dt + Dt - 1) into c_3. Once, up front: the norm weight w [1, D]'s Dt tiles as row-broadcast tiles
// into c_2 (held by the compute for the whole run). The broadcasts are binary_ng's reader fills.
// Compile-time: x, r, w, f accessor args. Runtime: addr x, r, w, f, first row, row count, St, Dt.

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
    const uint32_t addr_w = get_arg_val<uint32_t>(2);
    const uint32_t addr_f = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4);
    const uint32_t rows = get_arg_val<uint32_t>(5);
    const uint32_t st = get_arg_val<uint32_t>(6);
    const uint32_t dt = get_arg_val<uint32_t>(7);
    // from_ms (runtime arg 8): r's slot carries the row's mean square; a tile of eps (bits, arg 9) goes into c_5 once
    const uint32_t from_ms = get_arg_val<uint32_t>(8);
    const uint32_t eps_bits = get_arg_val<uint32_t>(9);

    constexpr auto args_x = TensorAccessorArgs<0>();
    constexpr auto args_r = TensorAccessorArgs<args_x.next_compile_time_args_offset()>();
    constexpr auto args_w = TensorAccessorArgs<args_r.next_compile_time_args_offset()>();
    constexpr auto args_f = TensorAccessorArgs<args_w.next_compile_time_args_offset()>();
    const auto s_x = TensorAccessor(args_x, addr_x);
    const auto s_r = TensorAccessor(args_r, addr_r);
    const auto s_w = TensorAccessor(args_w, addr_w);
    const auto s_f = TensorAccessor(args_f, addr_f);

    constexpr uint32_t cb_x = 0, cb_r = 1, cb_w = 2, cb_f = 3;
    constexpr uint32_t bytes = 4096;

    if (from_ms) {
        cb_reserve_back(5, 1);
        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(5));
        for (uint32_t k = 0; k < 1024; ++k) {
            p[k] = eps_bits;
        }
        cb_push_back(5, 1);
    }

    // the weight's row-broadcast tiles, once
    cb_reserve_back(cb_w, dt);
    const uint32_t l1_w = get_write_ptr(cb_w);
    for (uint32_t k = 0; k < dt; ++k) {
        noc_async_read(s_w.get_noc_addr(k, 0), l1_w + k * bytes, 64);            // row 0 of face 0
        noc_async_read(s_w.get_noc_addr(k, 1024), l1_w + k * bytes + 1024, 64);  // row 0 of face 1
    }
    noc_async_read_barrier();
    for (uint32_t k = 0; k < dt; ++k) {
        fill_first_row(l1_w + k * bytes);
    }
    cb_push_back(cb_w, dt);

    for (uint32_t g = first; g < first + rows; ++g) {
        const uint32_t s = g % st;
        cb_reserve_back(cb_r, 1);
        const uint32_t l1_r = get_write_ptr(cb_r);
        noc_async_read(s_r.get_noc_addr(g), l1_r, bytes);
        cb_reserve_back(cb_x, dt);
        const uint32_t l1_x = get_write_ptr(cb_x);
        for (uint32_t k = 0; k < dt; ++k) {
            noc_async_read(s_x.get_noc_addr(g * dt + k), l1_x + k * bytes, bytes);
        }
        cb_reserve_back(cb_f, dt);
        const uint32_t l1_f = get_write_ptr(cb_f);
        for (uint32_t k = 0; k < dt; ++k) {
            noc_async_read(s_f.get_noc_addr(s * dt + k), l1_f + k * bytes, bytes);
        }
        noc_async_read_barrier();
        fill_first_column(l1_r);
        cb_push_back(cb_r, 1);
        cb_push_back(cb_x, dt);
        cb_push_back(cb_f, dt);
    }
}
