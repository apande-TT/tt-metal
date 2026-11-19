// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The vision attention's padded rotary embedding, reader side: rotate_half_padded(x, d) = cat(-x[:, h:d], x[:, :h],
// x[:, d:]) (h = d / 2, the head's d columns zero-padded to Dp) built in L1 from x's row tiles. Per tile row g of x
// ([E, S, Dp] float32 tiles, Dt = Dp / 32): x's Dt tiles into c_0, their rotation into c_3 (column j of the rotation:
// -x[j + h] for j < h, x[j - h] for h <= j < d, x[j] for j >= d; the negation a sign flip, as the SFPU negate),
// and the cos / sin tables' row s = g % St into c_1 / c_2. h must be a multiple of 8 (the copies move 8-column runs,
// which never cross a 16-column face row).
// Compile-time: x, cos, sin accessor args. Runtime: addr x, cos, sin, first row, row count, St, Dt, d.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {

// word offset of (row r, column j) in a float32 tile's faces
FORCE_INLINE uint32_t at(uint32_t r, uint32_t j) { return ((r / 16) * 2 + (j / 16)) * 256 + (r % 16) * 16 + (j % 16); }

}  // namespace

void kernel_main() {
    const uint32_t addr_x = get_arg_val<uint32_t>(0);
    const uint32_t addr_c = get_arg_val<uint32_t>(1);
    const uint32_t addr_s = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t rows = get_arg_val<uint32_t>(4);
    const uint32_t st = get_arg_val<uint32_t>(5);
    const uint32_t dt = get_arg_val<uint32_t>(6);
    const uint32_t d = get_arg_val<uint32_t>(7);
    const uint32_t h = d / 2;
    const uint32_t dp = dt * 32;

    constexpr auto args_x = TensorAccessorArgs<0>();
    constexpr auto args_c = TensorAccessorArgs<args_x.next_compile_time_args_offset()>();
    constexpr auto args_s = TensorAccessorArgs<args_c.next_compile_time_args_offset()>();
    const auto s_x = TensorAccessor(args_x, addr_x);
    const auto s_c = TensorAccessor(args_c, addr_c);
    const auto s_s = TensorAccessor(args_s, addr_s);
    constexpr uint32_t cb_x = 0, cb_c = 1, cb_s = 2, cb_r = 3;
    constexpr uint32_t bytes = 4096, words = 1024;

    for (uint32_t g = first; g < first + rows; ++g) {
        const uint32_t s = g % st;
        cb_reserve_back(cb_x, dt);
        cb_reserve_back(cb_c, dt);
        cb_reserve_back(cb_s, dt);
        cb_reserve_back(cb_r, dt);
        const uint32_t l1_x = get_write_ptr(cb_x), l1_c = get_write_ptr(cb_c), l1_s = get_write_ptr(cb_s);
        for (uint32_t k = 0; k < dt; ++k) {
            noc_async_read(s_x.get_noc_addr(g * dt + k), l1_x + k * bytes, bytes);
            noc_async_read(s_c.get_noc_addr(s * dt + k), l1_c + k * bytes, bytes);
            noc_async_read(s_s.get_noc_addr(s * dt + k), l1_s + k * bytes, bytes);
        }
        noc_async_read_barrier();
        auto* x = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_x);
        auto* rt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_r));
        for (uint32_t j0 = 0; j0 < dp; j0 += 8) {  // 8-column runs of the rotation
            const uint32_t src = j0 < h ? j0 + h : (j0 < d ? j0 - h : j0);
            const uint32_t flip = j0 < h ? 0x80000000u : 0u;
            const uint32_t dtile = (j0 / 32) * words, stile = (src / 32) * words;
            const uint32_t dj = j0 % 32, sj = src % 32;
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t o = dtile + at(r, dj), i = stile + at(r, sj);
                for (uint32_t k = 0; k < 8; ++k) {
                    rt[o + k] = x[i + k] ^ flip;
                }
            }
        }
        cb_push_back(cb_x, dt);
        cb_push_back(cb_c, dt);
        cb_push_back(cb_s, dt);
        cb_push_back(cb_r, dt);
    }
}
