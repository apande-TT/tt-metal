// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The denoiser's P @ V tail ((hl[.., :D] + hl[.., D:]) + lo) / sm with hl's halves read IN PLACE (no slices): for
// output tile i of a [.., M, D] float32 tensor (Ct = D / 32 tiles per tile row):
//   c_0  hl's page (i / Ct) * 2Ct + i % Ct        (the hi product's columns)
//   c_1  hl's page (i / Ct) * 2Ct + Ct + i % Ct   (the lo-of-v product's columns)
//   c_2  lo's page i                              (the lo-of-p product)
//   c_3  sm's page i / Ct (the row sums [.., M, 1]) as a column-broadcast tile (binary_ng's fill)
// Compile-time: the four accessor args, then Ct. Runtime: the four addresses, num_tiles, start_id.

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

}  // namespace

void kernel_main() {
    const uint32_t addr_hl = get_arg_val<uint32_t>(0);
    const uint32_t addr_lo = get_arg_val<uint32_t>(1);
    const uint32_t addr_sm = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles = get_arg_val<uint32_t>(3);
    const uint32_t start_id = get_arg_val<uint32_t>(4);

    constexpr auto args_hl = TensorAccessorArgs<0>();
    constexpr auto args_lo = TensorAccessorArgs<args_hl.next_compile_time_args_offset()>();
    constexpr auto args_sm = TensorAccessorArgs<args_lo.next_compile_time_args_offset()>();
    constexpr uint32_t ct = get_compile_time_arg_val(args_sm.next_compile_time_args_offset());
    const auto src_hl = TensorAccessor(args_hl, addr_hl);
    const auto src_lo = TensorAccessor(args_lo, addr_lo);
    const auto src_sm = TensorAccessor(args_sm, addr_sm);
    constexpr uint32_t cb_h = 0, cb_l = 1, cb_lo = 2, cb_sm = 3;
    constexpr uint32_t bytes = 4096;

    for (uint32_t i = start_id; i < start_id + num_tiles; ++i) {
        const uint32_t row = i / ct;
        const uint32_t c = i - row * ct;
        cb_reserve_back(cb_h, 1);
        noc_async_read(src_hl.get_noc_addr(row * 2 * ct + c), get_write_ptr(cb_h), bytes);
        cb_reserve_back(cb_l, 1);
        noc_async_read(src_hl.get_noc_addr(row * 2 * ct + ct + c), get_write_ptr(cb_l), bytes);
        cb_reserve_back(cb_lo, 1);
        noc_async_read(src_lo.get_noc_addr(i), get_write_ptr(cb_lo), bytes);
        cb_reserve_back(cb_sm, 1);
        const uint32_t l1_sm = get_write_ptr(cb_sm);
        noc_async_read(src_sm.get_noc_addr(row), l1_sm, bytes);
        noc_async_read_barrier();
        fill_first_column(l1_sm);
        cb_push_back(cb_h, 1);
        cb_push_back(cb_l, 1);
        cb_push_back(cb_lo, 1);
        cb_push_back(cb_sm, 1);
    }
}
