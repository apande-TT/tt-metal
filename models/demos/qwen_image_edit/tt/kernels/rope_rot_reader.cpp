// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The text encoder's rotate_half rotary embedding, reader side. Per tile row g of x ([B, H, S, D] float32 tiles,
// Dt = D / 32 per row): x's Dt tiles into c_0, and the cos / sin tables' ([1, 1, S, D]) row s = g % St into c_1 / c_2.
// Compile-time: x, cos, sin accessor args. Runtime: addr x, cos, sin, first row, row count, St, Dt.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t addr_x = get_arg_val<uint32_t>(0);
    const uint32_t addr_c = get_arg_val<uint32_t>(1);
    const uint32_t addr_s = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t rows = get_arg_val<uint32_t>(4);
    const uint32_t st = get_arg_val<uint32_t>(5);
    const uint32_t dt = get_arg_val<uint32_t>(6);

    constexpr auto args_x = TensorAccessorArgs<0>();
    constexpr auto args_c = TensorAccessorArgs<args_x.next_compile_time_args_offset()>();
    constexpr auto args_s = TensorAccessorArgs<args_c.next_compile_time_args_offset()>();
    const auto s_x = TensorAccessor(args_x, addr_x);
    const auto s_c = TensorAccessor(args_c, addr_c);
    const auto s_s = TensorAccessor(args_s, addr_s);
    constexpr uint32_t cb_x = 0, cb_c = 1, cb_s = 2;
    constexpr uint32_t bytes = 4096;

    for (uint32_t g = first; g < first + rows; ++g) {
        const uint32_t s = g % st;
        cb_reserve_back(cb_x, dt);
        cb_reserve_back(cb_c, dt);
        cb_reserve_back(cb_s, dt);
        const uint32_t l1_x = get_write_ptr(cb_x), l1_c = get_write_ptr(cb_c), l1_s = get_write_ptr(cb_s);
        for (uint32_t k = 0; k < dt; ++k) {
            noc_async_read(s_x.get_noc_addr(g * dt + k), l1_x + k * bytes, bytes);
            noc_async_read(s_c.get_noc_addr(s * dt + k), l1_c + k * bytes, bytes);
            noc_async_read(s_s.get_noc_addr(s * dt + k), l1_s + k * bytes, bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, dt);
        cb_push_back(cb_c, dt);
        cb_push_back(cb_s, dt);
    }
}
