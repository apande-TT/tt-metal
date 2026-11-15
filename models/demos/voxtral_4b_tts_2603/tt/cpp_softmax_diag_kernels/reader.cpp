// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The input stream of the diagonal compact softmax (see tt/cpp_softmax_diag.py): this core's pack of ST packed
// raw score tiles, and the zero tile the mask add takes.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t raw_addr = get_arg_val<uint32_t>(0);
    const uint32_t pack = get_arg_val<uint32_t>(1);

    constexpr uint32_t ST = get_compile_time_arg_val(0);
    constexpr auto ar = TensorAccessorArgs<1>();
    const auto sr = TensorAccessor(ar, raw_addr);

    constexpr uint32_t cb_raw = 0;
    constexpr uint32_t cb_zero = 1;
    const uint32_t tile = get_tile_size(cb_raw);

    cb_reserve_back(cb_raw, ST);
    cb_reserve_back(cb_zero, 1);
    const uint32_t zt = get_write_ptr(cb_zero);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < tile; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, zt + off, MEM_ZEROS_SIZE);
    }
    uint32_t l1 = get_write_ptr(cb_raw);
    for (uint32_t j = 0; j < ST; ++j) {
        noc_async_read_page(pack * ST + j, sr, l1);
        l1 += tile;
    }
    noc_async_read_barrier();
    cb_push_back(cb_raw, ST);
    cb_push_back(cb_zero, 1);
}
