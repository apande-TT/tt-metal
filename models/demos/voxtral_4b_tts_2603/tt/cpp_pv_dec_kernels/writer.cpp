// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The output writer of the C++ decode attention P@V (see tt/cpp_pv_dec.py): each unit's DT context
// tiles, in order -- or, with REP > 0, at their place in the head-merged [B * S, NKV * REP * D] output.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t u0 = get_arg_val<uint32_t>(1);
    const uint32_t nu = get_arg_val<uint32_t>(2);

    constexpr uint32_t DT = get_compile_time_arg_val(0);
    constexpr uint32_t MT = get_compile_time_arg_val(1);   // query tile rows a (user, kv head)
    constexpr uint32_t SH = get_compile_time_arg_val(2);   // of which a query head's (REP > 0)
    constexpr uint32_t REP = get_compile_time_arg_val(3);  // query heads a kv head; 0: unit order
    constexpr uint32_t NKV = get_compile_time_arg_val(4);
    constexpr auto ay = TensorAccessorArgs<5>();
    const auto sy = TensorAccessor(ay, y_addr);

    constexpr uint32_t cb_y = 16;
    const uint32_t y_bytes = get_tile_size(cb_y);
    for (uint32_t u = u0; u < u0 + nu; ++u) {
        uint32_t t0 = u * DT;
        if constexpr (REP > 0) {
            // unit u = ((b * NKV + j) * REP + rep) * SH + s: query head j * REP + rep, row tile s of user b.
            const uint32_t bj = u / MT;
            const uint32_t r = u % MT;
            const uint32_t head = (bj % NKV) * REP + r / SH;
            t0 = ((bj / NKV) * SH + r % SH) * (NKV * REP * DT) + head * DT;
        }
        cb_wait_front(cb_y, DT);
        uint32_t l1 = get_read_ptr(cb_y);
        for (uint32_t d = 0; d < DT; ++d) {
            noc_async_write_page(t0 + d, sy, l1);
            l1 += y_bytes;
        }
        noc_async_write_barrier();
        cb_pop_front(cb_y, DT);
    }
}
