// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The writer of the compact attention scores (see tt/cpp_scores_diag.py): the diagonal of unit u's score tile t
// goes to words c * 32 .. c * 32 + 31 (face 0, c = u % PACK) of packed tile t of tile row u / PACK -- one
// 128-byte write a (unit, tile), so the cores' units need not line up with the packs.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

// 16 independent loads before their stores, at immediate offsets: the RISC keeps them in flight together.
inline __attribute__((always_inline)) void copy16(
    volatile tt_l1_ptr uint32_t* src, uint32_t stride, volatile tt_l1_ptr uint32_t* dst) {
    uint32_t v[16];
#pragma GCC unroll 16
    for (uint32_t k = 0; k < 16; ++k) {
        v[k] = src[k * stride];
    }
#pragma GCC unroll 16
    for (uint32_t k = 0; k < 16; ++k) {
        dst[k] = v[k];
    }
}

inline __attribute__((always_inline)) void gather_diag(
    volatile tt_l1_ptr uint32_t* tile, volatile tt_l1_ptr uint32_t* out) {
    copy16(tile, 17, out);
    copy16(tile + 768, 17, out + 16);
}

void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t u0 = get_arg_val<uint32_t>(1);
    const uint32_t nu = get_arg_val<uint32_t>(2);

    constexpr uint32_t TT = get_compile_time_arg_val(0);
    constexpr uint32_t PACK = get_compile_time_arg_val(1);
    constexpr auto ay = TensorAccessorArgs<2>();
    const auto sy = TensorAccessor(ay, y_addr);

    constexpr uint32_t cb_pk = 2;  // a unit's TT diagonals, 32 words each
    constexpr uint32_t cb_s = 16;
    constexpr uint32_t seg = 32 * 4;
    const uint32_t words = get_tile_size(cb_s) / 4;

    const uint32_t pk = get_write_ptr(cb_pk);
    for (uint32_t u = u0; u < u0 + nu; ++u) {
        cb_wait_front(cb_s, TT);
        const uint32_t s = get_read_ptr(cb_s);
        noc_async_write_barrier();
        for (uint32_t t = 0; t < TT; ++t) {
            // The diagonal: words k * 17 of face 0 (rows 0-15), then of face 3 (768 words on).
            gather_diag(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s + t * words * 4),
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pk + t * seg));
        }
        cb_pop_front(cb_s, TT);
        for (uint32_t t = 0; t < TT; ++t) {
            noc_async_write(pk + t * seg, sy.get_noc_addr((u / PACK) * TT + t, (u % PACK) * seg), seg);
        }
    }
    noc_async_write_barrier();
}
