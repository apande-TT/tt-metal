// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The input stream of the C++ decode attention P@V (see tt/cpp_pv_dec.py). For each of this core's
// units -- a (user, kv head)'s query tile row -- it reads, per span tile j, the exp-weight tile e[j] and
// the values' tile row v[j] (DT tiles of head_dim).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

// 16 independent loads before their stores, at immediate offsets: the RISC keeps them in flight together.
inline __attribute__((always_inline)) void scatter16(
    volatile tt_l1_ptr uint32_t* src, volatile tt_l1_ptr uint32_t* dst, uint32_t stride) {
    uint32_t v[16];
#pragma GCC unroll 16
    for (uint32_t k = 0; k < 16; ++k) {
        v[k] = src[k];
    }
#pragma GCC unroll 16
    for (uint32_t k = 0; k < 16; ++k) {
        dst[k * stride] = v[k];
    }
}

void kernel_main() {
    const uint32_t e_addr = get_arg_val<uint32_t>(0);
    const uint32_t v_addr = get_arg_val<uint32_t>(1);
    const uint32_t u0 = get_arg_val<uint32_t>(2);
    const uint32_t nu = get_arg_val<uint32_t>(3);
    const uint32_t p_addr = get_arg_val<uint32_t>(4);  // the shared prefix's values (PT > 0)

    constexpr uint32_t DT = get_compile_time_arg_val(0);
    constexpr uint32_t ST = get_compile_time_arg_val(1);
    constexpr uint32_t SS = get_compile_time_arg_val(2);  // the unit's cache tile rows (read in place)
    constexpr uint32_t RB = get_compile_time_arg_val(3);  // span tiles a read barrier (padded to RB)
    constexpr uint32_t MT = get_compile_time_arg_val(4);  // query tile rows a (user, kv head): MT units share its V
    // PACKED: e is the packed [B, 1, 32, span] (kv head h's G rows at rows h * G ..): unit (b, h) gathers its G
    // rows into rows 0..G-1 of a zeroed tile -- the grouped tile it had before, its pad rows zero.
    constexpr uint32_t PACKED = get_compile_time_arg_val(5);
    constexpr uint32_t G = get_compile_time_arg_val(6);
    constexpr uint32_t NKV = get_compile_time_arg_val(7);
    // PT > 0: the first PT value tile rows (the prompt prefix every user shares) come from ONE shared copy
    // `[1, NKV, PT * 32, head_dim]` -- the bytes each user's cache would hold there.
    constexpr uint32_t PT = get_compile_time_arg_val(8);
    // DIAG > 0: e is cpp_softmax_diag's packed weights (words c * 32 .. c * 32 + 31 of tile (p, j): the diagonal of
    // unit p * DIAG + c's weight tile j); each unit's weight tiles are rebuilt on zeroed slots, and V -- read in place
    // from the fused QKV projection, WT tiles a row, V at tile column VOFF -- is pushed once per (group, kv head)
    // for the compute to keep (VKEEP).
    constexpr uint32_t DIAG = get_compile_time_arg_val(9);
    constexpr uint32_t WT = get_compile_time_arg_val(10);
    constexpr uint32_t VOFF = get_compile_time_arg_val(11);
    constexpr auto ae = TensorAccessorArgs<12>();
    constexpr auto av = TensorAccessorArgs<ae.next_compile_time_args_offset()>();
    constexpr auto ap = TensorAccessorArgs<av.next_compile_time_args_offset()>();
    const auto se = TensorAccessor(ae, e_addr);
    const auto sv = TensorAccessor(av, v_addr);
    const auto sp = TensorAccessor(ap, p_addr);

    constexpr uint32_t cb_e = 0;
    constexpr uint32_t cb_v = 1;
    const uint32_t e_bytes = get_tile_size(cb_e);
    const uint32_t v_bytes = get_tile_size(cb_v);

    constexpr uint32_t face = 1024;
    constexpr uint32_t seg = 64;
    if constexpr (DIAG > 0) {
        // Every e slot starts zeroed; only the diagonals are ever written, so the rest stays zero.
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        const uint32_t base = get_write_ptr(cb_e);
        for (uint32_t off = 0; off < 2 * RB * e_bytes; off += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, base + off, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        constexpr uint32_t cb_pk = 2;  // the packed tiles of the current pack, never pushed
        const uint32_t pk = get_write_ptr(cb_pk);
        auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pk);
        const uint32_t words = e_bytes / 4;
        uint32_t cur = 0xFFFFFFFF;
        for (uint32_t u = u0; u < u0 + nu; ++u) {
            const uint32_t p = u / DIAG;
            const uint32_t c = u % DIAG;
            if (p != cur) {
                for (uint32_t j = 0; j < ST; ++j) {
                    noc_async_read_page(p * ST + j, se, pk + j * e_bytes);
                }
                cur = p;
            }
            if (u == u0 || u % MT == 0) {
                const uint32_t g = (u / MT) / NKV;
                const uint32_t kv = (u / MT) % NKV;
                cb_reserve_back(cb_v, ST * DT);
                uint32_t l1 = get_write_ptr(cb_v);
                for (uint32_t t = 0; t < ST; ++t) {
                    for (uint32_t d = 0; d < DT; ++d) {
                        noc_async_read_page((g * ST + t) * WT + VOFF + kv * DT + d, sv, l1);
                        l1 += v_bytes;
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_v, ST * DT);
            }
            noc_async_read_barrier();
            for (uint32_t j0 = 0; j0 < ST; j0 += RB) {
                cb_reserve_back(cb_e, RB);
                auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_e));
                for (uint32_t j = j0; j < j0 + RB && j < ST; ++j) {
                    // The diagonal: words k * 17 of face 0 (rows 0-15), then of face 3 (768 words on).
                    auto* d = dst + (j - j0) * words;
                    auto* s = src + j * words + c * 32;
                    scatter16(s, d, 17);
                    scatter16(s + 16, d + 768, 17);
                }
                cb_push_back(cb_e, RB);
            }
        }
        return;
    }
    if constexpr (PACKED) {
        // Every e slot starts zeroed; only rows 0..G-1 are ever written, so the pad rows stay zero.
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        const uint32_t base = get_write_ptr(cb_e);
        for (uint32_t off = 0; off < 2 * RB * e_bytes; off += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, base + off, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
    }
    for (uint32_t u = u0; u < u0 + nu; ++u) {
        const uint32_t pb = u / NKV;
        const uint32_t r0 = (u % NKV) * G;
        const uint32_t sof = ((r0 >> 4) * 2) * face + (r0 & 15) * seg;
        for (uint32_t j0 = 0; j0 < ST; j0 += RB) {
            cb_reserve_back(cb_e, RB);
            cb_reserve_back(cb_v, RB * DT);
            uint32_t le = get_write_ptr(cb_e);
            uint32_t l1 = get_write_ptr(cb_v);
            for (uint32_t j = j0; j < j0 + RB && j < ST; ++j) {
                if constexpr (PACKED) {
                    for (uint32_t f = 0; f < 2; ++f) {
                        noc_async_read(se.get_noc_addr(pb * ST + j, sof + f * face), le + f * face, G * seg);
                    }
                } else {
                    noc_async_read_page(u * ST + j, se, le);
                }
                le += e_bytes;
                if (j < PT) {
                    const uint32_t t = (((u / MT) % NKV) * PT + j) * DT;
                    for (uint32_t d = 0; d < DT; ++d) {
                        noc_async_read_page(t + d, sp, l1);
                        l1 += v_bytes;
                    }
                } else {
                    const uint32_t t = ((u / MT) * SS + j) * DT;
                    for (uint32_t d = 0; d < DT; ++d) {
                        noc_async_read_page(t + d, sv, l1);
                        l1 += v_bytes;
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_e, RB);
            cb_push_back(cb_v, RB * DT);
        }
    }
}
