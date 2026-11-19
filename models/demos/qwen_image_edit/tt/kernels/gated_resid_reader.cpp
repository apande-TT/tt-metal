// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The denoiser's scattered gated residual update r_s + g_s * (y + b_s) with its operands read IN PLACE: for output
// tile i of this chip's [B, S, C] column slice (Ct = C / 32 tiles per tile row, St tile rows per sample):
//   c_0  y's page i (the reduced output's slice);
//   c_1  the bias slice b_s [1, C] as Ct row-broadcast tiles, pushed once (the compute reads page i % Ct);
//   c_2  the sample's gate from the 2-D modulation vector [B, W] (row b % 32 of tile row b / 32, column tiles
//        g_off ..) as Ct row-broadcast tiles, pushed once per sample -- no slice, no mesh_partition;
//   c_3  the full residual [B, S, D]'s page (i / Ct) * r_ct + r_off + i % Ct -- this chip's columns, no mesh_partition.
// The broadcast fills are binary_ng's / the ternary row-broadcast reader's, so the values are theirs.
// The chip's column slice index k (the mesh_partition chain's) is element 0 (a small float) of a per-chip [1, 32] float32
// tile tensor, read once: the same program runs on every chip (SPMD), so the mesh dispatch stays a broadcast. Offsets: r_off = k * Ct,
// g_off = g_col_tiles + k * Ct.
// Compile-time: the five accessor args (y, b, g, r, index), then Ct. Runtime: the five addresses, num_tiles,
// start_id, g_col_tiles, g_bstride, r_ct, St.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {

// Row 0 of each of n float32 tiles at l1, l1 + 4096, ... (row 0 of faces 0 and 1) down every row, as binary_ng's
// reader fills a row-broadcast tile: the doubling copies of all n tiles issued per step, one barrier per step.
FORCE_INLINE void fill_first_rows(uint32_t l1, uint32_t n) {
    constexpr uint32_t kFace = 1024, kRow = 64, kTile = 4096;
    for (uint32_t m = kRow; m < kFace; m <<= 1) {
        for (uint32_t t = 0; t < n; ++t) {
            const uint32_t f0 = l1 + t * kTile, f1 = f0 + kFace;
            noc_async_read(get_noc_addr(f0), f0 + m, m);
            noc_async_read(get_noc_addr(f1), f1 + m, m);
        }
        noc_async_read_barrier();
    }
    for (uint32_t t = 0; t < n; ++t) {
        const uint32_t f0 = l1 + t * kTile;
        noc_async_read(get_noc_addr(f0), f0 + 2 * kFace, 2 * kFace);
    }
    noc_async_read_barrier();
}

}  // namespace

void kernel_main() {
    const uint32_t addr_y = get_arg_val<uint32_t>(0);
    const uint32_t addr_b = get_arg_val<uint32_t>(1);
    const uint32_t addr_g = get_arg_val<uint32_t>(2);
    const uint32_t addr_r = get_arg_val<uint32_t>(3);
    const uint32_t addr_k = get_arg_val<uint32_t>(4);
    const uint32_t num_tiles = get_arg_val<uint32_t>(5);
    const uint32_t start_id = get_arg_val<uint32_t>(6);
    const uint32_t g_col_tiles = get_arg_val<uint32_t>(7);
    const uint32_t g_bstride = get_arg_val<uint32_t>(8);
    const uint32_t r_ct = get_arg_val<uint32_t>(9);
    const uint32_t st = get_arg_val<uint32_t>(10);

    constexpr auto args_y = TensorAccessorArgs<0>();
    constexpr auto args_b = TensorAccessorArgs<args_y.next_compile_time_args_offset()>();
    constexpr auto args_g = TensorAccessorArgs<args_b.next_compile_time_args_offset()>();
    constexpr auto args_r = TensorAccessorArgs<args_g.next_compile_time_args_offset()>();
    constexpr auto args_k = TensorAccessorArgs<args_r.next_compile_time_args_offset()>();
    constexpr uint32_t ct = get_compile_time_arg_val(args_k.next_compile_time_args_offset());
    const auto src_k = TensorAccessor(args_k, addr_k);
    const auto src_y = TensorAccessor(args_y, addr_y);
    const auto src_b = TensorAccessor(args_b, addr_b);
    const auto src_g = TensorAccessor(args_g, addr_g);
    const auto src_r = TensorAccessor(args_r, addr_r);
    constexpr uint32_t cb_y = 0, cb_b = 1, cb_g = 2, cb_r = 3;
    constexpr uint32_t bytes = 4096;

    // this chip's slice index, through c_0's first page (not pushed: the loop below reserves it again)
    cb_reserve_back(cb_y, 1);
    const uint32_t l1_k = get_write_ptr(cb_y);
    noc_async_read(src_k.get_noc_addr(0), l1_k, 64);
    noc_async_read_barrier();
    const uint32_t k = static_cast<uint32_t>(reinterpret_cast<volatile tt_l1_ptr float*>(l1_k)[0]);
    const uint32_t r_off = k * ct;
    const uint32_t g_off = g_col_tiles + k * ct;

    // the bias slice's Ct row-broadcast tiles, once (the compute reads page i % Ct)
    cb_reserve_back(cb_b, ct);
    const uint32_t l1_b = get_write_ptr(cb_b);
    for (uint32_t c = 0; c < ct; ++c) {
        noc_async_read(src_b.get_noc_addr(c, 0), l1_b + c * bytes, 64);
        noc_async_read(src_b.get_noc_addr(c, 1024), l1_b + c * bytes + 1024, 64);
    }
    noc_async_read_barrier();
    fill_first_rows(l1_b, ct);
    cb_push_back(cb_b, ct);

    uint32_t cur = 0xffffffffu;
    for (uint32_t i = start_id; i < start_id + num_tiles; ++i) {
        const uint32_t row = i / ct;
        const uint32_t c = i - row * ct;
        const uint32_t b = row / st;
        if (b != cur) {  // the sample's Ct gate tiles (row-broadcast), once per sample this core touches
            cur = b;
            const uint32_t brow = b % 32;
            const uint32_t fo = (brow < 16 ? 0 : 2048) + (brow % 16) * 64;  // the sample's row in faces 0/1 (2/3)
            cb_reserve_back(cb_g, ct);
            const uint32_t l1_g = get_write_ptr(cb_g);
            for (uint32_t cc = 0; cc < ct; ++cc) {
                const uint32_t vg = (b / 32) * g_bstride + g_off + cc;
                noc_async_read(src_g.get_noc_addr(vg, fo), l1_g + cc * bytes, 64);
                noc_async_read(src_g.get_noc_addr(vg, fo + 1024), l1_g + cc * bytes + 1024, 64);
            }
            noc_async_read_barrier();
            fill_first_rows(l1_g, ct);
            cb_push_back(cb_g, ct);
        }
        cb_reserve_back(cb_y, 1);
        noc_async_read(src_y.get_noc_addr(i), get_write_ptr(cb_y), bytes);
        cb_reserve_back(cb_r, 1);
        noc_async_read(src_r.get_noc_addr(row * r_ct + r_off + c), get_write_ptr(cb_r), bytes);
        noc_async_read_barrier();
        cb_push_back(cb_y, 1);
        cb_push_back(cb_r, 1);
    }
}
