// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// modulate_reader.cpp with its broadcasts formed here instead of by three ttnn multiplies by ones: for output tile i
// of a [B, S, D] float32 tensor (Ct = D / 32 tiles per tile row, St = S / 32 tile rows per sample), xc's page i into
// c_0; the raw row factor [B, S, 1] (page i / Ct) into c_1 as a column-broadcast tile (pushed when a tile row
// starts); the sample's raw scale / shift [B, 1, D] (page (i / Ct / St) * Ct + i % Ct, row 0 only) into c_2 / c_3 as
// row-broadcast tiles; once, up front, a tile of 1.0f into c_4 (the compute's 1 + scale). The fills are binary_ng's,
// so the values are those of the multiplies by ones they replace.
// Compile-time: the four accessor args, then Ct, St. Runtime: the four addresses, num_tiles, start_id, then the
// scale / shift column offsets, page strides and the 2-D mode (see below).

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
    const uint32_t addr_h = get_arg_val<uint32_t>(3);
    const uint32_t num_tiles = get_arg_val<uint32_t>(4);
    const uint32_t start_id = get_arg_val<uint32_t>(5);
    // scale / shift addressing: page = (sample-block) * bstride + off + c. mode 0: [B, 1, D] tensors (padded
    // [B, 32, D]) -- sample b's tile row is b, its values in row 0; mode 1: a 2-D [B, W] tensor (the gathered
    // modulation vector) read at a column-tile offset -- sample b's values in row b % 32 of tile row b / 32.
    const uint32_t s_off = get_arg_val<uint32_t>(6);
    const uint32_t h_off = get_arg_val<uint32_t>(7);
    const uint32_t s_bstride = get_arg_val<uint32_t>(8);
    const uint32_t h_bstride = get_arg_val<uint32_t>(9);
    const uint32_t mode2d = get_arg_val<uint32_t>(10);
    // from_ss (arg 11): r's slot carries the row's sum of squared deviations; constant tiles 1 / D (arg 12) and eps
    // (arg 13), float32 bits, go into c_5 / c_6 once
    const uint32_t from_ss = get_arg_val<uint32_t>(11);
    const uint32_t inv_bits = get_arg_val<uint32_t>(12);
    const uint32_t eps_bits = get_arg_val<uint32_t>(13);

    constexpr auto args_x = TensorAccessorArgs<0>();
    constexpr auto args_r = TensorAccessorArgs<args_x.next_compile_time_args_offset()>();
    constexpr auto args_s = TensorAccessorArgs<args_r.next_compile_time_args_offset()>();
    constexpr auto args_h = TensorAccessorArgs<args_s.next_compile_time_args_offset()>();
    constexpr uint32_t ct = get_compile_time_arg_val(args_h.next_compile_time_args_offset());
    constexpr uint32_t st = get_compile_time_arg_val(args_h.next_compile_time_args_offset() + 1);
    const auto src_x = TensorAccessor(args_x, addr_x);
    const auto src_r = TensorAccessor(args_r, addr_r);
    const auto src_s = TensorAccessor(args_s, addr_s);
    const auto src_h = TensorAccessor(args_h, addr_h);
    constexpr uint32_t cb_x = 0, cb_r = 1, cb_s = 2, cb_h = 3, cb_one = 4;
    constexpr uint32_t bytes = 4096;

    cb_reserve_back(cb_one, 1);
    {
        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
        for (uint32_t k = 0; k < 1024; ++k) {
            p[k] = 0x3f800000u;  // 1.0f
        }
    }
    cb_push_back(cb_one, 1);
    if (from_ss) {
        for (uint32_t q = 0; q < 2; ++q) {
            const uint32_t cbq = 5 + q, bits = q == 0 ? inv_bits : eps_bits;
            cb_reserve_back(cbq, 1);
            auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cbq));
            for (uint32_t k = 0; k < 1024; ++k) {
                p[k] = bits;
            }
            cb_push_back(cbq, 1);
        }
    }

    for (uint32_t i = start_id; i < start_id + num_tiles; ++i) {
        const uint32_t row = i / ct;
        const uint32_t c = i - row * ct;
        const bool new_row = (i == start_id) || (c == 0);
        const uint32_t b = row / st;
        const uint32_t bt = mode2d ? b / 32 : b;
        const uint32_t brow = mode2d ? b % 32 : 0;
        const uint32_t fo = (brow < 16 ? 0 : 2048) + (brow % 16) * 64;  // the sample's row in faces 0/1 (or 2/3)
        const uint32_t vs = bt * s_bstride + s_off + c, vh = bt * h_bstride + h_off + c;
        uint32_t l1_r = 0;
        if (new_row) {
            cb_reserve_back(cb_r, 1);
            l1_r = get_write_ptr(cb_r);
            noc_async_read(src_r.get_noc_addr(row), l1_r, bytes);
        }
        cb_reserve_back(cb_x, 1);
        noc_async_read(src_x.get_noc_addr(i), get_write_ptr(cb_x), bytes);
        cb_reserve_back(cb_s, 1);
        const uint32_t l1_s = get_write_ptr(cb_s);
        noc_async_read(src_s.get_noc_addr(vs, fo), l1_s, 64);
        noc_async_read(src_s.get_noc_addr(vs, fo + 1024), l1_s + 1024, 64);
        cb_reserve_back(cb_h, 1);
        const uint32_t l1_h = get_write_ptr(cb_h);
        noc_async_read(src_h.get_noc_addr(vh, fo), l1_h, 64);
        noc_async_read(src_h.get_noc_addr(vh, fo + 1024), l1_h + 1024, 64);
        noc_async_read_barrier();
        if (new_row) {
            fill_first_column(l1_r);
            cb_push_back(cb_r, 1);
        }
        fill_first_row(l1_s);
        fill_first_row(l1_h);
        cb_push_back(cb_x, 1);
        cb_push_back(cb_s, 1);
        cb_push_back(cb_h, 1);
    }
}
