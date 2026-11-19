// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The 2-D split plain linear's reader (masked_mm_reader.cpp with each core owning a column range [n_begin, n_end)
// as well as a row range; runtime args 7, 8):
// The masked-lane linear's reader: the 8 column-lane mask tiles into c_2 once; then for each of this core's N chunks
// (nc tiles wide) and each K tile k: this core's x tiles (rows row_start.. row_start + rows - 1, column k) into c_0
// and the weight row k's chunk tiles w[k, n0 .. n0 + nc - 1] into c_1.
// Compile-time: x's accessor args, w's, the masks', then kt, nt, nc. Runtime: x addr, w addr, mask addr, first row,
// row count.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t m_addr = get_arg_val<uint32_t>(2);
    const uint32_t row_start = get_arg_val<uint32_t>(3);
    const uint32_t rows = get_arg_val<uint32_t>(4);
    const uint32_t n_begin = get_arg_val<uint32_t>(7);
    const uint32_t n_end = get_arg_val<uint32_t>(8);

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = m_args.next_compile_time_args_offset();
    constexpr uint32_t kt = get_compile_time_arg_val(base);
    constexpr uint32_t nt = get_compile_time_arg_val(base + 1);
    constexpr uint32_t nc = get_compile_time_arg_val(base + 2);
    constexpr uint32_t lanes = get_compile_time_arg_val(base + 3);  // column lanes of x (8, or 4: 8 K terms per 32)
    // 1: a second input (x's trailing bf16 limb) read after each x tile, its product folded in as one more lane
    constexpr uint32_t extra = get_compile_time_arg_val(base + 4);
    constexpr auto lo_args = TensorAccessorArgs<base + 5>();
    constexpr uint32_t S = 1 + extra;  // x tiles per row slot in c_0
    const auto x = TensorAccessor(x_args, x_addr);
    const auto lo = TensorAccessor(lo_args, extra ? get_arg_val<uint32_t>(5) : x_addr);
    // 1: the float32 output block of each N chunk is pre-filled with the bias rows ([32, N] float32, every row the
    // bias) before compute packs into it with L1 accumulation from k = 0; c_5 tells compute the block is ready
    constexpr uint32_t has_bias = get_compile_time_arg_val(lo_args.next_compile_time_args_offset());
    constexpr auto b_args = TensorAccessorArgs<lo_args.next_compile_time_args_offset() + 1>();
    const auto bias = TensorAccessor(b_args, has_bias ? get_arg_val<uint32_t>(6) : x_addr);
    // K tiles per transfer (x rows x kb, row-major, and w kb x nc, row-major; one barrier for them all)
    constexpr uint32_t kb = get_compile_time_arg_val(b_args.next_compile_time_args_offset());
    // 1: the x block is shared by a row of cores (one row group, its column groups side by side): the group's first
    // core reads it from DRAM and multicasts it to the others (runtime args 9..16), which read only their weight
    constexpr uint32_t xmc = get_compile_time_arg_val(b_args.next_compile_time_args_offset() + 1);
    const uint32_t is_sender = xmc ? get_arg_val<uint32_t>(9) : 1;
    const uint32_t mc_sx = xmc ? get_arg_val<uint32_t>(10) : 0;
    const uint32_t mc_sy = xmc ? get_arg_val<uint32_t>(11) : 0;
    const uint32_t mc_ex = xmc ? get_arg_val<uint32_t>(12) : 0;
    const uint32_t mc_ey = xmc ? get_arg_val<uint32_t>(13) : 0;
    const uint32_t mc_dests = xmc ? get_arg_val<uint32_t>(14) : 0;
    const uint32_t snd_x = xmc ? get_arg_val<uint32_t>(15) : 0;
    const uint32_t snd_y = xmc ? get_arg_val<uint32_t>(16) : 0;
    const uint32_t k_base = get_arg_val<uint32_t>(17);  // first weight row tile (a batch entry of a stacked weight)
    const uint32_t sem_snd = get_semaphore(0);  // on the sender: receivers ready
    const uint32_t sem_rcv = get_semaphore(1);  // on each receiver: block landed
    volatile tt_l1_ptr uint32_t* sem_snd_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_snd);
    volatile tt_l1_ptr uint32_t* sem_rcv_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rcv);
    if (xmc && is_sender) {
        *sem_rcv_ptr = VALID;  // (the value multicast to the receivers' flags)
    }
    const auto w = TensorAccessor(w_args, w_addr);
    const auto masks = TensorAccessor(m_args, m_addr);
    const uint32_t bytes = get_local_cb_interface(0).fifo_page_size;

    Noc noc;
    CircularBuffer cb_x(0), cb_w(1), cb_m(2);
    cb_m.reserve_back(lanes + extra);
    for (uint32_t r = 0; r < lanes + extra; ++r) {
        noc.async_read(masks, cb_m, bytes, {.page_id = r}, {.offset_bytes = r * bytes});
    }
    noc.async_read_barrier();
    cb_m.push_back(lanes + extra);

    for (uint32_t n0 = n_begin; n0 < n_end; n0 += nc) {
        if constexpr (has_bias) {
            const uint32_t obytes = get_local_cb_interface(16).fifo_page_size;
            cb_reserve_back(16, rows * nc);  // (the writer has drained the previous block)
            const uint32_t base_ptr = get_write_ptr(16);
            for (uint32_t m = 0; m < rows; ++m) {
                for (uint32_t j = 0; j < nc; ++j) {
                    noc_async_read(bias.get_noc_addr(n0 + j), base_ptr + (m * nc + j) * obytes, obytes);
                }
            }
            noc_async_read_barrier();
            cb_reserve_back(5, 1);
            cb_push_back(5, 1);
        }
        for (uint32_t k0 = 0; k0 < kt; k0 += kb) {
            cb_x.reserve_back(rows * kb);
            const uint32_t x_ptr = get_write_ptr(0);
            if (is_sender) {
                for (uint32_t m = 0; m < rows; ++m) {
                    for (uint32_t kk = 0; kk < kb; ++kk) {
                        const uint32_t page = (row_start + m) * kt + k0 + kk;
                        noc.async_read(x, cb_x, bytes, {.page_id = page}, {.offset_bytes = (m * kb + kk) * bytes});
                    }
                }
            } else {  // ready for the block: flag cleared, the sender told
                noc_semaphore_set(sem_rcv_ptr, INVALID);
                noc_semaphore_inc(get_noc_addr(snd_x, snd_y, sem_snd), 1);
            }
            cb_w.reserve_back(kb * nc);
            const uint32_t cw = n_end - n0 < nc ? n_end - n0 : nc;  // (a short last chunk: its slots past cw unused)
            for (uint32_t kk = 0; kk < kb; ++kk) {
                for (uint32_t j = 0; j < cw; ++j) {
                    noc.async_read(
                        w, cb_w, bytes, {.page_id = (k_base + k0 + kk) * nt + n0 + j}, {.offset_bytes = (kk * nc + j) * bytes});
                }
            }
            noc.async_read_barrier();
            if (xmc) {
                if (is_sender) {
                    noc_semaphore_wait(sem_snd_ptr, mc_dests);
                    noc_semaphore_set(sem_snd_ptr, 0);
                    const uint64_t data_mc = noc_index == 0 ? get_noc_multicast_addr(mc_sx, mc_sy, mc_ex, mc_ey, x_ptr)
                                                            : get_noc_multicast_addr(mc_ex, mc_ey, mc_sx, mc_sy, x_ptr);
                    noc_async_write_multicast(x_ptr, data_mc, rows * kb * bytes, mc_dests);
                    const uint64_t flag_mc = noc_index == 0
                                                 ? get_noc_multicast_addr(mc_sx, mc_sy, mc_ex, mc_ey, sem_rcv)
                                                 : get_noc_multicast_addr(mc_ex, mc_ey, mc_sx, mc_sy, sem_rcv);
                    noc_semaphore_set_multicast(sem_rcv, flag_mc, mc_dests);
                    noc_async_write_barrier();
                } else {
                    noc_semaphore_wait(sem_rcv_ptr, VALID);
                }
            }
            cb_x.push_back(rows * kb);
            cb_w.push_back(kb * nc);
        }
    }
}
