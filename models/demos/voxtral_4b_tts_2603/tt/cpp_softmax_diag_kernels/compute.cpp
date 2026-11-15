// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The compute kernel of the diagonal compact softmax (see tt/cpp_softmax_diag.py). Words c * 32 .. c * 32 + 31 of
// packed tile j are the diagonal of unit c's score tile j, so every step is elementwise over the ST packed tiles,
// and on face 0 only (VectorMode::None: one pass of the per-lane function): cpp_softmax's float32 SFPU primitives
// in its order, all in DEST (full sync: 8 float32 tiles), where cpp_softmax packs and re-unpacks each float32
// result losslessly:
//   s = raw + mask        add_binary_tile<NearestEven> (the mask's diagonal: zero)
//   m = row max           binary_max_tile fold (cpp_softmax's row reduce then only meets masked entries)
//   e = exp(s - m)        sub_binary_tile<NearestEven>, exp_tile
//   z = row sum           add_binary_tile fold (the masked entries' exp is exactly 0)
//   y = e / z             div_binary_tile

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"

constexpr uint32_t ST = get_compile_time_arg_val(0);

constexpr auto cb_raw = tt::CBIndex::c_0;
constexpr auto cb_zero = tt::CBIndex::c_1;
constexpr auto cb_y = tt::CBIndex::c_16;

// DEST tiles: the ST scores / weights, then the zero, the max and the sum.
constexpr uint32_t D_ZERO = ST;
constexpr uint32_t D_MAX = ST + 1;
constexpr uint32_t D_SUM = ST + 2;
static_assert(ST >= 2 && D_SUM < 8, "ST scores and 3 more tiles in a full-sync float32 DEST");

constexpr auto FACE0 = VectorMode::None;

// add_binary_tile / sub_binary_tile / div_binary_tile with their stock template arguments, on face 0.
template <ckernel::BinaryOp OP, ckernel::DstRoundingMode RM>
inline void binary_face0(uint32_t a, uint32_t b, uint32_t o) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary, (APPROX, OP, 8, DST_ACCUM_MODE, RM), a, b, o, FACE0)));
}

inline void div_face0(uint32_t a, uint32_t b, uint32_t o) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_div,
        (APPROX, ckernel::BinaryOp::DIV, 8, DST_ACCUM_MODE),
        a,
        b,
        o,
        FACE0)));
}

void kernel_main() {
    compute_kernel_hw_startup(cb_raw, cb_y);

    cb_wait_front(cb_raw, ST);
    cb_wait_front(cb_zero, 1);
    tile_regs_acquire();
    copy_init(cb_raw);
    for (uint32_t w = 0; w < ST; ++w) {
        copy_tile(cb_raw, w, w);
    }
    copy_init(cb_zero);
    copy_tile(cb_zero, 0, D_ZERO);

    // s = raw + mask
    add_binary_tile_init();
    for (uint32_t w = 0; w < ST; ++w) {
        binary_face0<ckernel::BinaryOp::ADD, ckernel::DstRoundingMode::NearestEven>(w, D_ZERO, w);
    }

    // m = row max: ((s0 max s1) max s2) ..
    binary_max_tile_init();
    binary_max_tile(0, 1, D_MAX, FACE0);
    for (uint32_t w = 2; w < ST; ++w) {
        binary_max_tile(D_MAX, w, D_MAX, FACE0);
    }

    // e = exp(s - m)
    for (uint32_t w = 0; w < ST; ++w) {
        sub_binary_tile_init();
        binary_face0<ckernel::BinaryOp::SUB, ckernel::DstRoundingMode::NearestEven>(w, D_MAX, w);
        exp_tile_init();
        exp_tile(w, FACE0);
    }

    // z = row sum: ((e0 + e1) + e2) ..
    add_binary_tile_init();
    binary_face0<ckernel::BinaryOp::ADD, ckernel::DstRoundingMode::Default>(0, 1, D_SUM);
    for (uint32_t w = 2; w < ST; ++w) {
        binary_face0<ckernel::BinaryOp::ADD, ckernel::DstRoundingMode::Default>(D_SUM, w, D_SUM);
    }

    // y = e / z
    div_binary_tile_init();
    for (uint32_t w = 0; w < ST; ++w) {
        div_face0(w, D_SUM, w);
    }
    tile_regs_commit();
    cb_pop_front(cb_raw, ST);
    cb_pop_front(cb_zero, 1);

    cb_reserve_back(cb_y, ST);
    tile_regs_wait();
    for (uint32_t w = 0; w < ST; ++w) {
        pack_tile(w, cb_y);
    }
    tile_regs_release();
    cb_push_back(cb_y, ST);
}
