// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass SFPU bodies of ln_modulate.cpp, DEST tiles fixed:
//   row_acc_tile<centered, two>(): D0 += f(D1) (then += f(D2) when two), f(t) = (t - D3)^2 if centered else t
//                                  (row_mean_of's sub_binary_tile / mul_binary_tile / add_binary_tile, in its order)
//   ln_apply_pair_tile():          with D0 / D1 = x of the pair's two columns, D2 = mu, D3 = r (column broadcast),
//                                  D4 / D5 = 1 + scale, D6 / D7 = shift (row broadcast):
//                                  D0 = (((x0 - mu) * r) * s0) + h0, D1 = (((x1 - mu) * r) * s1) + h1
// The same float32 SFPU subtracts, multiplies and adds as sub_binary_tile / mul_binary_tile / add_binary_tile
// (float32 DEST: plain in0 - in1, in0 * in1, in0 + in1), each on the same operands, but one DEST pass per row group
// instead of one per op. Every product feeding an add is stored to DEST and read back before the add so the
// compiler cannot fuse the two into one multiply-add (one rounding instead of two).
#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ckernel::sfpu {

constexpr uint32_t kLnTile = 32;  // one DEST tile in sfpi rows

template <bool CENTERED, bool TWO, int ITERATIONS = 8>
inline void calculate_row_acc() {
    for (int d = 0; d < ITERATIONS; ++d) {
        if constexpr (CENTERED) {
            sfpi::vFloat mu = sfpi::dst_reg[3 * kLnTile];
            sfpi::vFloat a = sfpi::dst_reg[1 * kLnTile];
            a = a - mu;
            sfpi::dst_reg[1 * kLnTile] = a * a;
            if constexpr (TWO) {
                sfpi::vFloat b = sfpi::dst_reg[2 * kLnTile];
                b = b - mu;
                sfpi::dst_reg[2 * kLnTile] = b * b;
            }
        }
        sfpi::vFloat acc = sfpi::dst_reg[0];
        sfpi::vFloat t1 = sfpi::dst_reg[1 * kLnTile];
        acc = acc + t1;
        if constexpr (TWO) {
            sfpi::dst_reg[0] = acc;
            acc = sfpi::dst_reg[0];
            sfpi::vFloat t2 = sfpi::dst_reg[2 * kLnTile];
            acc = acc + t2;
        }
        sfpi::dst_reg[0] = acc;
        sfpi::dst_reg++;
    }
}

// one-pass statistics (ln_modulate.cpp ONEPASS_STATS): D0 accumulates x, D4 accumulates x * x over the row's tiles
// (FIRST: D0 holds the row's first tile, D4 = D0 * D0; else D0 += D1 (+ D2), D4 += D1 * D1 (+ D2 * D2))
template <bool FIRST, bool TWO, int ITERATIONS = 8>
inline void calculate_row_stats() {
    for (int d = 0; d < ITERATIONS; ++d) {
        if constexpr (FIRST) {
            sfpi::vFloat a = sfpi::dst_reg[0];
            sfpi::dst_reg[4 * kLnTile] = a * a;
        } else {
            sfpi::vFloat acc = sfpi::dst_reg[0];
            sfpi::vFloat sq = sfpi::dst_reg[4 * kLnTile];
            sfpi::vFloat t1 = sfpi::dst_reg[1 * kLnTile];
            acc = acc + t1;
            sq = sq + t1 * t1;
            if constexpr (TWO) {
                sfpi::vFloat t2 = sfpi::dst_reg[2 * kLnTile];
                acc = acc + t2;
                sq = sq + t2 * t2;
            }
            sfpi::dst_reg[0] = acc;
            sfpi::dst_reg[4 * kLnTile] = sq;
        }
        sfpi::dst_reg++;
    }
}

// D4 = max(D4 - D0 * D0, 0): the variance from the means of x (D0) and x * x (D4)
template <int ITERATIONS = 8>
inline void calculate_row_var() {
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat mu = sfpi::dst_reg[0];
        sfpi::vFloat v = sfpi::dst_reg[4 * kLnTile];
        v = v - mu * mu;
        v_if(v < 0.0f) { v = 0.0f; }
        v_endif;
        sfpi::dst_reg[4 * kLnTile] = v;
        sfpi::dst_reg++;
    }
}

template <int ITERATIONS = 8>
inline void calculate_ln_apply_pair() {
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat mu = sfpi::dst_reg[2 * kLnTile];
        sfpi::vFloat r = sfpi::dst_reg[3 * kLnTile];
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1 * kLnTile];
        sfpi::vFloat s0 = sfpi::dst_reg[4 * kLnTile];
        sfpi::vFloat s1 = sfpi::dst_reg[5 * kLnTile];
        x0 = x0 - mu;
        x1 = x1 - mu;
        x0 = x0 * r;
        x1 = x1 * r;
        // the products through DEST (no multiply-add fusion with the shift add)
        sfpi::dst_reg[0] = x0 * s0;
        sfpi::dst_reg[1 * kLnTile] = x1 * s1;
        sfpi::vFloat u0 = sfpi::dst_reg[0];
        sfpi::vFloat u1 = sfpi::dst_reg[1 * kLnTile];
        sfpi::vFloat h0 = sfpi::dst_reg[6 * kLnTile];
        sfpi::vFloat h1 = sfpi::dst_reg[7 * kLnTile];
        sfpi::dst_reg[0] = u0 + h0;
        sfpi::dst_reg[1 * kLnTile] = u1 + h1;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

ALWI void ln_mod_sfpu_init() { MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>())); }

template <bool centered, bool two>
ALWI void row_acc_tile() {
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_row_acc, (centered, two, 8 /* ITERATIONS */), 0, VectorMode::RC)));
}

ALWI void ln_apply_pair_tile() {
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_ln_apply_pair, (8 /* ITERATIONS */), 0, VectorMode::RC)));
}

template <bool first, bool two>
ALWI void row_stats_tile() {
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_row_stats, (first, two, 8 /* ITERATIONS */), 0, VectorMode::RC)));
}

ALWI void row_var_tile() {
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_row_var, (8 /* ITERATIONS */), 0, VectorMode::RC)));
}
