// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass SFPU bodies of rms_rope_split_bf16.cpp's column pair (c, c' = c + Dt / 2), DEST tiles fixed:
//   rms_norm_pair_tile():  D1 = (D1 * D0) * D3, D2 = (D2 * D0) * D4
//                          (x_c, x_c' times the row scale, then their weight tiles: rms_apply's two multiplies)
//   rope_pair_tile<split>(): with D1 = xn_c, D2 = xn_c', D3 / D4 = cos_c / sin_c, D5 / D6 = cos_c' / sin_c'
//                          y_c = xn_c * cos_c + (-xn_c') * sin_c, y_c' = xn_c' * cos_c' + xn_c * sin_c'
//                          split: hi_c D3, lo_c D4, hi_c' D5, lo_c' D6 (hi as round_bf16_packer rounds, lo = y - hi);
//                          else y_c D3, y_c' D5.
// The same float32 SFPU multiplies, negation, adds and subtract as mul_binary_tile / negative_tile /
// add_binary_tile / round_bf16_packer_tile / sub_binary_tile (float32 DEST: plain in0 * in1, in0 + in1), each on the
// same operands, but one DEST pass per row group instead of one per op. Every product is stored to DEST and read
// back before its add so the compiler cannot fuse the two into one multiply-add (one rounding instead of two).
#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ckernel::sfpu {

constexpr uint32_t kTile = 32;  // one DEST tile in sfpi rows

template <int ITERATIONS = 8>
inline void calculate_rms_norm_pair() {
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat rs = sfpi::dst_reg[0];
        sfpi::vFloat xc = sfpi::dst_reg[1 * kTile];
        sfpi::vFloat xs = sfpi::dst_reg[2 * kTile];
        sfpi::vFloat wc = sfpi::dst_reg[3 * kTile];
        sfpi::vFloat ws = sfpi::dst_reg[4 * kTile];
        sfpi::vFloat tc = xc * rs;
        sfpi::vFloat ts = xs * rs;
        sfpi::dst_reg[1 * kTile] = tc * wc;
        sfpi::dst_reg[2 * kTile] = ts * ws;
        sfpi::dst_reg++;
    }
}

inline sfpi::vFloat round_bf16_packer_v(sfpi::vFloat v) {
    sfpi::vUInt b = sfpi::as<sfpi::vUInt>(v);
    b = (b + sfpi::vUInt(0x8000u)) & sfpi::vUInt(0xFFFF0000u);
    sfpi::vFloat r = sfpi::as<sfpi::vFloat>(b);
    v_if(sfpi::exexp(v, sfpi::ExponentMode::Biased) == 0) { r = 0.0f; }
    v_endif;
    return r;
}

template <bool SPLIT, int ITERATIONS = 8>
inline void calculate_rope_pair() {
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat xc = sfpi::dst_reg[1 * kTile];
        sfpi::vFloat xs = sfpi::dst_reg[2 * kTile];
        sfpi::vFloat cc = sfpi::dst_reg[3 * kTile];
        sfpi::vFloat sc = sfpi::dst_reg[4 * kTile];
        sfpi::vFloat cs = sfpi::dst_reg[5 * kTile];
        sfpi::vFloat ss = sfpi::dst_reg[6 * kTile];
        sfpi::vFloat nxs = -xs;
        // the four products, through DEST (no multiply-add fusion)
        sfpi::dst_reg[3 * kTile] = xc * cc;
        sfpi::dst_reg[4 * kTile] = nxs * sc;
        sfpi::dst_reg[5 * kTile] = xs * cs;
        sfpi::dst_reg[6 * kTile] = xc * ss;
        sfpi::vFloat ac = sfpi::dst_reg[3 * kTile];
        sfpi::vFloat bc = sfpi::dst_reg[4 * kTile];
        sfpi::vFloat as = sfpi::dst_reg[5 * kTile];
        sfpi::vFloat bs = sfpi::dst_reg[6 * kTile];
        sfpi::vFloat yc = ac + bc;
        sfpi::vFloat ys = as + bs;
        if constexpr (SPLIT) {
            sfpi::vFloat hc = round_bf16_packer_v(yc);
            sfpi::vFloat hs = round_bf16_packer_v(ys);
            sfpi::dst_reg[3 * kTile] = hc;
            sfpi::dst_reg[4 * kTile] = yc - hc;
            sfpi::dst_reg[5 * kTile] = hs;
            sfpi::dst_reg[6 * kTile] = ys - hs;
        } else {
            sfpi::dst_reg[3 * kTile] = yc;
            sfpi::dst_reg[5 * kTile] = ys;
        }
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

ALWI void rms_rope_sfpu_init() { MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>())); }

ALWI void rms_norm_pair_tile() {
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rms_norm_pair, (8 /* ITERATIONS */), 0, VectorMode::RC)));
}

template <bool split>
ALWI void rope_pair_tile() {
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rope_pair, (split, 8 /* ITERATIONS */), 0, VectorMode::RC)));
}
