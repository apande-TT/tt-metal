// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sub_exp_tile(a, b, out): out <- exp(a - b) in ONE SFPU pass, bit-identical (float32 DEST) to
// sub_binary_tile(a, b, out) then exp_tile<false>(out): the SFPU float32 subtract a - b, then the accurate exponential
// exp_tile<false> runs per element (_ckernel_sfpu_exp_accurate_<false, fp32>, unscaled). Call sub_exp_tile_init()
// first (the exponential's constants, then the binary SFPU setup).
#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"

#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"

namespace ckernel::sfpu {

template <int ITERATIONS = 8>
inline void calculate_sub_exp(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in0 = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat in1 = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat v = in0 - in1;
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] =
            _ckernel_sfpu_exp_accurate_<false, true>(v, p_sfpu::kCONST_1_FP16B);
        sfpi::dst_reg++;
    }
}

// the same exp(a - b) with the exp_21f exponential (~3 float32 ulp: Moroz et al. exp_21f, clamped to [-88.5, 88.5])
// instead of the float32-accurate one: about half the SFPU instructions per element
template <int ITERATIONS = 8>
inline void calculate_sub_exp_21f(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in0 = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat in1 = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat v = in0 - in1;
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = _sfpu_exp_21f_bf16_<true>(v);
        sfpi::dst_reg++;
    }
}

// exp_fold<N>(first, m, out): for k < N, t[first + k] <- exp_21f(t[first + k] - t[m]) and t[out] <- the e's sum in
// order (((e0) + e1) + e2): sub_exp_21f_tile on each, then add_fold_to_tile<N - 1>(first, first + 1, out), as ONE SFPU
// pass (the row max read once per row of lanes, the e's summed from registers); t[out] may be t[m] (read first)
template <int N, int ITERATIONS = 8>
inline void calculate_exp_fold(
    const std::uint32_t dst_index_first, const std::uint32_t dst_index_m, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat m = sfpi::dst_reg[dst_index_m * dst_tile_size_sfpi];
        sfpi::vFloat e = _sfpu_exp_21f_bf16_<true>(sfpi::dst_reg[dst_index_first * dst_tile_size_sfpi] - m);
        sfpi::dst_reg[dst_index_first * dst_tile_size_sfpi] = e;
        sfpi::vFloat acc = e;
#pragma GCC unroll 2
        for (int k = 1; k < N; ++k) {
            sfpi::vFloat ek = _sfpu_exp_21f_bf16_<true>(sfpi::dst_reg[(dst_index_first + k) * dst_tile_size_sfpi] - m);
            sfpi::dst_reg[(dst_index_first + k) * dst_tile_size_sfpi] = ek;
            acc = acc + ek;
        }
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = acc;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

ALWI void sub_exp_tile_init() {
    exp_tile_init<false>();
    sub_binary_tile_init();
}

ALWI void sub_exp_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sub_exp, (8 /* ITERATIONS */), idst0, idst1, odst, VectorMode::RC)));
}

ALWI void sub_exp_21f_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sub_exp_21f, (8 /* ITERATIONS */), idst0, idst1, odst, VectorMode::RC)));
}

// call sub_exp_tile_init() first
template <int N>
ALWI void exp_fold_tile(uint32_t idst_first, uint32_t idst_m, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_exp_fold,
        (N, 8 /* ITERATIONS */),
        idst_first,
        idst_m,
        odst,
        VectorMode::RC)));
}
