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
// exp_21f in bias form: exp(x - m) as 2^(x / ln2 - m / ln2) with b = 127 - m / ln2 precomputed: xlog2 = x / ln2 + b
// (one FMA, no subtract), only its lower bound clamped (x <= m: xlog2 stays below 256); then exp_21f's integer split
// and polynomial as _sfpu_exp_21f_bf16_<true> (~3 float32 ulp; not bit-identical to the subtract form)
sfpi_inline sfpi::vFloat exp21f_bias(sfpi::vFloat x, sfpi::vFloat b, sfpi::vFloat c0 = 1.0017248f) {
#ifdef EXP_BIAS_PRGM_CONSTS  // 1 / ln2, c1, c2 in the programmable constant registers (exp_bias_consts): no reloads
    sfpi::vFloat xlog2 = sfpi::max(x * sfpi::vConstFloatPrgm0 + b, 0.0f);
    sfpi::vFloat z = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));
    sfpi::vInt exponential_part = sfpi::exexp(z, sfpi::ExponentMode::Biased);
    sfpi::vMag fractional_part = sfpi::exman(z);
    sfpi::vFloat frac = sfpi::convert<sfpi::vFloat>(fractional_part, sfpi::RoundMode::Nearest);
    frac = c0 + frac * (sfpi::vConstFloatPrgm1 + frac * sfpi::vConstFloatPrgm2);
    return sfpi::setexp(frac, exponential_part);
#else
    constexpr float ONE_LN2 = 1.4426950216293334961f;
    sfpi::vFloat xlog2 = sfpi::max(x * ONE_LN2 + b, 0.0f);
    sfpi::vFloat z = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));
    sfpi::vInt exponential_part = sfpi::exexp(z, sfpi::ExponentMode::Biased);
    sfpi::vMag fractional_part = sfpi::exman(z);
    sfpi::vFloat frac = sfpi::convert<sfpi::vFloat>(fractional_part, sfpi::RoundMode::Nearest);
    frac = PolynomialEvaluator::eval(frac, 1.0017248f, 7.839635491371155e-08f, 4.791750143340323e-15f);
    return sfpi::setexp(frac, exponential_part);
#endif
}

// exp_fold with t[m] holding the bias b = 127 - m / ln2 (exp21f_bias)
template <int N, int ITERATIONS = 8>
inline void calculate_exp_fold_bias(
    const std::uint32_t dst_index_first, const std::uint32_t dst_index_m, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    const sfpi::vFloat c0 = 1.0017248f;  // the polynomial's c0 held in a register over the 8 rows (no per-exp reload)
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat b = sfpi::dst_reg[dst_index_m * dst_tile_size_sfpi];
        sfpi::vFloat e = exp21f_bias(sfpi::dst_reg[dst_index_first * dst_tile_size_sfpi], b, c0);
        sfpi::dst_reg[dst_index_first * dst_tile_size_sfpi] = e;
        sfpi::vFloat acc = e;
#pragma GCC unroll 2
        for (int k = 1; k < N; ++k) {
            sfpi::vFloat ek = exp21f_bias(sfpi::dst_reg[(dst_index_first + k) * dst_tile_size_sfpi], b, c0);
            sfpi::dst_reg[(dst_index_first + k) * dst_tile_size_sfpi] = ek;
            acc = acc + ek;
        }
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = acc;
        sfpi::dst_reg++;
    }
}

// exp21f_bias's constants into the programmable constant registers (other SFPU inits may overwrite them: call it after
// sub_exp_tile_init, before each use)
inline void exp_bias_consts() {
    sfpi::vConstFloatPrgm0 = 1.4426950216293334961f;
    sfpi::vConstFloatPrgm1 = 7.839635491371155e-08f;
    sfpi::vConstFloatPrgm2 = 4.791750143340323e-15f;
}

// DEST tile i <- 127 - tile i / ln2 (the row max as exp21f_bias's bias)
template <int ITERATIONS = 8>
inline void calculate_exp_bias_prep() {
    constexpr float NEG_ONE_LN2 = -1.4426950216293334961f;
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat m = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = m * NEG_ONE_LN2 + 127.0f;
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

template <int N>
ALWI void exp_fold_bias_tile(uint32_t idst_first, uint32_t idst_m, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_exp_fold_bias,
        (N, 8 /* ITERATIONS */),
        idst_first,
        idst_m,
        odst,
        VectorMode::RC)));
}

ALWI void exp_bias_prep_tile(uint32_t idst) {
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_exp_bias_prep, (8 /* ITERATIONS */), idst, VectorMode::RC)));
}

ALWI void exp_bias_consts_init() { MATH((ckernel::sfpu::exp_bias_consts())); }
