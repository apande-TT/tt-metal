// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The SFPU float32 divide (div_binary_tile, fp32 DEST: calculate_sfpu_binary_div) split in two for a divisor shared
// by many tiles:
//   recip_iter2_tile(i): DEST tile i <- sfpu_reciprocal_iter<2>(tile i), the reciprocal the divide makes per call
//                        (call recip_iter2_tile_init() first: the unary SFPU setup and the reciprocal constants)
//   div_by_recip_tile(a, b, out): out <- a / b, the divide's own steps with r = 1 / b read from tile b + 1 instead
//                        of recomputed: q = a * r, the residual (Markstein) step q + (a - q * b) * r where q is
//                        finite, and the b == 0 cases -- bit-identical to div_binary_tile(a, b, out) when tile b + 1
//                        holds recip_iter2_tile of tile b (call div_binary_tile_init() first)
#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"

#ifdef TRISC_MATH
#include <limits>

#include "ckernel_sfpu_recip.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ckernel::sfpu {

template <int ITERATIONS = 8>
inline void calculate_recip_iter2() {
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat in = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = sfpu_reciprocal_iter<2>(in);
        sfpi::dst_reg++;
    }
}

template <int ITERATIONS = 8>
inline void calculate_div_by_recip(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in0 = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat in1 = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat r = sfpi::dst_reg[(dst_index_in1 + 1) * dst_tile_size_sfpi];
        sfpi::vFloat result = in0 * r;
        v_if(sfpi::is_finite(result)) {
            sfpi::vFloat e = in0 - result * in1;
            result = result + e * r;
        }
        v_endif;
        v_if(in1 == 0) {
            v_if(in0 == 0) { result = std::numeric_limits<float>::quiet_NaN(); }
            v_else {
                result = std::numeric_limits<float>::infinity();
                result = sfpi::copysgn(result, in0);
            }
            v_endif;
        }
        v_endif;
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

// calculate_div_by_recip + the split of its quotient q into bf16 limbs (split_bf16.cpp's steps) in one pass:
// hi = q rounded as the packer's bf16 narrowing rounds (round_bf16_packer.h) -> tile in1 + 1 (over r, read first),
// lo = q - hi (the SFPU float32 subtract) -> tile out
template <int ITERATIONS = 8>
inline void calculate_div_by_recip_split(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in0 = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat in1 = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat r = sfpi::dst_reg[(dst_index_in1 + 1) * dst_tile_size_sfpi];
        sfpi::vFloat result = in0 * r;
        v_if(sfpi::is_finite(result)) {
            sfpi::vFloat e = in0 - result * in1;
            result = result + e * r;
        }
        v_endif;
        v_if(in1 == 0) {
            v_if(in0 == 0) { result = std::numeric_limits<float>::quiet_NaN(); }
            v_else {
                result = std::numeric_limits<float>::infinity();
                result = sfpi::copysgn(result, in0);
            }
            v_endif;
        }
        v_endif;
        sfpi::vUInt b = sfpi::as<sfpi::vUInt>(result);
        b = (b + sfpi::vUInt(0x8000u)) & sfpi::vUInt(0xFFFF0000u);
        sfpi::vFloat hi = sfpi::as<sfpi::vFloat>(b);
        v_if(sfpi::exexp(result, sfpi::ExponentMode::Biased) == 0) { hi = 0.0f; }
        v_endif;
        sfpi::dst_reg[(dst_index_in1 + 1) * dst_tile_size_sfpi] = hi;
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result - hi;
        sfpi::dst_reg++;
    }
}

// calculate_div_by_recip_split's hi limb alone (the softmax P @ V reads only hi): the same quotient and rounding,
// no lo store, and no b == 0 cases -- a softmax denominator is >= 1 (the row max contributes exp(0) = 1)
template <int ITERATIONS = 8>
inline void calculate_div_by_recip_hi(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in0 = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat in1 = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat r = sfpi::dst_reg[(dst_index_in1 + 1) * dst_tile_size_sfpi];
        sfpi::vFloat result = in0 * r;
        v_if(sfpi::is_finite(result)) {
            sfpi::vFloat e = in0 - result * in1;
            result = result + e * r;
        }
        v_endif;
        sfpi::vUInt b = sfpi::as<sfpi::vUInt>(result);
        b = (b + sfpi::vUInt(0x8000u)) & sfpi::vUInt(0xFFFF0000u);
        sfpi::vFloat hi = sfpi::as<sfpi::vFloat>(b);
        v_if(sfpi::exexp(result, sfpi::ExponentMode::Biased) == 0) { hi = 0.0f; }
        v_endif;
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = hi;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

ALWI void recip_iter2_tile_init() {
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));
}

ALWI void recip_iter2_tile(uint32_t idst) {
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_recip_iter2, (8 /* ITERATIONS */), idst, VectorMode::RC)));
}

ALWI void div_by_recip_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_div_by_recip, (8 /* ITERATIONS */), idst0, idst1, odst, VectorMode::RC)));
}

// div_by_recip_tile(a, b, out) then the bf16 limb split of the quotient: hi -> tile b + 1, lo -> tile out (one pass;
// bit-identical to div_by_recip_tile + copy_dest_values + round_bf16_packer_tile + sub_binary_tile)
ALWI void div_by_recip_split_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_div_by_recip_split,
        (8 /* ITERATIONS */),
        idst0,
        idst1,
        odst,
        VectorMode::RC)));
}

// div_by_recip_split_tile's hi limb alone -> tile out (r read from tile b + 1; softmax denominators only: b >= 1);
// out may be a itself (in place)
ALWI void div_by_recip_hi_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_div_by_recip_hi, (8 /* ITERATIONS */), idst0, idst1, odst, VectorMode::RC)));
}
