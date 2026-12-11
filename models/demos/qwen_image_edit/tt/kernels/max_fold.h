// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// max_fold_tile<K>(acc, first): DEST tile acc <- max(acc, t[first], ..., t[first + K - 1]) in ONE SFPU pass (sfpi::max,
// an SFPSWAP min / max per tile: exact), the running max in a register. Call add_binary_tile_init() first.
#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_binary_sfpu_macros.h"

namespace ckernel::sfpu {

template <int K, int ITERATIONS = 8>
inline void calculate_max_fold(
    const std::uint32_t dst_index_acc, const std::uint32_t dst_index_first, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat acc = sfpi::dst_reg[dst_index_acc * dst_tile_size_sfpi];
#pragma GCC unroll 3
        for (int k = 0; k < K; ++k) {
            acc = sfpi::max(acc, sfpi::vFloat(sfpi::dst_reg[(dst_index_first + k) * dst_tile_size_sfpi]));
        }
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = acc;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

template <int K>
ALWI void max_fold_tile(uint32_t idst_acc, uint32_t idst_first) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_max_fold,
        (K, 8 /* ITERATIONS */),
        idst_acc,
        idst_first,
        idst_acc,
        VectorMode::RC)));
}

// max_fold_to_tile<K>(acc, first, out): DEST tile out <- ((acc + t[first]) ...) + t[first + K - 1] (as max_fold_tile,
// the result written to out: acc and the t tiles kept)
template <int K>
ALWI void max_fold_to_tile(uint32_t idst_acc, uint32_t idst_first, uint32_t idst_out) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_max_fold,
        (K, 8 /* ITERATIONS */),
        idst_acc,
        idst_first,
        idst_out,
        VectorMode::RC)));
}
