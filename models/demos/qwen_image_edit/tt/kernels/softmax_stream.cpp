// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// softmax_rows.cpp for tile rows too long to keep in L1 (e.g. the 1024 x 1024 denoise attention: Sk = 9696, 303
// float32 tiles = 1.2 MB per row): the reader streams each row three times and every pass recomputes x from s
// with the same LLK calls, so the same float32 operands reach the same SFPU ops in the same order as the stock
// chain p = (s + mask - max(s + mask)).exp() / sum(...) (and softmax_rows.cpp):
//   pass 1: x = s + bcast_row(mask) (padding <- -inf), folded into the row max in DST 0 as the accurate fp32
//           reduce W folds (DST 0 = tile 0, then binary_max_tile with each next tile), sfpu_reduce REDUCE_ROW
//   pass 2: x again, e = exp(x - bcast_col(mx)) (padding <- 0), folded into the row sum in DST 0 (one float32
//           add per tile in tile order, as add_fold_tile makes them), sfpu_reduce REDUCE_ROW
//   pass 3: x, e again, p = e / bcast_col(den) (div_by_recip with r = 1 / bcast_col(den) made once per row) and,
//           with `split`, p's bf16 limbs (hi, lo) as softmax_rows.cpp makes them
// The x / e tiles of a pass live only in DEST (DST 0 or 1 is the tile, DST 2 / 3 are the mask / pad scratch), so
// L1 holds only the streamed 2 * batch tile buffers.
// With `group` > 1 a row is split over `group` cores, each taking the row's tiles [w0, w1): a core's pass 1 / 2
// fold (the elementwise max / sum tile before the row reduce) goes to cb_part, the writer swaps it with the other
// cores of the group, and every core folds the group's partials in group order (the same bits on each core) before
// the row reduce. The max is exact under any order; the sum is reassociated (per-core folds, then across cores).
// With `ecache` (the reader keeps all of [w0, w1) in L1, cb_cache): pass 2 packs each e tile over its x tile in
// cb_cache, then the sum folds them from there and pass 3 divides them from there (no x / e recompute, no stream);
// the reader starts the next row's cache writes only once pass 3 has popped its row token (cb_row).

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/where.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/copy_dest_values.h"
#include "div_by_recip.h"
#include "sub_exp.h"
#include "add_fold.h"
#include "round_bf16_packer.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_mask = 1;  // streamed mask tiles (row 0 valid), one per logit tile
constexpr uint32_t cb_s = 2;     // streamed logit tiles
constexpr uint32_t cb_mx = 3;    // row max (column 0 valid)
constexpr uint32_t cb_den = 4;   // row sum (column 0 valid)
constexpr uint32_t cb_pad = 5;   // padding masks (1.0 in the padding): right, bottom, corner (those present)
constexpr uint32_t cb_part = 7;  // group: this core's max / sum fold tile, swapped by the writer
constexpr uint32_t cb_gmax = 8;  // group: the group's max fold tiles (in group order)
constexpr uint32_t cb_gsum = 9;  // group: the group's sum fold tiles
constexpr uint32_t cb_cache = 6;  // ecache: the row's tiles [w0, w1) (x from the reader, then e in place)
constexpr uint32_t cb_row = 10;   // ecache: one token per row from the reader, popped when pass 3 is done
constexpr uint32_t cb_tok = 27;   // ecache: packer -> unpacker token: the in-place e packs have landed
constexpr uint32_t cb_out = 16;  // probabilities (or with `split` their bf16 hi limb), drained by the writer
constexpr uint32_t cb_lo = 17;   // split: bf16(p - float32(hi))
constexpr uint32_t cb_mxb = 26;  // bcast_col(mx) of the current row (float32)
constexpr uint32_t cb_rcp = 25;  // 1 / bcast_col(den) of the current row (float32)

// fill_pad_compute.cpp's process_masked_tile on the tile in DST d: padding (mask tile pad_tile != 0) <- the fill
// bits, the rest kept (where_tile into DST 2, copied back to d exactly)
inline void fill_padding(uint32_t pad_tile, uint32_t fill_bits, uint32_t d) {
    copy_init(cb_pad);
    copy_tile(cb_pad, pad_tile, 2);
    fill_tile_init();
    fill_tile_bitcast(3, fill_bits);
    where_tile_init();
    where_tile<DataFormat::Float32>(2, 3, d, 2);
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(2, d);
}

// the next streamed x = s + bcast_row(mask) (or s) into DST d (DST 2 scratch), its padding <- fill_bits
// masked: this tile's columns may carry a non-zero mask (else the mask is known 0 there and x = s exactly)
template <bool has_mask>
inline void load_x(uint32_t d, int32_t pt, uint32_t fill_bits, bool masked) {
    CircularBuffer s(cb_s);
    CircularBuffer mask(cb_mask);
    s.wait_front(1);
    if (has_mask && masked) {
        mask.wait_front(1);
        unary_bcast_init<ckernel::BroadcastType::ROW>(cb_mask);
        unary_bcast<ckernel::BroadcastType::ROW>(cb_mask, 0, 2);
    }
    copy_init(cb_s);
    copy_tile(cb_s, 0, d);
    if (has_mask && masked) {
        add_binary_tile_init();
        add_binary_tile<ckernel::DstRoundingMode::NearestEven>(d, 2, d);
        mask.pop_front(1);
    }
    s.pop_front(1);
    if (pt >= 0) {
        fill_padding(pt, fill_bits, d);
    }
}

// e = exp(x - bcast_col(mx)) of the next streamed tile into DST d (padding <- 0)
template <bool has_mask>
inline void load_e(uint32_t d, int32_t pt, bool masked) {
    constexpr uint32_t neg_inf_bits = 0xFF800000u;  // FillPad value of ttnn.max (-inf)
    constexpr uint32_t zero_bits = 0x00000000u;      // FillPad value of ttnn.sum (0.0)
    load_x<has_mask>(d, pt, neg_inf_bits, masked);
    copy_init(cb_mxb);
    copy_tile(cb_mxb, 0, 2);
    sub_exp_tile_init();
    sub_exp_tile(d, 2, d);
    if (pt >= 0) {
        fill_padding(pt, zero_bits, d);
    }
}

// group > 1: hand the fold tile in DST 0 to the writer, then fold the group's tiles from cb_g into DST 0 in group
// order (DEST acquired again on return)
template <uint32_t group, bool is_max>
inline void fold_group(uint32_t cb_g) {
    if constexpr (group > 1) {
        CircularBuffer part(cb_part);
        CircularBuffer g(cb_g);
        part.reserve_back(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_part);
        pack_tile(0, cb_part);
        tile_regs_release();
        part.push_back(1);
        g.wait_front(group);
        tile_regs_acquire();
        copy_init(cb_g);
        copy_tile(cb_g, 0, 0);
        for (uint32_t i = 1; i < group; ++i) {
            copy_init(cb_g);
            copy_tile(cb_g, i, 1);
            if constexpr (is_max) {
                binary_max_tile_init();
                binary_max_tile(0, 1, 0);
            } else {
                add_binary_tile_init();
                add_fold_tile<1>(0, 1);
            }
        }
        g.pop_front(group);
    }
}

template <ckernel::PoolType pool>
inline void finish_reduce(uint32_t cb_red) {
    CircularBuffer red(cb_red);
    red.reserve_back(1);
    sfpu_reduce_init<pool, DataFormat::Float32>();
    sfpu_reduce<pool, DataFormat::Float32, ckernel::ReduceDim::REDUCE_ROW>(0, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_red);
    PACK((llk_pack_reduce_mask_config<ckernel::ReduceDim::REDUCE_ROW, ckernel::PackMode::Default>(cb_red)));
    pack_tile(0, cb_red);
    PACK((llk_pack_reduce_mask_clear()));
    tile_regs_release();
    red.push_back(1);
}

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    const uint32_t start_row = get_arg_val<uint32_t>(1);
    const uint32_t mask_tiles = get_arg_val<uint32_t>(2);  // the mask can be non-zero only in tiles [0, mask_tiles)
    const uint32_t w0 = get_arg_val<uint32_t>(3);  // this core's tiles of each row: [w0, w1)
    const uint32_t w1 = get_arg_val<uint32_t>(4);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t Ht = get_compile_time_arg_val(1);
    constexpr bool has_mask = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t w_mod = get_compile_time_arg_val(5);  // Sk % 32 (0: no right padding)
    constexpr uint32_t h_mod = get_compile_time_arg_val(6);  // Sq % 32 (0: no bottom padding)
    constexpr bool split = get_compile_time_arg_val(7) != 0;  // write p's bf16 limbs (hi, lo) instead of p
    constexpr bool split_lo = get_compile_time_arg_val(7) != 2;  // 2: the hi limb alone (lo not packed)
    constexpr uint32_t group = get_compile_time_arg_val(8);   // cores sharing each row
    constexpr bool ecache = get_compile_time_arg_val(9) != 0;  // all of [w0, w1) cached in L1 (see above)
    constexpr uint32_t num_pad = (w_mod != 0) + (h_mod != 0) + (w_mod != 0 && h_mod != 0);
    constexpr uint32_t pad_bottom = w_mod != 0 ? 1 : 0;  // index of the bottom mask in cb_pad (corner: + 1)
    constexpr uint32_t neg_inf_bits = 0xFF800000u;

    CircularBuffer mx(cb_mx);
    CircularBuffer den(cb_den);
    CircularBuffer out(cb_out);
    CircularBuffer mxb(cb_mxb);
    CircularBuffer rcp(cb_rcp);

    compute_kernel_hw_startup(cb_s, cb_out);
    if constexpr (num_pad > 0) {
        CircularBuffer pad(cb_pad);
        pad.wait_front(num_pad);
    }

    for (uint32_t r = start_row; r < start_row + num_rows; ++r) {
        const bool bottom = h_mod != 0 && r % Ht == Ht - 1;
        auto pad_tile = [&](uint32_t wt) -> int32_t {
            const bool right = w_mod != 0 && wt == Wt - 1;
            return right ? (bottom ? int32_t(pad_bottom + 1) : 0) : (bottom ? int32_t(pad_bottom) : -1);
        };

        // pass 1: mx = max over the row's x tiles
        tile_regs_acquire();
        for (uint32_t wt = w0; wt < w1; ++wt) {
            load_x<has_mask>(wt == w0 ? 0 : 1, pad_tile(wt), neg_inf_bits, wt < mask_tiles);
            if (wt > w0) {
                binary_max_tile_init();
                binary_max_tile(0, 1, 0);
            }
        }
        fold_group<group, true>(cb_gmax);
        finish_reduce<ckernel::PoolType::MAX>(cb_mx);

        // bcast_col(mx) once per row into cb_mxb (an exact float32 copy)
        mx.wait_front(1);
        mxb.reserve_back(1);
        tile_regs_acquire();
        unary_bcast_init<ckernel::BroadcastType::COL>(cb_mx);
        unary_bcast<ckernel::BroadcastType::COL>(cb_mx, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mxb);
        tile_regs_release();
        mxb.push_back(1);
        mxb.wait_front(1);
        mx.pop_front(1);

        // pass 2: den = sum over the row's e tiles
        if constexpr (ecache) {
            pack_reconfig_data_format(cb_cache);
            // a tile with no live mask columns and no padding is plain exp(s - bcast_col(mx)): up to 3 such tiles per
            // DEST acquire share one copy of the row max (DST 0; the tiles in DST 1..3) -- the same SFPU sub_exp per
            // element; masked / padded tiles take load_e one at a time
            auto plain = [&](uint32_t wt) -> bool { return !(has_mask && wt < mask_tiles) && pad_tile(wt) < 0; };
            for (uint32_t wt = w0; wt < w1;) {
                if (!plain(wt)) {
                    tile_regs_acquire();
                    load_e<has_mask>(0, pad_tile(wt), wt < mask_tiles);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0, cb_cache, wt - w0);
                    tile_regs_release();
                    ++wt;
                    continue;
                }
                uint32_t n = 1;
                while (n < 3 && wt + n < w1 && plain(wt + n)) {
                    ++n;
                }
                CircularBuffer sx(cb_s);
                tile_regs_acquire();
                copy_init(cb_mxb);
                copy_tile(cb_mxb, 0, 0);
                copy_init(cb_s);
                for (uint32_t i = 0; i < n; ++i) {
                    sx.wait_front(1);
                    copy_tile(cb_s, 0, 1 + i);
                    sx.pop_front(1);
                }
                sub_exp_tile_init();
                for (uint32_t i = 0; i < n; ++i) {
                    sub_exp_tile(1 + i, 0, 1 + i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(1 + i, cb_cache, wt + i - w0);
                }
                tile_regs_release();
                wt += n;
            }
            {
                CircularBuffer tok(cb_tok);
                tok.reserve_back(1);
                tok.push_back(1);
                tok.wait_front(1);
                tok.pop_front(1);
            }
            // the same tile-order fold, up to 3 tiles per SFPU pass (add_fold adds them one after another)
            tile_regs_acquire();
            copy_init(cb_cache);
            copy_tile(cb_cache, 0, 0);
            uint32_t k = 1;
            const uint32_t n = w1 - w0;
            for (; k + 3 <= n; k += 3) {
                copy_init(cb_cache);
                copy_tile(cb_cache, k, 1);
                copy_tile(cb_cache, k + 1, 2);
                copy_tile(cb_cache, k + 2, 3);
                add_binary_tile_init();
                add_fold_tile<3>(0, 1);
            }
            for (; k < n; ++k) {
                copy_init(cb_cache);
                copy_tile(cb_cache, k, 1);
                add_binary_tile_init();
                add_fold_tile<1>(0, 1);
            }
        } else {
            tile_regs_acquire();
            for (uint32_t wt = w0; wt < w1; ++wt) {
                load_e<has_mask>(wt == w0 ? 0 : 1, pad_tile(wt), wt < mask_tiles);
                if (wt > w0) {
                    add_binary_tile_init();
                    add_fold_tile<1>(0, 1);
                }
            }
        }
        fold_group<group, false>(cb_gsum);
        finish_reduce<ckernel::PoolType::SUM>(cb_den);

        // r = 1 / bcast_col(den), made once per row as div_binary_tile makes it per tile (div_by_recip.h)
        den.wait_front(1);
        rcp.reserve_back(1);
        tile_regs_acquire();
        unary_bcast_init<ckernel::BroadcastType::COL>(cb_den);
        unary_bcast<ckernel::BroadcastType::COL>(cb_den, 0, 0);
        recip_iter2_tile_init();
        recip_iter2_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rcp);
        tile_regs_release();
        rcp.push_back(1);
        rcp.wait_front(1);
        if constexpr (split) {  // hi and lo are both bf16: one pack format for the whole pass
            pack_reconfig_data_format(cb_out);
        }

        // pass 3: p = e / bcast_col(den) (or its bf16 limbs)
        if constexpr (ecache && split && !split_lo) {
            // hi limb only, e cached: den (DST 0) and r (DST 1) loaded once per pair of tiles, the pair's e in DST 2 / 3
            // divided in place -- the same SFPU quotient and rounding per element as the one-tile path
            for (uint32_t wt = w0; wt < w1; wt += 2) {
                const uint32_t n = w1 - wt >= 2 ? 2 : 1;
                tile_regs_acquire();
                unary_bcast_init<ckernel::BroadcastType::COL>(cb_den);
                unary_bcast<ckernel::BroadcastType::COL>(cb_den, 0, 0);
                copy_init(cb_rcp);
                copy_tile(cb_rcp, 0, 1);
                copy_init(cb_cache);
                for (uint32_t i = 0; i < n; ++i) {
                    copy_tile(cb_cache, wt - w0 + i, 2 + i);
                }
                div_binary_tile_init();
                for (uint32_t i = 0; i < n; ++i) {
                    div_by_recip_hi_tile(2 + i, 0, 2 + i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {  // one tile per cb push (the cb's page count need not be even)
                    out.reserve_back(1);
                    pack_tile(2 + i, cb_out);
                    out.push_back(1);
                }
                tile_regs_release();
            }
        }
        for (uint32_t wt = w0; wt < w1 && !(ecache && split && !split_lo); ++wt) {
            out.reserve_back(1);
            tile_regs_acquire();
            if constexpr (ecache) {
                copy_init(cb_cache);
                copy_tile(cb_cache, wt - w0, 0);
            } else {
                load_e<has_mask>(0, pad_tile(wt), wt < mask_tiles);
            }
            unary_bcast_init<ckernel::BroadcastType::COL>(cb_den);
            unary_bcast<ckernel::BroadcastType::COL>(cb_den, 0, 1);
            copy_init(cb_rcp);
            copy_tile(cb_rcp, 0, 2);
            div_binary_tile_init();
            if constexpr (!split) {
                div_by_recip_tile(0, 1, 0);  // = div_binary_tile(0, 1, 0), r from DST 2
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                out.push_back(1);
            } else {
                CircularBuffer lo(cb_lo);
                if constexpr (split_lo) {
                    lo.reserve_back(1);
                }
                if constexpr (split_lo) {
                    div_by_recip_split_tile(0, 1, 0);  // DST 2 <- hi, DST 0 <- lo
                } else {
                    div_by_recip_hi_tile(0, 1, 2);  // DST 2 <- hi
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(2, cb_out);
                if constexpr (split_lo) {
                    pack_tile(0, cb_lo);
                }
                tile_regs_release();
                out.push_back(1);
                if constexpr (split_lo) {
                    lo.push_back(1);
                }
            }
        }
        rcp.pop_front(1);
        mxb.pop_front(1);
        den.pop_front(1);
        if constexpr (ecache) {  // the reader may overwrite cb_cache with the next row
            CircularBuffer row(cb_row);
            row.wait_front(1);
            row.pop_front(1);
        }
    }
    if constexpr (num_pad > 0) {
        CircularBuffer pad(cb_pad);
        pad.pop_front(num_pad);
    }
}
