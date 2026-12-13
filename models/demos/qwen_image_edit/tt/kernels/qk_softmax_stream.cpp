// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// QK^T fused into the streamed attention softmax (softmax_stream.cpp's `ecache` + hi-limb-only path): the float32
// logits s = q @ k^T of this core's row slice [w0, w1) are formed here, into the L1 row cache, instead of being
// written to DRAM by a separate QK^T program (the transformer's one-lane hi.hi LoFi exact_qk: lane_bmm.cpp) and
// read back. Each s tile is the same product that program makes: q's Kt bf16 hi tiles (cb_q) times the transposed
// bf16 hi tiles of k's column (cb_k), accumulated K tile by K tile in one float32 DEST tile at the program's math
// fidelity (this kernel runs at LoFi: its only FPU multiplies are these products; everything else is SFPU or data
// copies, which the fidelity does not touch), packed float32 (exact). From there the passes are softmax_stream.cpp's
// with every x read from the cache:
//   pass 1: x = s + bcast_row(mask) (padding <- -inf), folded into the row max, sfpu_reduce REDUCE_ROW
//   pass 2: e = exp(x - bcast_col(mx)) (padding <- 0) packed over s in the cache, then folded into the row sum
//   pass 3: p's bf16 hi limb = e * r, r = 1 / bcast_col(den) made once per row
// group > 1: the row's max / sum fold tiles are swapped over the group as softmax_stream.cpp does.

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
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/copy_dest_values.h"
#include "div_by_recip.h"
// exp21f_bias reads its constants from the programmable constant registers (exp_bias_consts_init before each use)
#define EXP_BIAS_PRGM_CONSTS
#include "sub_exp.h"
#include "add_fold.h"
#include "max_fold.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_mask = 1;   // streamed mask tiles (row 0 valid), one per masked logit tile, two passes
constexpr uint32_t cb_mx = 3;     // row max (column 0 valid)
constexpr uint32_t cb_den = 4;    // row sum (column 0 valid)
constexpr uint32_t cb_pad = 5;    // padding masks (1.0 in the padding): right, bottom, corner (those present)
constexpr uint32_t cb_cache = 6;  // the row's s tiles [w0, w1), then e in place (never pushed)
constexpr uint32_t cb_part = 7;   // group: this core's max / sum fold tile, swapped by the writer
constexpr uint32_t cb_gmax = 8;   // group: the group's max fold tiles (in group order)
constexpr uint32_t cb_gsum = 9;   // group: the group's sum fold tiles
constexpr uint32_t cb_q = 11;     // the row's q hi tiles (Kt, bf16)
constexpr uint32_t cb_k = 12;     // the head's k hi tiles of columns [w0, w1) (Kt per column, bf16)
constexpr uint32_t cb_tok = 27;   // packer -> unpacker token: the cache packs have landed
constexpr uint32_t cb_out = 16;   // p's bf16 hi limb, drained by the writer
constexpr uint32_t cb_mxb = 26;   // bcast_col(mx) of the current row (float32)
constexpr uint32_t cb_rcp = 25;   // 1 / bcast_col(den) of the current row (float32)
constexpr uint32_t cb_rout = 17;  // defer: the row's 1 / bcast_col(den) (float32), drained by the writer

inline void cache_token() {
    CircularBuffer tok(cb_tok);
    tok.reserve_back(1);
    tok.push_back(1);
    tok.wait_front(1);
    tok.pop_front(1);
}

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

// x = s + bcast_row(mask) (or s) of cached tile i into DST d (DST 2 scratch), its padding <- fill_bits
template <bool has_mask>
inline void load_x(uint32_t i, uint32_t d, int32_t pt, uint32_t fill_bits, bool masked) {
    CircularBuffer mask(cb_mask);
    if (has_mask && masked) {
        mask.wait_front(1);
        unary_bcast_init<ckernel::BroadcastType::ROW>(cb_mask);
        unary_bcast<ckernel::BroadcastType::ROW>(cb_mask, 0, 2);
    }
    copy_init(cb_cache);
    copy_tile(cb_cache, i, d);
    if (has_mask && masked) {
        add_binary_tile_init();
        add_binary_tile<ckernel::DstRoundingMode::NearestEven>(d, 2, d);
        mask.pop_front(1);
    }
    if (pt >= 0) {
        fill_padding(pt, fill_bits, d);
    }
}

// e = exp(x - bcast_col(mx)) of cached tile i into DST d (padding <- 0)
template <bool has_mask, bool exp21f, bool ebias = false>
inline void load_e(uint32_t i, uint32_t d, int32_t pt, bool masked) {
    constexpr uint32_t neg_inf_bits = 0xFF800000u;  // FillPad value of ttnn.max (-inf)
    constexpr uint32_t zero_bits = 0x00000000u;      // FillPad value of ttnn.sum (0.0)
    load_x<has_mask>(i, d, pt, neg_inf_bits, masked);
    copy_init(cb_mxb);
    copy_tile(cb_mxb, 0, 2);
    sub_exp_tile_init();
    if constexpr (ebias) {  // cb_mxb holds the bias form (DST 3: the discarded sum)
        exp_bias_consts_init();
        exp_fold_bias_tile<1>(d, 2, 3);
    } else if constexpr (exp21f) {
        sub_exp_21f_tile(d, 2, d);
    } else {
        sub_exp_tile(d, 2, d);
    }
    if (pt >= 0) {
        fill_padding(pt, zero_bits, d);
    }
}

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

// fold_group in two halves: send this core's fold tile (DST 0, regs released) ...
template <uint32_t group>
inline void fold_send() {
    CircularBuffer part(cb_part);
    part.reserve_back(1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_part);
    pack_tile(0, cb_part);
    tile_regs_release();
    part.push_back(1);
}

// ... then (regs acquired here) fold the group's tiles in group order into DST 0
template <uint32_t group, bool is_max>
inline void fold_recv(uint32_t cb_g) {
    CircularBuffer g(cb_g);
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
    constexpr uint32_t group = get_compile_time_arg_val(7);  // cores sharing each row
    constexpr uint32_t Kt = get_compile_time_arg_val(8);     // head dim tiles
    // 1: the exponentials as exp_21f (~3 float32 ulp, sub_exp_21f_tile); 0: float32-accurate (sub_exp_tile)
    constexpr bool exp21f = get_compile_time_arg_val(9) != 0;
    // 1: deferred normalisation -- the exp pass also writes bf16(e) to cb_out (P @ V takes e, its output is scaled by
    // r after), the row's r = 1 / bcast_col(den) goes to cb_rout, and there is no divide pass
    constexpr bool defer = get_compile_time_arg_val(10) != 0;
    // 1: the cache holds x = s + bcast_row(mask) (padding -inf), made once with s: the max pass folds cached tiles 3
    // per acquire with no mask / padding work, and the exp pass adds no mask (the reader streams the mask once)
    constexpr bool xcache = get_compile_time_arg_val(11) != 0;
    // 1 (defer only): each exp group's e tiles are summed in DEST and only that partial goes to the cache (one float32
    // pack per group, not per tile); the sum pass folds the partials
    constexpr bool esum = defer && get_compile_time_arg_val(12) != 0;
    // 1 (defer, group > 1): a row's sum fold tile is sent, and the group's sum folded into its 1 / den only after the
    // next row's s is formed: the sum exchange's latency hides behind that matmul work
    constexpr bool lag = defer && group > 1 && get_compile_time_arg_val(13) != 0;
    // 1 (esum + exp21f): each exp group's e and their partial sum in one SFPU pass (exp_fold_tile, bit-identical)
    constexpr bool efold = get_compile_time_arg_val(14) != 0;
    // 1 (efold): cb_mxb holds 127 - mx / ln2 and the exponentials take it as a bias (exp21f_bias: one FMA, one-sided
    // clamp); ~3 float32 ulp like exp_21f, not bit-identical to it
    constexpr bool ebias = efold && esum && exp21f && get_compile_time_arg_val(15) != 0;
    // 1: the max pass folds each 3-tile group in one SFPU pass (max_fold_tile: SFPSWAP max, running max in a register)
    constexpr bool mfold = get_compile_time_arg_val(16) != 0;
    // 1 (esum): the exp groups' partial sums accumulate in ONE cache tile (tile 0, its x already read) by packer L1
    // accumulation, so the sum pass is a single copy instead of a fold over the partials (fp32 reassociated)
    constexpr bool sacc = esum && get_compile_time_arg_val(17) != 0;
    constexpr uint32_t num_pad = (w_mod != 0) + (h_mod != 0) + (w_mod != 0 && h_mod != 0);
    constexpr uint32_t pad_bottom = w_mod != 0 ? 1 : 0;  // index of the bottom mask in cb_pad (corner: + 1)
    constexpr uint32_t neg_inf_bits = 0xFF800000u;
    // s tiles per DEST acquire (half-sync float32 DEST: 4 tiles)
    constexpr uint32_t qk_group = 4;

    CircularBuffer mx(cb_mx);
    CircularBuffer den(cb_den);
    CircularBuffer out(cb_out);
    CircularBuffer mxb(cb_mxb);
    CircularBuffer rcp(cb_rcp);
    CircularBuffer qb(cb_q);
    CircularBuffer kb(cb_k);
    const uint32_t span = w1 - w0;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_out);
    if constexpr (num_pad > 0) {
        CircularBuffer pad(cb_pad);
        pad.wait_front(num_pad);
    }

    // lag: the previous row's group sum -> den -> r (cb_rout), its fold tile already sent
    auto finish_sum = [&]() {
        fold_recv<group, false>(cb_gsum);
        finish_reduce<ckernel::PoolType::SUM>(cb_den);
        den.wait_front(1);
        CircularBuffer rout(cb_rout);
        rout.reserve_back(1);
        tile_regs_acquire();
        unary_bcast_init<ckernel::BroadcastType::COL>(cb_den);
        unary_bcast<ckernel::BroadcastType::COL>(cb_den, 0, 0);
        recip_iter2_tile_init();
        recip_iter2_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_rout);
        pack_tile(0, cb_rout);
        tile_regs_release();
        rout.push_back(1);
        den.pop_front(1);
    };
    bool pending = false;

    uint32_t head = 0xFFFFFFFFu;
    for (uint32_t r = start_row; r < start_row + num_rows; ++r) {
        const bool bottom = h_mod != 0 && r % Ht == Ht - 1;
        auto pad_tile = [&](uint32_t wt) -> int32_t {
            const bool right = w_mod != 0 && wt == Wt - 1;
            return right ? (bottom ? int32_t(pad_bottom + 1) : 0) : (bottom ? int32_t(pad_bottom) : -1);
        };
        if (r / Ht != head) {
            if (head != 0xFFFFFFFFu) {
                kb.pop_front(span * Kt);
            }
            head = r / Ht;
            kb.wait_front(span * Kt);
        }
        qb.wait_front(Kt);

        // s = q @ k^T over [w0, w1) into the cache, up to qk_group tiles per DEST acquire
        pack_reconfig_data_format(cb_cache);
        for (uint32_t i0 = 0; i0 < span;) {
            if (xcache && has_mask && w0 + i0 < mask_tiles && pad_tile(w0 + i0) < 0) {
                // masked, unpadded tiles: up to 3 per acquire (s in DST 0..n-1, each mask row bcast into DST 3)
                uint32_t n = 1;
                while (n < 3 && i0 + n < span && w0 + i0 + n < mask_tiles && pad_tile(w0 + i0 + n) < 0) {
                    ++n;
                }
                CircularBuffer mask(cb_mask);
                mask.wait_front(n);
                tile_regs_acquire();
                matmul_init(cb_q, cb_k, 1);
                for (uint32_t j = 0; j < n; ++j) {
                    for (uint32_t kt = 0; kt < Kt; ++kt) {
                        matmul_tiles(cb_q, cb_k, kt, (i0 + j) * Kt + kt, j);
                    }
                }
                for (uint32_t j = 0; j < n; ++j) {
                    unary_bcast_init<ckernel::BroadcastType::ROW>(cb_mask);
                    unary_bcast<ckernel::BroadcastType::ROW>(cb_mask, j, 3);
                    add_binary_tile_init();
                    add_binary_tile<ckernel::DstRoundingMode::NearestEven>(j, 3, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < n; ++j) {
                    pack_tile<true>(j, cb_cache, i0 + j);
                }
                tile_regs_release();
                mask.pop_front(n);
                i0 += n;
                continue;
            }
            if (xcache && ((has_mask && w0 + i0 < mask_tiles) || pad_tile(w0 + i0) >= 0)) {
                // a masked / padded tile alone: x = s + bcast_row(mask) (as load_x adds it), padding <- -inf
                tile_regs_acquire();
                matmul_init(cb_q, cb_k, 1);
                for (uint32_t kt = 0; kt < Kt; ++kt) {
                    matmul_tiles(cb_q, cb_k, kt, i0 * Kt + kt, 0);
                }
                if (has_mask && w0 + i0 < mask_tiles) {
                    CircularBuffer mask(cb_mask);
                    mask.wait_front(1);
                    unary_bcast_init<ckernel::BroadcastType::ROW>(cb_mask);
                    unary_bcast<ckernel::BroadcastType::ROW>(cb_mask, 0, 2);
                    add_binary_tile_init();
                    add_binary_tile<ckernel::DstRoundingMode::NearestEven>(0, 2, 0);
                    mask.pop_front(1);
                }
                if (pad_tile(w0 + i0) >= 0) {
                    fill_padding(pad_tile(w0 + i0), neg_inf_bits, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, cb_cache, i0);
                tile_regs_release();
                ++i0;
                continue;
            }
            uint32_t n = 1;
            while (n < qk_group && i0 + n < span &&
                   !(xcache && ((has_mask && w0 + i0 + n < mask_tiles) || pad_tile(w0 + i0 + n) >= 0))) {
                ++n;
            }
            tile_regs_acquire();
            matmul_init(cb_q, cb_k, 1);
            for (uint32_t j = 0; j < n; ++j) {
                for (uint32_t kt = 0; kt < Kt; ++kt) {
                    matmul_tiles(cb_q, cb_k, kt, (i0 + j) * Kt + kt, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile<true>(j, cb_cache, i0 + j);
            }
            tile_regs_release();
            i0 += n;
        }
        qb.pop_front(Kt);
        cache_token();
        if (lag && pending) {
            finish_sum();
            pending = false;
        }

        // pass 1: mx = max over the row's x tiles
        tile_regs_acquire();
        if constexpr (xcache) {  // x cached: tile 0, then up to 3 tiles per copy / max init
            copy_init(cb_cache);
            copy_tile(cb_cache, 0, 0);
            for (uint32_t i = 1; i < span;) {
                const uint32_t n = span - i >= 3 ? 3 : span - i;
                copy_init(cb_cache);
                for (uint32_t j = 0; j < n; ++j) {
                    copy_tile(cb_cache, i + j, 1 + j);
                }
                if constexpr (mfold) {
                    add_binary_tile_init();
                    if (n == 3) {
                        max_fold_tile<3>(0, 1);
                    } else if (n == 2) {
                        max_fold_tile<2>(0, 1);
                    } else {
                        max_fold_tile<1>(0, 1);
                    }
                } else {
                    binary_max_tile_init();
                    for (uint32_t j = 0; j < n; ++j) {
                        binary_max_tile(0, 1 + j, 0);
                    }
                }
                i += n;
            }
        } else {
            for (uint32_t wt = w0; wt < w1; ++wt) {
                load_x<has_mask>(wt - w0, wt == w0 ? 0 : 1, pad_tile(wt), neg_inf_bits, wt < mask_tiles);
                if (wt > w0) {
                    binary_max_tile_init();
                    binary_max_tile(0, 1, 0);
                }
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
        if constexpr (ebias) {
            exp_bias_prep_tile(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_mxb);
        pack_tile(0, cb_mxb);
        tile_regs_release();
        mxb.push_back(1);
        mxb.wait_front(1);
        mx.pop_front(1);

        // pass 2: e over s in the cache (plain tiles up to 3 per acquire sharing the row max in DST 0), then the sum
        pack_reconfig_data_format(cb_cache);
        uint32_t ng = 0;  // esum: the row's partial sums in the cache so far
        auto plain = [&](uint32_t wt) -> bool { return !(has_mask && !xcache && wt < mask_tiles) && pad_tile(wt) < 0; };
        for (uint32_t wt = w0; wt < w1;) {
            if (!plain(wt)) {
                tile_regs_acquire();
                load_e<has_mask, exp21f, ebias>(wt - w0, 0, pad_tile(wt), !xcache && wt < mask_tiles);
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (sacc) {
                    pack_reconfig_l1_acc(ng++ > 0 ? 1 : 0);
                    pack_tile<true>(0, cb_cache, 0);
                    pack_reconfig_l1_acc(0);
                } else {
                    pack_tile<true>(0, cb_cache, esum ? ng++ : wt - w0);
                }
                if constexpr (defer) {
                    pack_reconfig_data_format(cb_out);
                    out.reserve_back(1);
                    pack_tile(0, cb_out);
                    out.push_back(1);
                    pack_reconfig_data_format(cb_cache);
                }
                tile_regs_release();
                ++wt;
                continue;
            }
            uint32_t n = 1;
            while (n < 3 && wt + n < w1 && plain(wt + n)) {
                ++n;
            }
            tile_regs_acquire();
            copy_init(cb_mxb);
            copy_tile(cb_mxb, 0, 0);
            copy_init(cb_cache);
            for (uint32_t i = 0; i < n; ++i) {
                copy_tile(cb_cache, wt - w0 + i, 1 + i);
            }
            sub_exp_tile_init();
            if constexpr (esum && exp21f && efold) {  // e and DST 0 <- their sum in one SFPU pass
                if constexpr (ebias) {
                    exp_bias_consts_init();
                    if (n == 3) {
                        exp_fold_bias_tile<3>(1, 0, 0);
                    } else if (n == 2) {
                        exp_fold_bias_tile<2>(1, 0, 0);
                    } else {
                        exp_fold_bias_tile<1>(1, 0, 0);
                    }
                } else if (n == 3) {
                    exp_fold_tile<3>(1, 0, 0);
                } else if (n == 2) {
                    exp_fold_tile<2>(1, 0, 0);
                } else {
                    exp_fold_tile<1>(1, 0, 0);
                }
            } else {
                for (uint32_t i = 0; i < n; ++i) {
                    if constexpr (exp21f) {
                        sub_exp_21f_tile(1 + i, 0, 1 + i);
                    } else {
                        sub_exp_tile(1 + i, 0, 1 + i);
                    }
                }
                if constexpr (esum) {  // DST 0 (the row max, used) <- e[1] + ... + e[n]
                    add_binary_tile_init();
                    if (n == 3) {
                        add_fold_to_tile<2>(1, 2, 0);
                    } else if (n == 2) {
                        add_fold_to_tile<1>(1, 2, 0);
                    } else {
                        copy_dest_values_init();
                        copy_dest_values<DataFormat::Float32>(1, 0);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (sacc) {
                pack_reconfig_l1_acc(ng++ > 0 ? 1 : 0);
                pack_tile<true>(0, cb_cache, 0);
                pack_reconfig_l1_acc(0);
            } else if constexpr (esum) {
                pack_tile<true>(0, cb_cache, ng++);
            } else {
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(1 + i, cb_cache, wt + i - w0);
                }
            }
            if constexpr (defer) {
                pack_reconfig_data_format(cb_out);
                for (uint32_t i = 0; i < n; ++i) {
                    out.reserve_back(1);
                    pack_tile(1 + i, cb_out);
                    out.push_back(1);
                }
                pack_reconfig_data_format(cb_cache);
            }
            tile_regs_release();
            wt += n;
        }
        cache_token();
        // the same tile-order fold, up to 3 tiles per SFPU pass (add_fold adds them one after another)
        tile_regs_acquire();
        copy_init(cb_cache);
        copy_tile(cb_cache, 0, 0);
        const uint32_t nsum = sacc ? 1 : esum ? ng : span;  // the cached tiles the sum folds
        uint32_t k = 1;
        for (; k + 3 <= nsum; k += 3) {
            copy_init(cb_cache);
            copy_tile(cb_cache, k, 1);
            copy_tile(cb_cache, k + 1, 2);
            copy_tile(cb_cache, k + 2, 3);
            add_binary_tile_init();
            add_fold_tile<3>(0, 1);
        }
        for (; k < nsum; ++k) {
            copy_init(cb_cache);
            copy_tile(cb_cache, k, 1);
            add_binary_tile_init();
            add_fold_tile<1>(0, 1);
        }
        if constexpr (lag) {
            fold_send<group>();
            mxb.pop_front(1);
            pending = true;
            continue;
        }
        fold_group<group, false>(cb_gsum);
        finish_reduce<ckernel::PoolType::SUM>(cb_den);

        // r = 1 / bcast_col(den), made once per row as div_binary_tile makes it per tile (div_by_recip.h)
        den.wait_front(1);
        if constexpr (defer) {
            CircularBuffer rout(cb_rout);
            rout.reserve_back(1);
            tile_regs_acquire();
            unary_bcast_init<ckernel::BroadcastType::COL>(cb_den);
            unary_bcast<ckernel::BroadcastType::COL>(cb_den, 0, 0);
            recip_iter2_tile_init();
            recip_iter2_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_rout);
            pack_tile(0, cb_rout);
            tile_regs_release();
            rout.push_back(1);
            mxb.pop_front(1);
            den.pop_front(1);
            continue;
        }
        rcp.reserve_back(1);
        tile_regs_acquire();
        unary_bcast_init<ckernel::BroadcastType::COL>(cb_den);
        unary_bcast<ckernel::BroadcastType::COL>(cb_den, 0, 0);
        recip_iter2_tile_init();
        recip_iter2_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_rcp);
        pack_tile(0, cb_rcp);
        tile_regs_release();
        rcp.push_back(1);
        rcp.wait_front(1);
        pack_reconfig_data_format(cb_out);

        // pass 3: p's hi limb = e * r, r in DST 0 loaded once per group of up to 3 cached e tiles (DST 1..3)
        for (uint32_t wt = w0; wt < w1; wt += 3) {
            const uint32_t n = w1 - wt >= 3 ? 3 : w1 - wt;
            tile_regs_acquire();
            copy_init(cb_rcp);
            copy_tile(cb_rcp, 0, 0);
            copy_init(cb_cache);
            for (uint32_t i = 0; i < n; ++i) {
                copy_tile(cb_cache, wt - w0 + i, 1 + i);
            }
            mul_binary_tile_init();
            for (uint32_t i = 0; i < n; ++i) {
                mul_binary_tile(1 + i, 0, 1 + i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; ++i) {  // one tile per cb push (the cb's page count need not be even)
                out.reserve_back(1);
                pack_tile(1 + i, cb_out);
                out.push_back(1);
            }
            tile_regs_release();
        }
        rcp.pop_front(1);
        mxb.pop_front(1);
        den.pop_front(1);
        // the next row's s packs overwrite the cache: its pass 3 unpacks must be done (program order on the unpacker
        // precedes the next row's matmul unpacks, and the packer waits on math, which waits on those unpacks)
    }
    if (lag && pending) {
        finish_sum();
    }
    if (head != 0xFFFFFFFFu) {
        kb.pop_front(span * Kt);
    }
    if constexpr (num_pad > 0) {
        CircularBuffer pad(cb_pad);
        pad.pop_front(num_pad);
    }
}
