# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The transformer attention's explicit float32 softmax as one C++ Metalium kernel (ttnn.generic_op).

Replaces the chain s + mask, max, subtract, exp, sum, divide (_stubs/attention.py SOFTMAX_FN): one read of
the logits and one write of the probabilities instead of six ops over [B, H, Sq, Sk] float32. Each core takes
whole tile rows (Wt = ceil(Sk / 32) tiles) and keeps a row in L1 while it runs the five steps over it.

Bit-identical: kernels/softmax_rows.cpp makes, per step, the LLK calls of the stock program this fork picks
for these float32 operands, with its configuration: binary_ng's SFPU path (both operands float32) with the LLK
broadcast (unary_bcast<ROW> for the [B, 1, 1, Sk] mask, unary_bcast<COL> for the row max / sum) and
add / sub_binary_tile<NearestEven>, div_binary_tile; the accurate float32 reduce W (fast_and_approximate_mode
off, fp32 DEST: copy + binary_max_tile / add_binary_tile fold over the row's tiles, sfpu_reduce REDUCE_ROW,
REDUCE_ROW packer edge mask); the unary exp_tile<false>. Every buffer the compute kernel unpacks is
UnpackToDestFp32 (as those programs set their inputs), DEST is float32 and math_approx_mode is off, so no
operand is narrowed to tf32 and the intermediates the stock chain stores as float32 tensors stay float32 in
DEST or L1. Implicit tile padding (Sq or Sk not a multiple of 32) is handled as stock does: ttnn.max / ttnn.sum
fill their input's padding in place (FillPad -inf / 0 on a view of the same buffer) before reducing, so the
subtract sees -inf and the divide 0 there; the kernel applies the same exact select (fill_pad's masks,
fill_tile_bitcast + where_tile) to x's and e's border tiles, so p's padding matches too.
"""
from __future__ import annotations

import os

import ttnn

# the kernels live next to this module; the stock writer is found under TT_METAL_HOME
_KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
_TT_METAL = os.environ.get("TT_METAL_HOME", "")
# L1 bytes per core the circular buffers may take (each core keeps a whole float32 row, and the mask row, in L1)
_CB_L1_BYTES = 1280 * 1024
# and the streamed kernel's buffers (a few tiles: fits beside the L1 tensors live during the attention)
STREAM_CB_L1_BYTES = 256 * 1024
# and the L1 the streamed kernel may keep of each row (its first tiles), read from DRAM once instead of three times
STREAM_ROW_CACHE_BYTES = 384 * 1024
# the trailing mask columns the caller knows are 0 (the denoise joint attention's image keys: its mask is 1 there), so
# the streamed kernel skips the mask add on those tiles (x + 0.0 = x); set by the pipeline, 0 = none known
MASK_ZERO_TAIL_COLS = 0
# the streamed kernel splits each row over a group of up to this many cores (its partial max / sum swapped over the
# NOC) when that spreads the rows more evenly over the grid or lets a core's slice of the row fit its L1 cache
# (STREAM_ROW_CACHE_BYTES: then the row is read from DRAM once and e is kept, not recomputed, for the divide)
STREAM_MAX_GROUP = 8
# a swap's cost in streamed tiles, and the cost factor of a slice the cache does not hold whole (two more DRAM
# reads of most of it and e recomputed): the group size is picked by rounds * (tiles per core * factor + swap)
_SWAP_TILES = 2
_UNCACHED_FACTOR = 1.5


def _stream_groups(rows, units, batch, cores, cache_tiles):
    """(group, rows per group): the row split over `group` cores whose busiest core costs least (units: batches
    per row, the split's granule; cache_tiles: the row cache's capacity)"""
    best = None
    for g in range(1, min(STREAM_MAX_GROUP, units) + 1):
        n = cores // g
        if n == 0:
            break
        per = -(-rows // n)
        span = -(-units // g) * batch
        cost = per * (span * (1.0 if span <= cache_tiles else _UNCACHED_FACTOR) + (_SWAP_TILES if g > 1 else 0))
        if best is None or cost < best[0]:
            best = (cost, g, per)
    return best[1], best[2]


# the fused QK^T + softmax's cost of a column unit holding masked logit tiles (each formed alone in stage 0, its mask read
# and added) relative to a plain one: a row group's columns are split so its cores' costs, not unit counts, even out
# (1.0: the even unit split)
QK_MASK_UNIT_COST = 1.5


def _qk_parts(units, group, masked_units):
    """[(u0, u1)] per group member: contiguous column-unit ranges whose costs (QK_MASK_UNIT_COST per masked unit, the
    leading masked_units, 1 per other) are as even as whole units allow, none wider than the even split's widest
    (the even unit split when nothing is masked)."""
    if QK_MASK_UNIT_COST == 1.0 or masked_units <= 0:
        return [(i * units // group, (i + 1) * units // group) for i in range(group)]
    cost = [QK_MASK_UNIT_COST if u < masked_units else 1.0 for u in range(units)]
    total = sum(cost)
    cap = -(-units // group)  # no core wider than the even split's widest (its buffers keep their size)
    bounds, acc, u = [0], 0.0, 0
    for i in range(1, group):
        target = total * i / group
        while u < units - (group - i) and acc + cost[u] / 2 < target and u - bounds[-1] < cap:
            acc += cost[u]
            u += 1
        u = max(u, units - (group - i) * cap)  # the members left can take the rest
        acc = sum(cost[:u])
        bounds.append(u)
    bounds.append(units)
    return [(bounds[i], bounds[i + 1]) for i in range(group)]


# L1 bytes per core the fused QK^T + softmax's circular buffers may take (the head's resident k slice + the row cache)
QK_CB_L1_BYTES = 900 * 1024
# the fused QK^T + softmax's cores per row at least (its k slice / row cache split over more cores; 0: as picked)
QK_MIN_GROUP = 0
# its exponentials as exp_21f (~3 float32 ulp, half the SFPU work) instead of float32-accurate (False)
QK_EXP_21F = False
# deferred normalisation: it writes bf16(e) (not e / den) and the rows' 1 / den as an [N, H, Sq, 1] float32 tensor r,
# and the caller scales its P @ V output by r (False: it writes the bf16 hi limb of p = e / den)
QK_DEFER_NORM = False
# the deferred writer's cb 16 (bf16 e) pages: > 2 lets it write e up to QK_OUT_PAGES / 2 tiles per flush (2: one tile per flush)
QK_OUT_PAGES = 2
# its row cache holds x = s + mask (padding -inf), made once with s: one mask add per tile, not two, and a max pass with
# no per-tile mask / padding work (False: s cached, the mask added in both passes)
QK_XCACHE = False
# deferred: each exp group's e summed in DEST, one float32 partial cached per group (not each e); the sum folds those
QK_ESUM = False
# deferred, rows over > 1 core: a row's group sum is folded (and its 1 / den made) after the next row's s is formed, so
# the sum exchange's latency hides behind that work
QK_SUM_LAG = False
# with QK_ESUM + QK_EXP_21F: each exp group's e and partial sum in one SFPU pass (exp_fold_tile)
QK_EXP_FOLD = False
# with QK_EXP_FOLD: the exponentials in bias form (b = 127 - mx / ln2 per row: one FMA, one-sided clamp; ~3 fp32 ulp)
QK_EXP_BIAS = False
# its max pass folds each 3-tile group in one SFPU pass (max_fold_tile)
QK_MAX_FOLD = False
# with QK_ESUM: the exp groups' partial sums accumulate in one cached tile by packer L1 accumulation (no fold over them)
QK_SUM_ACC = False
# deferred: the dtype e (P) is written in (cb 16 packs to it; ttnn.bfloat8_b halves the P bytes the multicast P @ V
# reads back from DRAM)
QK_E_DTYPE = ttnn.bfloat16


def fused_qk_softmax_rows(qh, kh, mask_add, split_mem):
    """QK^T fused into the streamed softmax's hi-limb path: qh [N, H, Sq, D], kh [N, H, Sk, D] bf16 TILE (q's and k's
    bf16 hi limbs), mask_add as fused_softmax_rows -> (p, (hi, hi)) as fused_softmax_rows(s, mask_add, ..., split_mem,
    hi_only=True) makes them (and r: see QK_DEFER_NORM, else None) for s = qh @ kh^T formed as the one-lane hi.hi LoFi exact_qk program forms it (one float32
    DEST accumulation over the D tiles): the logits never reach DRAM (kernels/qk_softmax_stream.cpp). p is allocated,
    not written. None when the rows do not take that path (the caller runs QK^T + fused_softmax_rows)."""
    N, H, Sq, D = (int(d) for d in qh.shape)
    Sk = int(kh.shape[-2])
    if qh.dtype != ttnn.bfloat16 or kh.dtype != ttnn.bfloat16 or qh.layout != ttnn.TILE_LAYOUT:
        return None
    if kh.layout != ttnn.TILE_LAYOUT or qh.is_sharded() or kh.is_sharded():
        return None
    if len(kh.shape) != 4 or int(kh.shape[0]) != N or int(kh.shape[1]) != H or D % 32 or int(kh.shape[-1]) != D:
        return None
    Kt = D // 32
    Wt, Ht = -(-Sk // 32), -(-Sq // 32)
    has_mask = mask_add is not None
    mask_batches = 1
    if has_mask:
        m = tuple(int(d) for d in mask_add.shape)
        if len(m) != 4 or m[1] != 1 or m[2] != 1 or m[3] != Sk or m[0] not in (1, N):
            return None
        if mask_add.dtype != ttnn.float32 or mask_add.layout != ttnn.TILE_LAYOUT:
            return None
        mask_batches = m[0]
    page, bpage = 4096, 2048
    e_dtype = QK_E_DTYPE if QK_DEFER_NORM else ttnn.bfloat16
    epage = 1088 if e_dtype == ttnn.bfloat8_b else bpage
    batch = next(b for b in (4, 3, 2, 1) if Wt % b == 0)
    w_mod, h_mod = Sk % 32, Sq % 32
    num_pad = (w_mod != 0) + (h_mod != 0) + (w_mod != 0 and h_mod != 0)
    # only rows fused_softmax_rows streams (the rows whose P it writes as the hi limb alone): a row it keeps in L1
    # gets both limbs there, and its caller's P @ V reads them
    whole = Wt + 5 + 2 + (Wt if has_mask else 0) + num_pad
    if whole * page <= _CB_L1_BYTES:
        return None
    device = qh.device()
    grid = device.compute_with_storage_grid_size()
    cores_n = grid.x * grid.y
    rows = N * H * Ht
    units = Wt // batch
    group, rows_per_group = _stream_groups(rows, units, batch, cores_n, STREAM_ROW_CACHE_BYTES // page // batch * batch)
    if QK_MIN_GROUP > group and QK_MIN_GROUP <= units:
        group = QK_MIN_GROUP
        rows_per_group = -(-rows // (cores_n // group))
    mask_tiles = Wt
    if has_mask and 0 < MASK_ZERO_TAIL_COLS < Sk:
        live = -(-(Sk - MASK_ZERO_TAIL_COLS) // 32)
        mask_tiles = min(Wt, -(-live // batch) * batch)
    masked_units = mask_tiles // batch if has_mask and mask_tiles < Wt else 0
    pages = None
    while group <= min(STREAM_MAX_GROUP, units):
        parts = _qk_parts(units, group, masked_units)
        span = max(u1 - u0 for u0, u1 in parts) * batch  # the widest core's tiles of a row
        fp = [(3, 1), (4, 1), (25, 1), (26, 1), (27, 1), (6, span)]
        if has_mask:
            fp.append((1, 2 * batch))
        if num_pad:
            fp.append((5, num_pad))
        if group > 1:
            fp += [(7, 2), (8, group), (9, group)]
        if QK_DEFER_NORM:
            fp.append((17, 2))  # the rows' 1 / den tiles for the writer
        bf = [(11, 2 * Kt), (12, span * Kt)]
        if (
            span * page <= STREAM_ROW_CACHE_BYTES
            and sum(n for _, n in fp) * page + sum(n for _, n in bf) * bpage + QK_OUT_PAGES * epage <= QK_CB_L1_BYTES
        ):
            pages = (fp, bf)
            break
        group += 1
        rows_per_group = -(-rows // (cores_n // group))
    if pages is None:
        return None
    fp, bf = pages
    if group * -(-rows // rows_per_group) > cores_n:
        return None

    s_shape = ttnn.Shape([N, H, Sq, Sk])
    out = ttnn.allocate_tensor_on_device(s_shape, ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    hi = ttnn.allocate_tensor_on_device(s_shape, e_dtype, ttnn.TILE_LAYOUT, device, split_mem)
    defer = bool(QK_DEFER_NORM)
    rt = None
    if defer:
        rt = ttnn.allocate_tensor_on_device(
            ttnn.Shape([N, H, Sq, 1]), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
    logical = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
    plan = []
    r0 = g0 = 0
    while r0 < rows:
        n = min(rows_per_group, rows - r0)
        members = logical[g0 : g0 + group]
        for i, c in enumerate(members):
            plan.append((c, r0, n, parts[i][0] * batch, parts[i][1] * batch, i, members))
        r0 += n
        g0 += group
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(p_[0], p_[0]) for p_ in plan])

    def _cb(i, n, dtype, pg):
        return ttnn.CBDescriptor(
            total_size=n * pg,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=pg)],
        )

    cbs = [_cb(i, n, ttnn.float32, page) for i, n in fp] + [_cb(i, n, ttnn.bfloat16, bpage) for i, n in bf]
    cbs.append(_cb(16, QK_OUT_PAGES, e_dtype, epage))
    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    mask_addr = mask_add.buffer_address() if has_mask else 0
    for c, start, per, w0, w1, gi, members in plan:
        x, y = c.x, c.y
        rd_rt[x][y] = [qh.buffer_address(), kh.buffer_address(), mask_addr, per, start, mask_tiles, w0, w1]
        noc = []
        for m_ in members:
            v = device.worker_core_from_logical_core(m_)
            noc += [v.x, v.y]
        wr_rt[x][y] = [hi.buffer_address(), (rt if defer else hi).buffer_address(), per, start, w0, w1, gi] + noc
        cp_rt[x][y] = [per, start, mask_tiles, w0, w1]
    reader_ct = [Wt, Ht, H, mask_batches, int(has_mask), w_mod, h_mod, batch, Kt, 1 if QK_XCACHE else 2]
    for t in (qh, kh, mask_add if has_mask else qh):
        reader_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    compute_ct = [
        Wt,
        Ht,
        H,
        mask_batches,
        int(has_mask),
        w_mod,
        h_mod,
        group,
        Kt,
        int(QK_EXP_21F),
        int(defer),
        int(QK_XCACHE),
        int(QK_ESUM),
        int(QK_SUM_LAG),
        int(QK_EXP_FOLD),
        int(QK_EXP_BIAS),
        int(QK_MAX_FOLD),
        int(QK_SUM_ACC),
    ]
    cfg = ttnn.ComputeConfigDescriptor()
    # LoFi: the logit products at the fidelity of the QK^T program they replace (the softmax steps are SFPU / copies)
    cfg.math_fidelity = ttnn.MathFidelity.LoFi
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * 32
    for i in (1, 3, 4, 5, 6, 7, 8, 9, 25, 26):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "reader_qk_softmax_stream.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=reader_ct,
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "writer_qk_softmax_stream.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Wt, group, 0, 1]
            + list(ttnn.TensorAccessorArgs(hi).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(rt).get_compile_time_args())
            + [QK_OUT_PAGES],
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        if defer
        else ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "writer_softmax_stream.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Wt, 2, group, 0, 1]
            + list(ttnn.TensorAccessorArgs(hi).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(hi).get_compile_time_args()),
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "qk_softmax_stream.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=compute_ct,
            runtime_args=cp_rt,
            config=cfg,
        ),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(2)] if group > 1 else []
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    ttnn.generic_op([qh, kh] + ([mask_add] if has_mask else []) + [hi] + ([rt] if defer else []), prog)
    return out, (hi, hi), rt


def fused_softmax_rows(s, mask_add, mem, split_mem=None, hi_only=False):
    """s [N, H, Sq, Sk] float32 TILE (interleaved), mask_add [N or 1, 1, 1, Sk] float32 TILE or None
    -> softmax(s + mask_add, dim=-1) float32 TILE in `mem`, bit-identical to the ttnn op chain (padding too).
    split_mem: -> (p, (hi, lo)) with p's bf16 limbs in split_mem, made as limb_split.fused_split_bf16 makes them,
    and p itself allocated but NOT written -- for a caller whose only use of p is that split. None when a row does
    not fit one core's L1 (the caller runs the op chain).
    hi_only (with split_mem; streamed rows only, else ignored): the lo limb is neither computed into a tensor nor
    written -> (p, (hi, hi)): for a consumer that reads only the hi limb (the a_lo-free P @ V)."""
    N, H, Sq, Sk = (int(d) for d in s.shape)
    assert s.dtype == ttnn.float32 and s.layout == ttnn.TILE_LAYOUT, "float32 TILE logits"
    Wt, Ht = int(s.padded_shape[-1]) // 32, int(s.padded_shape[-2]) // 32
    assert Wt == -(-Sk // 32) and Ht == -(-Sq // 32), "only implicit tile padding"
    has_mask = mask_add is not None
    mask_batches = 1
    if has_mask:
        m = tuple(int(d) for d in mask_add.shape)
        assert len(m) == 4 and m[1] == 1 and m[2] == 1 and m[3] == Sk and m[0] in (1, N), m
        assert mask_add.dtype == ttnn.float32 and mask_add.layout == ttnn.TILE_LAYOUT
        mask_batches = m[0]
    batch = next(b for b in (4, 2, 1) if Wt % b == 0)  # logit tiles per reader barrier
    split = split_mem is not None
    page = 4096  # one float32 tile
    pages = [
        (2, Wt),
        (3, 1),
        (4, 1),
        (25, 1),
        (26, 1),
        (27, 1),
    ]  # s -> x / e row (the reader fills it), max, sum, 1 / sum, bcast max, token
    pages += [(17, 2)] if split else [(16, 4)]  # split: lo (hi on 16, both bf16 below); else out (two pairs)
    if has_mask:
        pages.append((1, Wt))  # the current batch's mask row
    w_mod, h_mod = Sk % 32, Sq % 32
    num_pad = (w_mod != 0) + (h_mod != 0) + (w_mod != 0 and h_mod != 0)
    if num_pad:
        pages.append((5, num_pad))  # padding masks: right, bottom, corner (those present)
    stream = sum(n for _, n in pages) * page > _CB_L1_BYTES
    cached = 0
    if stream:
        # a row (and the mask row) longer than one core's L1 holds (e.g. Sk = 9696 at 1024 x 1024: 303 tiles):
        # kernels/softmax_stream.cpp streams the row three times through 2 * batch tile buffers (the mask too, its
        # broadcast row only) and recomputes x / e per pass, with the same LLK calls (bit-identical)
        batch = next(b for b in (4, 3, 2, 1) if Wt % b == 0)
        pages = [(2, 2 * batch), (3, 1), (4, 1), (25, 1), (26, 1)] + ([(17, 2)] if split else [(16, 2)])
        if has_mask:
            pages.append((1, 2 * batch))
        if num_pad:
            pages.append((5, num_pad))
        if sum(n for _, n in pages) * page > STREAM_CB_L1_BYTES:
            return None
        grid0 = s.device().compute_with_storage_grid_size()
        group, rows_per_group = _stream_groups(
            N * H * Ht, Wt // batch, batch, grid0.x * grid0.y, STREAM_ROW_CACHE_BYTES // page // batch * batch
        )
        span = -(-(Wt // batch) // group) * batch  # the widest core's tiles of a row
        if group > 1:
            pages += [(7, 2), (8, group), (9, group)]  # fold tile out, the group's max / sum fold tiles in
        cached = min(span, STREAM_ROW_CACHE_BYTES // page) // batch * batch
        if cached:
            pages.append((6, cached))
        # the whole slice cached: pass 2 keeps e there (softmax_stream.cpp's ecache), pass 3 divides it in place
        ecache = cached >= span
        if ecache:
            pages += [(10, 1), (27, 1)]  # row token (reader -> compute), pack -> unpack token
    mask_tiles = Wt
    if stream and has_mask and 0 < MASK_ZERO_TAIL_COLS < Sk:
        live = -(-(Sk - MASK_ZERO_TAIL_COLS) // 32)  # tiles holding any column the mask may make non-zero
        mask_tiles = min(Wt, -(-live // batch) * batch)

    hi_only = bool(hi_only and split and stream)
    out = ttnn.allocate_tensor_on_device(s.shape, ttnn.float32, ttnn.TILE_LAYOUT, s.device(), mem)
    if split:
        hi = ttnn.allocate_tensor_on_device(s.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, s.device(), split_mem)
        lo = (
            hi
            if hi_only
            else ttnn.allocate_tensor_on_device(s.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, s.device(), split_mem)
        )
    device = s.device()
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    if stream:
        # groups of `group` consecutive cores (row-major), each group the tile rows [r0, r0 + n), each core of a
        # group the row's batches [w0, w1)
        units = Wt // batch
        logical = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
        plan = []  # (core, start row, rows, w0, w1, index in group, the group's cores)
        r0 = 0
        g0 = 0
        while r0 < N * H * Ht:
            n = min(rows_per_group, N * H * Ht - r0)
            members = logical[g0 : g0 + group]
            for i, c in enumerate(members):
                w0 = (i * units // group) * batch
                w1 = ((i + 1) * units // group) * batch
                plan.append((c, r0, n, w0, w1, i, members))
            r0 += n
            g0 += group
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(p_[0], p_[0]) for p_ in plan])
    else:
        _, cores, group1, group2, per1, per2 = ttnn.split_work_to_cores(all_cores, N * H * Ht)
    cbs = [
        ttnn.CBDescriptor(
            total_size=n * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=page)],
        )
        for i, n in pages
    ]
    if split:  # bf16 hi, lo (made in DEST: no scratch CBs)
        bf = {16: 2, 17: 2}
        cbs = [c for c, (i, _) in zip(cbs, pages) if i not in bf] + [
            ttnn.CBDescriptor(
                total_size=n * 2048,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)],
            )
            for i, n in bf.items()
        ]
    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    mask_addr = mask_add.buffer_address() if has_mask else 0
    if stream:
        dst0, dst1 = (hi, lo) if split else (out, out)
        for c, start, per, w0, w1, gi, members in plan:
            x, y = c.x, c.y
            rd_rt[x][y] = [s.buffer_address(), mask_addr, per, start, cached, mask_tiles, w0, w1, int(ecache)]
            noc = []
            for m_ in members:
                v = device.worker_core_from_logical_core(m_)
                noc += [v.x, v.y]
            wr_rt[x][y] = [dst0.buffer_address(), dst1.buffer_address(), per, start, w0, w1, gi] + noc
            cp_rt[x][y] = [per, start, mask_tiles, w0, w1]
    else:
        start = 0
        for grp, per in ((group1, per1), (group2, per2)):
            for r in grp.ranges():
                for x in range(r.start.x, r.end.x + 1):
                    for y in range(r.start.y, r.end.y + 1):
                        rd_rt[x][y] = [s.buffer_address(), mask_addr, per, start]
                        wr_rt[x][y] = (
                            [hi.buffer_address(), lo.buffer_address(), per * Wt, start * Wt, 0]
                            if split
                            else [out.buffer_address(), per * Wt, start * Wt]
                        )
                        cp_rt[x][y] = [per, start]
                        start += per
    shape_ct = [Wt, Ht, H, mask_batches, int(has_mask), w_mod, h_mod]
    reader_ct = shape_ct + [batch] + list(ttnn.TensorAccessorArgs(s).get_compile_time_args())
    split_ct = 2 if hi_only else int(split)  # 2: hi limb only
    shape_ct = shape_ct + [split_ct] + ([group, int(ecache)] if stream else [])
    reader_ct += list(ttnn.TensorAccessorArgs(mask_add if has_mask else s).get_compile_time_args())
    # as binary_ng / unary / the accurate fp32 reduce: float32 inputs unpacked to DEST, float32 DEST, precise SFPU
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * 32
    for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 25, 26):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "reader_softmax_stream.cpp" if stream else "reader_softmax_rows.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=reader_ct,
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "writer_softmax_stream.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Wt, split_ct, group, 0, 1]
            + list(ttnn.TensorAccessorArgs(dst0).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(dst1).get_compile_time_args()),
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        if stream
        else ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "writer_two_outputs.cpp")
            if split
            else os.path.join(
                _TT_METAL,
                "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp",
            ),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=(
                list(ttnn.TensorAccessorArgs(hi).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(lo).get_compile_time_args())
                if split
                else [16] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
            ),
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "softmax_stream.cpp" if stream else "softmax_rows.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=shape_ct,
            runtime_args=cp_rt,
            config=cfg,
        ),
    ]
    sems = (
        [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(2)]
        if stream and group > 1
        else []
    )
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    if split:
        ttnn.generic_op([s] + ([mask_add] if has_mask else []) + ([hi] if hi_only else [hi, lo]), prog)
        return out, (hi, lo)
    return ttnn.generic_op([s] + ([mask_add] if has_mask else []) + [out], prog)
