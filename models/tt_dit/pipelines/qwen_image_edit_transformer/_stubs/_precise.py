# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Precise mode for the transformer ports (off by default: the graduated numerics stay as they were).

Why: a denoising run feeds every step's output into the next. Over 50 true-CFG steps (scale 4.0) the
per-forward error of the graduated ports (CFG noise PCC 0.99994, ~1% relative) drifts some samples'
trajectories apart (measured: final image PCC down to 0.52 while every stage passed per forward).
Two measured Wormhole floors drive it:
  * matmul inputs are rounded to bf16 before every projection (2^-9 relative per element);
  * a tile matmul accumulates its 32-term dot products at ~2^-12 of the largest term, whatever the
    input splitting. The joint-attention logits reach ~4e4, so QK^T carries absolute errors of whole
    units into a near-argmax softmax.
Precise mode carries matmul inputs as bf16 hi + lo (exact products against bf16 weights). For QK^T it
also splits K into 8 lanes (<= 4 nonzeros per 32-group, 8 apart: exact accumulation, measured 1.2e-6)
and takes the median of 3 rotated lane partitions (a rare power-of-two tile glitch is outvoted).
"""

from __future__ import annotations

import ttnn

ENABLED = False  # the pipeline switches this on; the per-component PCC tests keep the graduated path
EXACT_QK = True  # within precise mode: exact-lane QK^T (else the dense 3-term split)
EXACT_LANES = 8
PATTERNS = ("strided", "rot1", "rot3")
_MASKS = {}


def precise_config():
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )


def split_bf16(x):
    x32 = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
    from models.demos.qwen_image_edit_text_encoder._stubs import attention as _te

    if _te.SPLIT_LIMBS is not None:  # the text encoder's one-pass limb split when the pipeline hooks it in
        parts = _te.SPLIT_LIMBS(x32, 2)
        if parts is not None:
            return tuple(parts)
    hi = ttnn.typecast(x32, ttnn.bfloat16)
    lo = ttnn.typecast(ttnn.subtract(x32, ttnn.typecast(hi, ttnn.float32)), ttnn.bfloat16)
    return hi, lo


# Voted linears: a dense tile matmul occasionally returns one output off by an exact power of two
# (measured on a 3072 -> 12288 FF projection, hi+lo inputs: 13 of 25.2M outputs off by 1, 2 or 4 while the
# median error is 4.5e-4; those 13 carry ~9x the squared error of all the others). The glitch depends on
# the tile's contents, so each linear is also computed on two dithered inputs x + d (d: one nonzero per
# 32-wide K group, so every tile's contents change) with the dither's exact contribution d @ w removed,
# and the output is the elementwise median of the three estimates. No extra weight copy is needed.
# Off: on Qwen-Image-Edit (50 steps, 4 seeds) it removed the glitches but moved the final latents by
# < 1e-5 PCC (0.999911 -> 0.999915 worst sample) at 3x the linear cost.
VOTE = False
# (position within each 32-group of K, value): bf16-exact and small next to the O(1) activations that
# enter these linears (normalised / modulated streams), so the hi + lo split keeps its precision
_DITHERS = ((0, 0.0625), (16, -0.09375))
_DITHER_CACHE = {}


def _dense(x, w):
    cfg = precise_config()
    hi, lo = split_bf16(x)
    return ttnn.add(
        ttnn.linear(hi, w, compute_kernel_config=cfg, dtype=ttnn.float32),
        ttnn.linear(lo, w, compute_kernel_config=cfg, dtype=ttnn.float32),
    )


def _dithers(w, k):
    """[(d [1, k] fp32, d @ w [1, n] fp32)] for a weight; d @ w has one term per 32-group: exact."""
    key = (id(w), k)
    if key not in _DITHER_CACHE:
        dev = w.device()
        out = []
        for pos, val in _DITHERS:
            vals = [val if i % 32 == pos else 0.0 for i in range(k)]
            d = ttnn.Tensor(vals, [1, k], ttnn.float32, ttnn.TILE_LAYOUT, dev)
            c = ttnn.linear(
                ttnn.typecast(d, ttnn.bfloat16), w, compute_kernel_config=precise_config(), dtype=ttnn.float32
            )
            out.append((d, c))
        _DITHER_CACHE[key] = (w, out)  # keep w referenced so its id stays unique
    return _DITHER_CACHE[key][1]


# exact-lane products for the linears: True = the text-encoder ports' split_linear (8 lanes x 2 limbs x
# 3 rotated partitions, 48 matmuls per linear), "guarded" = one partition checked against the dense
# product (18 matmuls), False = the dense 2-term product. EXACT_PV: the same for P @ V.
EXACT_LINEAR = False
EXACT_PV = False


def _guarded_exact(x, w):
    """One exact-lane partition (8 lanes x hi / lo: 16 matmuls, float32-exact accumulation) instead of the
    median of three (48): an exact-lane output that disagrees with the dense product by more than the
    dense floor allows is a (rare, power-of-two) glitch and takes the dense value instead."""
    from models.demos.qwen_image_edit_text_encoder._stubs.attention import _lanes

    cfg = precise_config()
    hi, lo = split_bf16(x)
    dense = None
    ex = None
    for part in (hi, lo):
        d = ttnn.linear(part, w, compute_kernel_config=cfg, dtype=ttnn.float32)
        dense = d if dense is None else ttnn.add(dense, d)
        for lane in _lanes(part, "strided"):
            t = ttnn.linear(lane, w, compute_kernel_config=cfg, dtype=ttnn.float32)
            ex = t if ex is None else ttnn.add(ex, t)
    tol = ttnn.add(ttnn.multiply(ttnn.abs(dense), 4e-3), 4e-3)
    return ttnn.where(ttnn.le(ttnn.abs(ttnn.subtract(ex, dense)), tol), ex, dense)


# Row budget of one exact-lane linear. The exact path keeps 8 lane copies of x, 3 float32 partition
# estimates and a running sum alive at once: at B=32 x 512 tokens a 1536 -> 3072 projection is ~1.4 GB
# of transients per chip on top of the resident weights (measured: DRAM OOM in the FF out projection).
# Rows are independent and the exact-lane sum is exact whatever the matmul blocking, so running row
# chunks and concatenating computes the same per-row products as one call.
EXACT_ROW_CHUNK = 4096
TILE = 32  # a tiled tensor cannot be sliced off a tile boundary, so a row cut lands on one


def row_cuts(shape, chunk=None, dim=None):
    """(axis, rows per chunk) that `_row_chunked` cuts a tensor of this shape into, or None when it runs it
    in one piece. Separate from the loop so a caller -- or a test -- can see the cut without a device.

    dim: the axis to cut, when the caller needs a particular one. Attention wants the TOKEN dim however many
    samples it has (its scores are [samples, tokens, tokens]: cutting the batch leaves each sample's whole
    matrix), while a linear is happy with whole samples, which is what the default picks."""
    chunk = chunk or EXACT_ROW_CHUNK
    shape = list(shape)
    rows = 1
    for s in shape[:-1]:
        rows *= s
    if rows <= chunk:
        return None
    # split the batch when there is one (whole samples), else the token dim in tile-aligned pieces
    if dim is None:
        ax = 0 if len(shape) >= 3 and shape[0] > 1 else len(shape) - 2
    else:
        ax = dim % len(shape)
    per = rows // shape[ax]  # rows per index of `ax`
    step = max(1, chunk // per)
    if ax == len(shape) - 2:
        step = max(TILE, step // TILE * TILE)
    return ax, step


def _row_chunked(fn, x, chunk=None, dim=None):
    """fn(x) over row chunks of x (chunk rows, default EXACT_ROW_CHUNK), concatenated (fn may return a list of
    outputs: each concatenated). `dim`: see row_cuts."""
    cut = row_cuts(x.shape, chunk, dim)
    if cut is None:
        return fn(x)
    ax, step = cut
    shape = list(x.shape)
    outs = []
    for s0 in range(0, shape[ax], step):
        lo = [0] * len(shape)
        hi = list(shape)
        lo[ax], hi[ax] = s0, min(shape[ax], s0 + step)
        outs.append(fn(ttnn.slice(x, lo, hi)))
    if isinstance(outs[0], (list, tuple)):
        ys = [ttnn.concat([o[i] for o in outs], dim=ax) for i in range(len(outs[0]))]
        for o in outs:
            for t in o:
                ttnn.deallocate(t)
        return ys
    y = ttnn.concat(outs, dim=ax)
    for o in outs:
        ttnn.deallocate(o)
    return y


# Output bytes up to which an exact linear on weight-side lanes runs its rows unchunked (its float32 partials stay
# small; the denoiser's FF up at 16384 x 1536 ran the eager e2e out of DRAM unchunked), and the output bytes per
# chunk when it does not fit.
WHOLE_ROWS_BYTES = 80 * 1024 * 1024
CHUNK_ROWS_BYTES = 48 * 1024 * 1024


# Query rows per attention score chunk rounded down to a multiple of this (TILE: no extra rounding). The denoise
# stage sets 32 x grid rows, so the chunk's M tiles split evenly over the grid's rows in the QK^T products.
SCORE_ROW_ALIGN = TILE
# Row-chunked joint attention: the keys' side of the exact QK^T formed once and reused by every query-row chunk
# (the text encoder's B_SIDE_CACHE) instead of once per chunk.
B_SIDE_REUSE = False
# The joint attention's softmax exp(s - max) as the subtract's post-activation (one pass over the scores, not two).
SOFTMAX_FUSED_EXP = False
# With it: that exp in the SFPU's fast approximate mode (the eltwise op's fidelity knob).
SOFTMAX_EXP_APPROX = False
# The softmax's division moved past P @ V: (e @ v) / rowsum(e), a [.., Sq, D] pass instead of a score-sized one.
SOFTMAX_DEFER_DIV = False


def score_rows(keys):
    """Rows per chunk for an attention whose scores are `keys` float32 columns wide: as many as fill
    CHUNK_ROWS_BYTES of them. Counted over every leading dim, the way row_cuts counts rows, so a chunk holds
    that many bytes of scores whatever the (sample, head) entry count is. Both attentions that build their
    scores explicitly -- the denoiser's joint attention and the VAE mid block's -- spend the budget here."""
    return max(TILE, CHUNK_ROWS_BYTES // max(1, keys * 4))


def _weight_lane_chunk(x, ws):
    """Rows per chunk for an exact linear whose lanes go on these weights' rows (the text encoder's weight-lane
    rule, sum(N) <= rows / 2: no input-sized lane copies): all of them when its float32 output fits WHOLE_ROWS_BYTES,
    else as many as fill CHUNK_ROWS_BYTES. None when the rule does not hold (the default EXACT_ROW_CHUNK then)."""
    from models.demos.qwen_image_edit_text_encoder._stubs import attention as _te

    rows = 1
    for d in list(x.padded_shape)[:-1]:
        rows *= d
    n = sum(w.shape[-1] for w in ws)
    if not _te.WEIGHT_LANES or any(len(w.shape) != 2 for w in ws):
        return None
    if 4 * n * rows <= WHOLE_ROWS_BYTES:
        chunk = rows
    else:
        chunk = max(EXACT_ROW_CHUNK, CHUNK_ROWS_BYTES // (4 * n) // 32 * 32)
    return chunk if 2 * n <= min(rows, chunk) else None


# Reuse each weight's lane copies across the row chunks of one linear (formed once, not once per chunk).
LANE_REUSE = False


def _chunked_unless_weight_lanes(fn, x, ws):
    chunk = _weight_lane_chunk(x, ws)
    if chunk is None or not LANE_REUSE:
        return _row_chunked(fn, x, chunk)
    from models.demos.qwen_image_edit_text_encoder._stubs import attention as _te

    _te.LANE_CACHE = {}
    try:
        return _row_chunked(fn, x, chunk)
    finally:
        for lanes in _te.LANE_CACHE.values():
            for t in lanes or ():
                ttnn.deallocate(t)
        _te.LANE_CACHE = None


def linear(x, w, bias=None, compute_kernel_config=None):
    """float32 x @ bf16 w -> float32, x as bf16 hi + lo; bias (float32) added separately."""
    x = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
    if EXACT_LINEAR == "guarded":
        y = _row_chunked(lambda c: _guarded_exact(c, w), x)
    elif EXACT_LINEAR:
        from models.demos.qwen_image_edit_text_encoder._stubs import attention as _te_att
        from models.demos.qwen_image_edit_text_encoder._stubs.attention import split_linear

        rows = 1
        for d in list(x.padded_shape)[:-1]:
            rows *= d
        # (only where the weight-lane path can take it -- 2 N <= rows, its own condition; smaller inputs keep the
        # add below exactly as before)
        if _te_att.LANE_MASKED_BIAS and bias is not None and 2 * w.shape[-1] <= rows:
            # (the bias goes into the linear: the masked-lane kernel starts its output blocks from it; otherwise
            # split_linear adds it in float32 itself -- the same value as the add below)
            return _chunked_unless_weight_lanes(lambda c: split_linear(c, w, bias, exact=True, limbs=2), x, [w])
        y = _chunked_unless_weight_lanes(lambda c: split_linear(c, w, exact=True, limbs=2), x, [w])
    else:
        y = None
    if y is not None:
        if bias is not None:
            y = ttnn.add(y, bias if bias.dtype == ttnn.float32 else ttnn.typecast(bias, ttnn.float32))
        return y
    y = _dense(x, w)
    if VOTE:
        k = x.shape[-1]
        a, b = (ttnn.subtract(_dense(ttnn.add(x, d), w), c) for d, c in _dithers(w, k))
        y = _median3(y, a, b)
    if bias is not None:
        y = ttnn.add(y, bias if bias.dtype == ttnn.float32 else ttnn.typecast(bias, ttnn.float32))
    return y


def linear_rounds_input(x, w):
    """True when linear(x, w) reads x only as bf16(x): the exact path with its input lanes and lo limb both dropped
    (INPUT_LANES1 + INPUT_DROP_LO, unguarded) and an input too small for the weight-lane path (which keeps lo)."""
    if EXACT_LINEAR is not True:
        return False
    from models.demos.qwen_image_edit_text_encoder._stubs import attention as _te_att

    if not (_te_att.INPUT_LANES1 and _te_att.INPUT_DROP_LO and _te_att.LINEAR_NO_GUARD):
        return False
    return _weight_lane_chunk(x, [w]) is None


def linears(x, ws, biases):
    """[linear(x, w, bias=b) for w, b in zip(ws, biases)] (the same values), the exact path's input-side work (limbs,
    norms, lanes) done once for all the weights (the text encoder's split_linears)."""
    if EXACT_LINEAR is not True:
        return [linear(x, w, bias=b) for w, b in zip(ws, biases)]
    from models.demos.qwen_image_edit_text_encoder._stubs.attention import split_linears

    x = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
    ys = _chunked_unless_weight_lanes(lambda c: split_linears(c, ws, exact=True, limbs=2), x, ws)
    return [
        y if b is None else ttnn.add(y, b if b.dtype == ttnn.float32 else ttnn.typecast(b, ttnn.float32))
        for y, b in zip(ys, biases)
    ]


def _lane_of(k, pattern):
    j, g = k % 32, k // 32
    if pattern == "strided":
        return j % 8
    if pattern == "rot1":
        return (j % 8 + g) % 8
    return (j % 8 + 3 * g) % 8


def _masks(device, k, pattern):
    key = (id(device), k, pattern)
    if key not in _MASKS:
        lane = [_lane_of(i, pattern) for i in range(k)]
        ms = []
        for r in range(EXACT_LANES):
            vals = [1.0 if lane[i] == r else 0.0 for i in range(k)]
            ms.append(ttnn.typecast(ttnn.Tensor(vals, [1, k], ttnn.float32, ttnn.TILE_LAYOUT, device), ttnn.bfloat16))
        _MASKS[key] = ms
    return _MASKS[key]


def _median3(a, b, c):
    return ttnn.maximum(ttnn.minimum(a, b), ttnn.minimum(ttnn.maximum(a, b), c))


# Limbs of q / k in the exact QK^T. Two bf16 limbs carry 16 mantissa bits (2^-17 relative), and this
# checkpoint's attention logits reach ~4e4 into a near-argmax softmax: ~0.3 of absolute logit error.
# Three limbs carry float32's 24 bits (6 limb products instead of 3); the e2e pipeline sets 3.
QK_LIMBS = 2


def split_limbs(x, n):
    x32 = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
    parts, r = [], x32
    for i in range(n):
        p = ttnn.typecast(r, ttnn.bfloat16)
        parts.append(p)
        if i + 1 < n:
            r = ttnn.subtract(r, ttnn.typecast(p, ttnn.float32))
    return parts


def exact_matmul_bt(a, b):
    """float32 a @ float32 b^T (reduction over the last dim of both) with exact accumulation:
    QK_LIMBS-limb bf16 split (products of order < QK_LIMBS), 8 exact lanes over K, median of 3 lane
    partitions (EXACT_MODE "guarded" of the text-encoder ports: one partition on the leading limb term,
    glitch-guarded, the other terms dense)."""
    from models.demos.qwen_image_edit_text_encoder._stubs import attention as _te

    if _te.EXACT_MODE == "guarded":
        return _te.split_matmul(a, b, transpose_b=True, exact=True, limbs=QK_LIMBS)
    cfg = precise_config()
    pa_, pb_ = split_limbs(a, QK_LIMBS), split_limbs(b, QK_LIMBS)
    terms = [(pa_[i], pb_[j]) for i in range(QK_LIMBS) for j in range(QK_LIMBS) if i + j < QK_LIMBS]
    k = a.shape[-1]
    ests = []
    for pattern in PATTERNS:
        y = None
        for m in _masks(a.device(), k, pattern):
            for pa, pb in terms:
                t = ttnn.matmul(
                    ttnn.multiply(pa, m), pb, transpose_b=True, compute_kernel_config=cfg, dtype=ttnn.float32
                )
                y = t if y is None else ttnn.add(y, t)
        ests.append(y)
    return _median3(*ests)


# Joint attention run over its (sample, head) entries this many at a time (None: all at once); see the port's
# _attend_entries. 16 entries x 4 M blocks of a 512-token stream = one block per core of the 64-core grid.
ATTEND_ENTRIES = 16


def _bmm_config(p, q, transpose_b=False):
    """The text encoder's batched-product program config hook (BMM_CONFIG) for p @ q, or None (auto)."""
    from models.demos.qwen_image_edit_text_encoder._stubs import attention as _te

    return None if _te.BMM_CONFIG is None else _te.BMM_CONFIG(p, q, transpose_b)


def _matmul3(a, b):
    cfg = precise_config()
    ah, al = split_bf16(a)
    bh, bl = split_bf16(b)
    mm = lambda p, q: ttnn.matmul(  # noqa: E731
        p, q, compute_kernel_config=cfg, dtype=ttnn.float32, program_config=_bmm_config(p, q)
    )
    return ttnn.add(ttnn.add(mm(ah, bh), mm(ah, bl)), mm(al, bh))


# Optional: QK_ROW_MAX(s) -> the row max of scores s formed by the QK^T kernel itself (no read-back of s), or None
QK_ROW_MAX = None
# Optional fused kernel: EXP_SPLIT(s, m, approx) -> (exp(s - m), bf16 hi, bf16 lo of it) in one pass, or None.
EXP_SPLIT = None
# EXP_SPLIT(..., rowsum=True): the kernel returns the row sum's partial sums (per row and column chunk) instead of e,
# so the float32 e is never written and read back just to be summed
EXP_ROWSUM = False
_V_SPLIT = [
    None
]  # (b, bh, bl, [bh | bl]): the last P @ V's value limbs, shared by every query-row chunk of one attention
# matmul_presplit: ah's two products (ah @ bh, ah @ bl) as ONE product against [bh | bl] (N doubled): the [.., Sq, Sk]
# ah is read once, not twice; the halves are sliced back and summed in the same order
PV_SHARE = False


# shard rung try: matmul_presplit's lo-limb product's B (v hi) staged in L1 when at most this many bytes (0: DRAM)
PV_LO_B_L1_MAX_BYTES = 0


# Optional kernel: PV_TAIL(hl, lo, sm) -> ((hl[.., :D] + hl[.., D:]) + lo) / sm in one pass (hl's halves read in place),
# or None. With it, matmul_presplit(.., sm=sm) returns the divided product (no slices, adds, divide).
PV_TAIL = None


def matmul_presplit(ah, al, b, sm=None):
    """_matmul3(a, b) for an a already split into (ah, al); b's limbs formed once per b (the query chunks of one
    attention share v) and kept until the next b. With sm (the softmax row sums): the product divided by sm, through
    PV_TAIL when it takes it (returned as (value, True)); else (the undivided product, False)."""
    y, divided = _matmul_presplit(ah, al, b, sm)
    return (y, divided) if sm is not None else y


def _matmul_presplit(ah, al, b, sm):
    ent = _V_SPLIT[0]
    if ent is None or ent[0] is not b:
        if ent is not None:
            for t in ent[1:]:
                if t is not None:
                    ttnn.deallocate(t)
        bh, bl = split_bf16(b)
        ent = (b, bh, bl, ttnn.concat([bh, bl], dim=-1) if PV_SHARE else None)
        _V_SPLIT[0] = ent
    _, bh, bl, bhl = ent
    cfg = precise_config()
    mm = lambda p, q: ttnn.matmul(  # noqa: E731
        p, q, compute_kernel_config=cfg, dtype=ttnn.float32, program_config=_bmm_config(p, q)
    )
    if bhl is not None:
        d = bh.shape[-1]
        hl = mm(ah, bhl)
        if PV_TAIL is not None and sm is not None:
            lo = _pv_lo(al, bh, mm)
            y = PV_TAIL(hl, lo, sm)
            if y is not None:
                ttnn.deallocate(hl)
                ttnn.deallocate(lo)
                return y, True
            shape = list(hl.shape)
            t_h = ttnn.slice(hl, [0] * len(shape), shape[:-1] + [d])
            t_l = ttnn.slice(hl, [0] * (len(shape) - 1) + [d], shape)
            ttnn.deallocate(hl)
            return ttnn.add(ttnn.add(t_h, t_l), lo), False
        shape = list(hl.shape)
        t_h = ttnn.slice(hl, [0] * len(shape), shape[:-1] + [d])
        t_l = ttnn.slice(hl, [0] * (len(shape) - 1) + [d], shape)
        ttnn.deallocate(hl)
        if PV_LO_B_L1_MAX_BYTES:  # (the lo product's B -- v's hi limb -- staged in L1 for this product only)
            nb = 2
            for x in bh.padded_shape:
                nb *= x
            if nb <= PV_LO_B_L1_MAX_BYTES:
                b1 = ttnn.to_memory_config(bh, ttnn.L1_MEMORY_CONFIG)
                lo = mm(al, b1)
                ttnn.deallocate(b1)
                return ttnn.add(ttnn.add(t_h, t_l), lo), False
        return ttnn.add(ttnn.add(t_h, t_l), mm(al, bh)), False
    return ttnn.add(ttnn.add(mm(ah, bh), mm(ah, bl)), mm(al, bh)), False


def _pv_lo(al, bh, mm):
    """matmul_presplit's lo-limb product al @ bh (its B staged in L1 per PV_LO_B_L1_MAX_BYTES, as there)."""
    if PV_LO_B_L1_MAX_BYTES:
        nb = 2
        for x in bh.padded_shape:
            nb *= x
        if nb <= PV_LO_B_L1_MAX_BYTES:
            b1 = ttnn.to_memory_config(bh, ttnn.L1_MEMORY_CONFIG)
            lo = mm(al, b1)
            ttnn.deallocate(b1)
            return lo
    return mm(al, bh)


def matmul(a, b):
    """float32 a @ float32 b -> float32 as the 3-term bf16 split (dense accumulation). Not voted: its
    operands (attention probabilities ~1e-3) are too small for a fixed dither (see VOTE above)."""
    if EXACT_PV:
        from models.demos.qwen_image_edit_text_encoder._stubs.attention import split_matmul

        return split_matmul(a, b, exact=True, limbs=2)
    return _matmul3(a, b)


def matmul_bt(a, b):
    """float32 a @ float32 b^T as the dense 3-term bf16 split."""
    cfg = precise_config()
    ah, al = split_bf16(a)
    bh, bl = split_bf16(b)
    mm = lambda p, q: ttnn.matmul(p, q, transpose_b=True, compute_kernel_config=cfg, dtype=ttnn.float32)  # noqa: E731
    return ttnn.add(ttnn.add(mm(ah, bh), mm(ah, bl)), mm(al, bh))
