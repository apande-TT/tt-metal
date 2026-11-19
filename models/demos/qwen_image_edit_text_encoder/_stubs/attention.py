# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Native, tensor-parallel TTNN port of `Qwen2_5_VLVisionAttention` (`model.visual.blocks[i].attn`).

Reference math (HF):
    qkv = x @ Wqkv^T + bqkv            x: [S, C], C = num_heads * head_dim
    q, k, v = split(qkv)               each [S, H, D]
    q, k = rope(q, k, cos, sin)        rotate_half RoPE, cos/sin: [S, D]
    o = softmax(q k^T / sqrt(D) + block_mask(cu_seqlens)) v
    out = o @ Wproj^T + bproj

TP scheme (heads split across the TP axis of the mesh, Megatron-style):
    * qkv is column-parallel: each chip owns H/TP heads' q, k and v columns (weight + bias).
    * attention runs per chip on its local heads -- no communication.
    * proj is row-parallel: each chip owns the matching H/TP * D input rows, produces a partial
      sum, and an all_reduce over the TP axis completes it. bproj is replicated and added after.
Any extra (DP) mesh axis replicates everything.

The sequence is padded to a tile multiple; the additive mask hides padded keys, and the
cu_seqlens block structure (per-image / per-window attention) is expressed in the same mask.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

import ttnn

TILE = 32
MASK_NEG = -1e9


def pad_to_tile(n):
    return ((n + TILE - 1) // TILE) * TILE


def mesh_shape(device):
    try:
        shape = tuple(device.shape)
        if len(shape) == 2:
            return shape
    except Exception:
        pass
    n = device.get_num_devices() if hasattr(device, "get_num_devices") else 1
    return (1, n)


def shard_mapper(device, dim):
    """Shard `dim` across the TP (column) axis of the mesh, replicate across any DP (row) axis."""
    rows, cols = mesh_shape(device)
    if rows == 1:
        return ttnn.ShardTensorToMesh(device, dim=dim)
    return ttnn.ShardTensor2dMesh(device, mesh_shape=(rows, cols), dims=(None, dim))


def replicate(device):
    return ttnn.ReplicateTensorToMesh(device)


def hifi4_config():
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def upload(device, array, dtype=ttnn.bfloat16, mapper=None):
    """numpy / torch host tensor -> tile-layout device tensor (replicated by default)."""
    t = torch.from_numpy(np.ascontiguousarray(array)) if isinstance(array, np.ndarray) else array.contiguous()
    return ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, mesh_mapper=mapper or replicate(device)
    )


def segment_ids(cu_seqlens, s_pad):
    """The segment each of s_pad positions belongs to, -1 for a position inside none of them."""
    seg = np.full((s_pad,), -1, dtype=np.int64)
    bounds = [int(v) for v in cu_seqlens]
    for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        seg[lo:hi] = i
    return seg


def block_mask(cu_seqlens, s, s_pad, rows=None, cols=None):
    """[1, 1, R, C] additive mask: 0 within a cu_seqlens segment, MASK_NEG elsewhere.
    Padded key columns are masked; padded query rows are left unmasked (they are sliced away).

    rows / cols: half-open (lo, hi) sub-ranges to build in place of the whole [s_pad, s_pad] matrix. The
    entries are the ones that matrix holds, so a row chunk can take the block it needs without the matrix
    it is a part of ever existing -- see SegmentPlan for why that matters at an edit's real resolution."""
    seg = segment_ids(cu_seqlens, s_pad)
    r0, r1 = rows if rows is not None else (0, s_pad)
    c0, c1 = cols if cols is not None else (0, s_pad)
    qs, ks = seg[r0:r1], seg[c0:c1]
    mask = np.where((qs[:, None] == ks[None, :]) & (ks[None, :] >= 0), 0.0, MASK_NEG).astype(np.float32)
    if s < r1:  # padded query rows attend everywhere; they are sliced away
        mask[max(0, s - r0) :, :] = 0.0
    return mask.reshape(1, 1, r1 - r0, c1 - c0)


# FLOAT32 SCORE BYTES ONE ATTENTION CHUNK MAY HOLD, the ceiling SegmentPlan sizes its chunks to. Named
# as _precise.CHUNK_ROWS_BYTES is, and for the same reason: the transient, not the resident weights, is
# what runs a chip out of DRAM. 48 MB leaves room for the limbs each exact product carries alongside it.
SEGMENT_SCORE_BYTES = 48 * 1024 * 1024


class SegmentPlan:
    """A vision block's attention mask as the segments it is made of, rather than the [s_pad, s_pad]
    matrix those segments describe.

    The dense form costs s_pad ** 2 per mask and the tower builds two of them, which is 61 MB at a
    256 x 256 edit but 969 MB at 1024 x 1024 -- and the scores each is added to cost that again per head.
    So the dense form, not the hardware, is what caps the resolution this tower can run: a 1024 x 1024
    edit dies on the FIRST of the two masks, before one score has been computed.

    A row only ever attends within its own segment, so a chunk of rows needs only the columns of the
    segments it covers. This carries the boundaries instead of the matrix, and `chunks` walks them: a
    window block's chunk is a group of whole windows, whose scores are chunk-sized rather than
    sequence-sized; a full block's single segment is divided by rows alone and keeps all its columns.
    Masks are built per chunk through block_mask and cached by shape, since every interior chunk of a
    window block has the same one."""

    def __init__(self, cu_seqlens, s, s_pad):
        self.cu_seqlens = [int(v) for v in cu_seqlens]
        self.s, self.s_pad = int(s), int(s_pad)
        self._masks = {}

    def _segments(self):
        """The (lo, hi) of each segment, clipped to the real rows: padded rows own no segment."""
        b = self.cu_seqlens
        return [(lo, min(hi, self.s)) for lo, hi in zip(b[:-1], b[1:]) if lo < self.s]

    def chunks(self, heads):
        """(row_lo, row_hi, key_lo, key_hi) per chunk, partitioning the rows in order.

        EVERY BOUND IS A MULTIPLE OF THE TILE. A window ends wherever the image's last column falls, so
        the segment bounds themselves are not tile multiples and slicing a tiled tensor on one is not
        something this stack can do. Chunks therefore break on tile boundaries and take, as their keys,
        the tile-aligned cover of every segment those rows touch -- a few columns wider than the rows
        strictly need, and the mask built for the chunk accounts for them exactly.

        The step is the whole sequence's worth of columns when one segment is wider than a square chunk
        (the full-attention block, whose rows do read every column), and a square chunk otherwise (a
        window block, whose keys stay beside its rows)."""
        tile = TILE
        per_row = max(1, heads * self.s_pad * 4)
        rows_full = max(tile, (SEGMENT_SCORE_BYTES // per_row) // tile * tile)
        rows_square = max(tile, int(math.isqrt(SEGMENT_SCORE_BYTES // max(1, heads * 4))) // tile * tile)
        segs = self._segments()
        widest = max((hi - lo) for lo, hi in segs)
        step = rows_full if widest > rows_square else rows_square
        out = []
        for r0 in range(0, self.s_pad, step):
            r1 = min(self.s_pad, r0 + step)
            touch = [(lo, hi) for lo, hi in segs if lo < r1 and hi > r0] or [segs[-1]]
            c0 = min(lo for lo, _ in touch) // tile * tile
            c1 = min(self.s_pad, -(-max(hi for _, hi in touch) // tile) * tile)
            out.append((r0, r1, c0, c1))
        return out

    def _pattern(self, chunk):
        """What this chunk's mask is made of: its rows' and columns' segments, renumbered together from
        the first one either of them uses. Two chunks that differ only in WHERE they sit come out equal,
        which is the point -- every interior chunk of a full-attention block masks the same padded
        columns, and a window block's repeat the same block-diagonal, so one upload serves them all.
        Without that sharing the masks of a 1024 x 1024 edit's chunks would come to more than the dense
        matrix this class exists to avoid."""
        r0, r1, c0, c1 = chunk
        seg = segment_ids(self.cu_seqlens, self.s_pad)
        order = {}

        def relabel(ids):
            out = []
            for v in ids:
                if v < 0:
                    out.append(-1)
                    continue
                if v not in order:
                    order[v] = len(order)
                out.append(order[v])
            return tuple(out)

        return relabel(seg[r0:r1].tolist()), relabel(seg[c0:c1].tolist())

    def mask(self, device, chunk):
        """This chunk's additive mask on device, or None when the chunk has nothing to mask out."""
        key = self._pattern(chunk)
        if key not in self._masks:
            r0, r1, c0, c1 = chunk
            m = block_mask(self.cu_seqlens, self.s, self.s_pad, rows=(r0, r1), cols=(c0, c1))
            self._masks[key] = upload(device, m, dtype=ttnn.float32) if (m == MASK_NEG).any() else None
        return self._masks[key]


def upload_rows(device, arrays, dtype=ttnn.bfloat16, col_dim=None, layout=ttnn.TILE_LAYOUT):
    """Row-staged upload: device (r, c) receives arrays[r], sharded over the TP columns along `col_dim`
    (None = replicated over the columns). One array per mesh row -- used to place DIFFERENT layers on
    the two rows of a 2xN mesh (pipeline stages) while every layer keeps its TP split over the columns."""
    rows, cols = mesh_shape(device)
    assert len(arrays) == rows, f"need one array per mesh row ({rows}), got {len(arrays)}"
    ts = [torch.from_numpy(np.ascontiguousarray(a)) if isinstance(a, np.ndarray) else a.contiguous() for a in arrays]
    t = torch.stack(ts, 0)
    cd = None if col_dim is None else (col_dim + 1 if col_dim >= 0 else col_dim)
    mapper = ttnn.ShardTensor2dMesh(device, mesh_shape=(rows, cols), dims=(0, cd))
    tt = ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, mesh_mapper=mapper)
    return ttnn.reshape(tt, list(tt.shape)[1:])


# Optional fused kernel for exact_all_reduce's sum: SUM_PARTS(g, n) -> the left-to-right float32 sum of the n
# slabs of g = [n, ...] (bit-identical to the slice + add chain below), or None for a g it does not take.
SUM_PARTS = None


def exact_all_reduce(y, device, cluster_axis=1):
    """Sum over the TP axis without rounding: gather the float32 partials (bit-exact data movement) and
    add them in float32. ttnn.all_reduce rounds float32 partials at bf16 level (measured ~7e-3 abs on
    O(3) sums on this T3K), which a 32-block fp32 residual stream accumulates."""
    n = mesh_shape(device)[cluster_axis]
    if n == 1:
        return y
    shape = list(y.shape)
    g = ttnn.all_gather(
        ttnn.reshape(y, [1] + shape), dim=0, cluster_axis=cluster_axis, num_links=1, topology=ttnn.Topology.Linear
    )
    out = None if SUM_PARTS is None else SUM_PARTS(g, n)
    if out is not None:
        ttnn.deallocate(g)
        return ttnn.reshape(out, shape)
    for i in range(n):
        part = ttnn.slice(g, [i] + [0] * len(shape), [i + 1] + shape)
        out = part if out is None else ttnn.add(out, part)
    ttnn.deallocate(g)
    return ttnn.reshape(out, shape)


# Optional fused kernel for split_bf16: SPLIT_LIMBS(x32, limbs) -> the limbs the loop below forms, or None for
# a tensor or limb count it does not take.
SPLIT_LIMBS = None


def split_bf16(x, limbs=2, memory_config=None):
    """float32 -> `limbs` bf16 parts summing to x (2 limbs ~16 mantissa bits, 3 limbs ~24 = float32).
    A matmul consumes its inputs as bf16; the limbs keep every product exact against bf16 weights."""
    x32 = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
    if SPLIT_LIMBS is not None:
        parts = SPLIT_LIMBS(x32, limbs) if memory_config is None else SPLIT_LIMBS(x32, limbs, memory_config)
        if parts is not None:
            return parts
    parts = []
    rest = x32
    for i in range(limbs):
        p = ttnn.typecast(rest, ttnn.bfloat16, memory_config=memory_config)
        parts.append(p)
        if i + 1 < limbs:
            rest = ttnn.subtract(rest, ttnn.typecast(p, ttnn.float32))
    return tuple(parts)


# Exact-accumulation matmul. A Wormhole tile matmul accumulates each 32-term dot product at ~2^-12 of
# its largest term: measured 3.1e-4 relative error, independent of K, even for exact bf16 products.
# With at most 4 nonzero terms per 32-group the tile result is exact (measured 2.9e-7), and the
# accumulation across K tiles is exact float32. So: carry the float32 input as bf16 limbs and split K
# into 8 lanes of 4 terms per 32-group (zeros elsewhere). Summed in float32, that is a float32-exact
# matmul, at 8x the MACs per limb and no extra weight memory.
#
# Only lanes whose nonzeros sit 8 apart inside every 32-group are exact (measured: k%8 lanes 1.2e-6
# abs; 4 contiguous, 2+2 or 2-per-16 lanes 5e-4..8e-4). Rarely an exact-lane result comes back off by
# a power of two (measured on this T3K: errors of exactly 1, 4, 8 on O(1..5) outputs, ~1 per 6e5,
# deterministic in the data). The position moves when the lane assignment is rotated per 32-group, so
# the product is formed with three 8-spaced partitions (lane = k%8, (k%8 + g)%8, (k%8 + 3g)%8 for
# group g) and the elementwise median of the three is taken: a glitch in one is outvoted by two.
def _f32(t):
    return t if t.dtype == ttnn.float32 else ttnn.typecast(t, ttnn.float32)


# The vision attention's bias + residual adds on its out-projection column slice before the gather
# (TtVisionAttention._resid_cols).
RESID_COLS = True


EXACT_LANES = 8
LANE_PATTERNS = ("strided", "rot1", "rot3")
_LANE_MASKS = {}


def precise_config(fidelity=ttnn.MathFidelity.HiFi4):
    """HiFi4 + fp32 dest, packer_l1_acc OFF. With L1 accumulation on, the auto-picked matmul configs of
    several of this model's shapes lose 3-5x (measured: vision qkv 1.4e-3, LM gate 1.7e-3 relative vs
    3.1e-4 with it off, bf16-exact operands)."""
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _lane_of(k, pattern):
    j, g = k % 32, k // 32
    if pattern == "strided":
        return j % 8
    if pattern == "rot1":
        return (j % 8 + g) % 8
    return (j % 8 + 3 * g) % 8  # "rot3"


def _lane_masks(device, k, dtype, pattern):
    """Constant 0/1 lane masks [1, K], built once per (K, dtype, pattern) with plain Python lists and
    ttnn.Tensor (no torch op), so a first call inside an observed forward stays host-op free."""
    key = (id(device), k, dtype, pattern)
    if key not in _LANE_MASKS:
        lane = [_lane_of(i, pattern) for i in range(k)]
        masks = []
        for r in range(EXACT_LANES):
            vals = [1.0 if lane[i] == r else 0.0 for i in range(k)]
            m = ttnn.Tensor(vals, [1, k], ttnn.float32, ttnn.TILE_LAYOUT, device)
            masks.append(m if dtype == ttnn.float32 else ttnn.typecast(m, dtype))
        _LANE_MASKS[key] = masks
    return _LANE_MASKS[key]


def _lanes(part, pattern="strided"):
    """bf16 part [..., K] -> EXACT_LANES copies; each keeps <= 4 of every 32 K entries (see _lane_of)."""
    return [ttnn.multiply(part, m) for m in _lane_masks(part.device(), part.shape[-1], part.dtype, pattern)]


def _median3(a, b, c):
    return ttnn.maximum(ttnn.minimum(a, b), ttnn.minimum(ttnn.maximum(a, b), c))


# EXACT_MODE "median3": the median over LANE_PATTERNS of the full lane sum, every limb exact-lane
# (8 lanes x limbs x 3 partitions: 48 matmuls per 2-limb linear, 72 at 3 limbs).
# EXACT_MODE "guarded": only the LEADING limb takes exact lanes (one partition, 8 matmuls). The trailing
# limbs are ~2^-8 of it, so their dense accumulation error (~2^-12 of their terms) is ~2^-20 of the
# output's terms, float32's own level. The glitch guard is a bound, not a second partition: a dense
# product is within 2^-12 * sum|terms| <= 2^-12 * |x_row| |w_col| (Cauchy-Schwarz) of the exact one, so
# an exact-lane output further than GUARD_SLACK x that from the dense product holds a glitch -- or the
# dense one does. There the median of (exact, dense, -dense(-x)) is kept: negating the input moves the
# glitch, so two of the three agree. 8 + 2 + (limbs - 1) matmuls.
EXACT_MODE = os.environ.get("QIE_EXACT_MODE", "median3")
GUARD_SLACK = 4.0
_COL_NORMS = {}


# Square a bf16 input straight into float32 in _norm_last (no float32 copy of it first). Off by default.
NORM_BF16_SQUARE = False
# Optional kernel for that square kept in bf16: NORM_SQUARE(t) -> t * t (bf16), or None for a t it does not take.
NORM_SQUARE = None
# Optional fused kernel: NORM_SUMSQ(t) -> sum(t * t, dim=-1, keepdim=True) in float32 from one read of a bf16 t (the
# squares never written), or None for a t it does not take.
NORM_SUMSQ = None


def _norm_last(t, keepdim=True):
    """L2 norm over the last dim, float32."""
    ss = None if NORM_SUMSQ is None or not keepdim or t.dtype != ttnn.bfloat16 else NORM_SUMSQ(t)
    if ss is not None:
        return ttnn.sqrt(ss)
    sq = None if NORM_SQUARE is None or t.dtype != ttnn.bfloat16 else NORM_SQUARE(t)
    if sq is not None:  # bf16 squares, summed in float32
        y = ttnn.sum(sq, dim=-1, keepdim=keepdim, compute_kernel_config=precise_config())
        ttnn.deallocate(sq)
        return ttnn.sqrt(ttnn.typecast(y, ttnn.float32) if y.dtype != ttnn.float32 else y)
    if NORM_BF16_SQUARE and t.dtype == ttnn.bfloat16:
        return ttnn.sqrt(ttnn.sum(ttnn.multiply(t, t, dtype=ttnn.float32), dim=-1, keepdim=keepdim))
    t32 = t if t.dtype == ttnn.float32 else ttnn.typecast(t, ttnn.float32)
    return ttnn.sqrt(ttnn.sum(ttnn.multiply(t32, t32), dim=-1, keepdim=keepdim))


def _col_norms(w, transpose_b=False, cache=True):
    """|w[:, n]| (the K reduction's columns) as [..., 1, N] float32; a weight's norms are cached."""
    key = (id(w), transpose_b)
    if cache and key in _COL_NORMS:
        return _COL_NORMS[key][1]
    if transpose_b:  # w: [..., N, K]
        n = ttnn.transpose(_norm_last(w), -2, -1)
    else:  # w: [..., K, N]
        n = _norm_last(ttnn.transpose(w, -2, -1))
        n = ttnn.transpose(n, -2, -1)
    if cache:
        _COL_NORMS[key] = (w, n)  # keep w referenced so its id stays unique
    return n


# Optional fused kernel for the guarded tail: GUARD_TAIL(ex, dn, nn, tol, rest_fn[, rest2_fn]) -> the value _guarded
# returns (bit-identical), consuming (deallocating) ex, dn, nn, tol and rest_fn()'s product, or None for a
# shape it does not take -- then without calling rest_fn, so the ttnn spelling below keeps its own order (the
# trailing product formed after the guard: the denoiser has no room to hold it through the guard).
GUARD_TAIL = None
# Optional fused kernel for the same tail with its tolerance formed inside it: GUARD_TAIL_NORMS(ex, dn, nn, a_s, b_norm,
# rest_fn) with a_s the slack-scaled [.., M, 1] row norms -- the same value, no output-sized tol tensor -- consuming
# ex, dn, nn and rest_fn()'s product (not a_s / b_norm), or None (rest_fn not called) for a shape it does not take.
GUARD_TAIL_NORMS = None
# With GUARD_TAIL_NORMS: no negated-input product nn for the guard's vote -- where the guard trips (a glitch), the
# tail takes the dense product dn instead of median(ex, dn, -nn), so nn's product, write and read are skipped.
GUARD_NO_NN = False
# GUARD_TAIL_NORMS for a tail with two trailing products too (lo then lo2, guard_tail's order): the tol pass and its
# output-sized read dropped there as well
GUARD_NORMS_LO2 = False
# The K-stacked exact QK^T (REST_KCAT) as ONE product with no guard: its trailing limb terms appended along K to the
# exact lanes ([lanes | rest a limbs] @ [K-repeated lead | rest b limbs]^T), so no dense lead product, no separate
# trailing product and no guard tail are formed (the exact lanes' rare glitches are not voted out).
QK_NO_GUARD = False
# QK_NO_GUARD at the HiFi4 stack fidelity too (the encoders keep HiFi4; the one product's config is the same either way)
QK_NO_GUARD_HIFI4 = False
# QK_NO_GUARD with 4 exact lanes instead of 8 (lane r keeps the K columns j % 4 == r: 8 nonzero terms per 32-group,
# the linears' DENOISE_MM_LANES count): K = 4 x D + the rest limbs instead of 8 x D + them
QK_LANES4 = False
# With it: the lead term as ONE plain product (no exact lanes): [a0 | rest a] @ [b0 | rest b]^T, K = 128 + the rest
QK_LANES1 = False
# With it: drop this index of its trailing limb terms (2 limbs: 0 = a0 x b1, 1 = a1 x b0; None: keep all)
QK1_DROP_REST = None
# Optional kernel for _unguarded_qk1's product: QK_TTL(a [.., M, K], b [.., N, K], make_bt) -> float32 a @ b^T, or None
# (ttnn); make_bt() gives b^T (formed once per attention), called only for a shape the kernel takes
QK_TTL = None
# Optional kernel: QK1_KCAT(x32, "hh" | "hl") -> [hi | hi] / [hi | lo] of x's 2-limb split side by side along the
# last dim (split + concat in one pass), or None. With it _unguarded_qk1's operands are formed directly.
QK1_KCAT = None
# the 3-limb transposed product's (QK^T's) limb terms (i, j) to leave out, e.g. ((1, 1),): one of the three order-2
# terms (~2^-16 of the logits each), one 128-wide block less of the K-stacked product's K
QK_DROP_TERMS = ()
_QK_MASKS4 = {}


def _qk_masks4(device, k, dtype):
    key = (id(device), k, dtype)
    if key not in _QK_MASKS4:
        masks = []
        for r in range(4):
            m = ttnn.Tensor(
                [1.0 if i % 4 == r else 0.0 for i in range(k)], [1, k], ttnn.float32, ttnn.TILE_LAYOUT, device
            )
            masks.append(ttnn.typecast(m, dtype))
        _QK_MASKS4[key] = masks
    return _QK_MASKS4[key]


# The b-side exact lanes (B_LANE_SPLIT: the vision P @ V's lanes on V's rows) as ONE K-stacked product:
# [a | a | ... | a] @ [lane 0; lane 1; ...; lane 7] (a repeated along K by LANE_STACK, the lanes stacked along K),
# the same nonzero terms per 32-group as each lane product, instead of 8 products and their sums.
B_LANE_KSTACK = False
# Optional fused kernel for a non-transposed batched a @ b's 8 exact a-side lanes and their sum in one pass:
# LANE_MASKED_BMM(a_lead, b_lead, b_rep) -> float32 [E, 1, M, N], or None for a shape it does not take.
LANE_MASKED_BMM = None
# Optional fused kernel for the strided lane split: LANE_SPLIT(lead) -> (the EXACT_LANES lanes of the bf16 lead
# limb, each equal to lead * its strided mask; -lead), or None for a shape it does not take.
LANE_SPLIT = None
# Math fidelity of the guarded mode's trailing-limb product (the lo limb, ~2^-8 of x): HiFi4 keeps it exact like
# the lead limb's; a lower fidelity's product error on it lands ~2^-8 below the output's own scale.
LO_FIDELITY = ttnn.MathFidelity.HiFi4
# Math fidelity of the guard's negated-input product nn: it only decides an output where the guard trips (a
# glitch), as the tie-break in median(ex, dn, -nn), where a lower fidelity's ~2^-7 product error still leaves the
# median a sound value; everywhere else the exact-lane sum is kept.
NN_FIDELITY = ttnn.MathFidelity.HiFi4
# Math fidelity of the guard's dense lead-limb product dn: the guard keeps the exact-lane sum wherever it is within
# the dense floor of dn and otherwise takes median(ex, dn, -nn), so dn only checks ex and breaks a glitch's tie.
DN_FIDELITY = ttnn.MathFidelity.HiFi4
# Optional fused kernel for the exact-lane sums: LANE_SUM(ts) -> ((ts[0] + ts[1]) + ...) (bit-identical to the
# ttnn.add chain) for up to LANE_SUM_WIDTH products, consuming them, or None for a list it does not take.
LANE_SUM = None
LANE_SUM_WIDTH = 6


class _LaneAcc:
    """The left-to-right float32 sum of the products pushed into it: a ttnn.add per product, or with LANE_SUM
    one fused pass per LANE_SUM_WIDTH operands (the running sum first), in the same order."""

    def __init__(self):
        self.pending = []

    def push(self, t):
        self.pending.append(t)
        if LANE_SUM is None:
            if len(self.pending) == 2:
                self.pending = [ttnn.add(self.pending[0], self.pending[1])]
        elif len(self.pending) == LANE_SUM_WIDTH:
            self._flush()

    def _flush(self):
        if len(self.pending) > 1:
            y = LANE_SUM(self.pending)
            if y is None:
                y = self.pending[0]
                for t in self.pending[1:]:
                    y = ttnn.add(y, t)
            self.pending = [y]

    def value(self):
        self._flush()
        return self.pending[0]


def _guarded(ex, dn, nn, a_norm, b_norm, rest_fn=None, rest2_fn=None):
    """ex where it is within the dense floor of dn, else median(ex, dn, -nn), plus rest_fn() (the trailing
    limb terms' first product) when given; nn = mm(-x), the negated-input product before its sign is restored.
    The negation and the |ex - dn| are fused into the binary ops that consume them and the slack scales the
    [.., M, 1] norm, so no output-sized pass is spent on any of them."""
    if GUARD_TAIL_NORMS is not None and rest_fn is not None and (rest2_fn is None or GUARD_NORMS_LO2):
        # tol = (a_norm * slack) * b_norm formed tile by tile inside the tail: no output-sized tol written and read
        b_l1 = None
        try:  # (both norms read from L1 when the free L1 holds them: the per-tile row reads are 64 B NoC reads)
            a_s = ttnn.multiply(
                a_norm, GUARD_SLACK * 2.0**-12, memory_config=ttnn.L1_MEMORY_CONFIG if NORMS_L1 else None
            )
        except RuntimeError as e:
            if "Out of Memory" not in str(e):
                raise
            a_s = ttnn.multiply(a_norm, GUARD_SLACK * 2.0**-12)
        if NORMS_L1:
            try:
                b_l1 = ttnn.to_memory_config(b_norm, ttnn.L1_MEMORY_CONFIG)
            except RuntimeError as e:
                if "Out of Memory" not in str(e):
                    raise
        bn = b_norm if b_l1 is None else b_l1
        y = (
            GUARD_TAIL_NORMS(ex, dn, nn, a_s, bn, rest_fn)
            if rest2_fn is None
            else GUARD_TAIL_NORMS(ex, dn, nn, a_s, bn, rest_fn, rest2_fn)
        )
        ttnn.deallocate(a_s)
        if b_l1 is not None:
            ttnn.deallocate(b_l1)
        if y is not None:
            return y
    if NORMS_L1:  # the outer product re-reads a broadcast operand tile per output tile: from L1, not DRAM
        a_norm = ttnn.multiply(a_norm, GUARD_SLACK * 2.0**-12, memory_config=ttnn.L1_MEMORY_CONFIG)
        b_norm = ttnn.to_memory_config(b_norm, ttnn.L1_MEMORY_CONFIG)
        tol = ttnn.multiply(a_norm, b_norm, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(a_norm)
        ttnn.deallocate(b_norm)
    else:
        tol = ttnn.multiply(ttnn.multiply(a_norm, GUARD_SLACK * 2.0**-12), b_norm)
    if rest_fn is not None and GUARD_TAIL is not None:
        y = GUARD_TAIL(ex, dn, nn, tol, rest_fn) if rest2_fn is None else GUARD_TAIL(ex, dn, nn, tol, rest_fn, rest2_fn)
        if y is not None:
            return y
    near = ttnn.le(ttnn.subtract(ex, dn, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.ABS)]), tol)
    if nn is None:  # (GUARD_NO_NN: dn where the guard trips)
        y = ttnn.where(near, ex, dn)
        if rest_fn is not None:
            y = ttnn.add(y, rest_fn())
        return y if rest2_fn is None else ttnn.add(y, rest2_fn())
    lo, hi = ttnn.minimum(ex, dn), ttnn.maximum(ex, dn)
    neg = [ttnn.UnaryWithParam(ttnn.UnaryOpType.NEG)]
    med = ttnn.maximum(lo, ttnn.minimum(hi, nn, input_tensor_b_activations=neg))  # median(ex, dn, -nn)
    y = ttnn.where(near, ex, med)
    if rest_fn is not None:
        y = ttnn.add(y, rest_fn())
    return y if rest2_fn is None else ttnn.add(y, rest2_fn())


def _lead_lanes(lead):
    """(the strided lanes of the bf16 lead limb, one at a time; -lead, or None when not formed here)."""
    split = None if LANE_SPLIT is None else LANE_SPLIT(lead)
    if split is None:
        masks = _lane_masks(lead.device(), lead.shape[-1], lead.dtype, "strided")
        return (ttnn.multiply(lead, m) for m in masks), None
    return split


# The exact lanes formed on the weights instead of the input: lane r of x @ w is x @ (w with only the K rows of
# lane r kept), the same 4 nonzero terms per 32-group in every tile product, so the same exact tile results.
# Taken when the weights sharing an input are small beside it (their N total <= half its rows): masking 8 copies
# of the weights then moves far fewer bytes than 8 copies of the input.
WEIGHT_LANES = False
# Optional fused kernel for them: WEIGHT_LANE_SPLIT(w) -> the 8 masked copies of w (each equal to w * its row mask)
# from one read of w, or None for a weight it does not take.
WEIGHT_LANE_SPLIT = None
# Within one row-chunked linear: {id(w): its 8 lane copies}, formed by the first chunk and reused by the rest
# (None = no reuse; the owner of the dict frees the copies when the linear is done).
LANE_CACHE = None
# Optional K-repeat kernel: LANE_STACK(x, n) -> [x | ... | x] (n copies along K), or None. With it the weight-side
# lanes run as ONE product, [x | ... | x] @ [lane 0 rows; ...; lane 7 rows] (K' = 8K): every tile product is still a
# lane's exact one (<= 4 nonzeros per 32-group), and the lanes accumulate in the product's float32 output instead of
# 8 float32 outputs summed afterwards.
LANE_STACK = None
# Optional input-side counterpart for the batched a @ b^T products: LANE_KSTACK(lead) -> ([lane 0 | ... | lane 7]
# along K as one tensor, -lead), or None. With LANE_STACK repeating b's lead 8x along K, the 8 lane products run as
# ONE product (K' = 8K) whose float32 output accumulates them.
LANE_KSTACK = None
# Take the weight-side K-stack only when it moves fewer bytes: the 8x input copy is ~32 M K bytes written + read,
# the 8 float32 lane outputs and their sums ~64 M N -- so K <= LANE_STACK_MAX_K_PER_N * N (0 = always).
LANE_STACK_MAX_K_PER_N = 0
# Math fidelity of the K-stacked weight-lane products (HiFi4: each lane's bf16 x bf16 tile products exact).
LANE_STACK_FIDELITY = ttnn.MathFidelity.HiFi4
# Math fidelity of the K-stacked exact-lane QK^T (q's 8 lanes side by side along K @ k's lead repeated 8x).
QK_STACK_FIDELITY = ttnn.MathFidelity.HiFi4
# Optional for the weight-side lanes the K-stack does not take: LANE_NSTACK(g, n) -> the left-to-right sum of g's n
# column blocks, g = x @ [lane 0 | ... | lane 7] (N' = 8N), or None. The 8 lane products then run as ONE product over
# the whole grid (a narrow N fills only part of it) and their sum is one pass over its float32 output.
LANE_NSTACK = None
# Optional in place of the K-stacked product: LANE_MASKED_MM(x, w, fidelity) -> sum_r lane_r(x) @ w in float32 with no
# 8x copy of x (each core masks its x tiles into their lanes in L1), or None for a product it does not take.
LANE_MASKED_MM = None
# Optional two-weight form: LANE_MASKED_MM2(x, w, w2, fidelity) -> (LANE_MASKED_MM(x, w), LANE_MASKED_MM(x, w2)) in ONE
# pass over x, or None: weights sharing an input taken in pairs.
LANE_MASKED_MM2 = None
# With LINEAR_NO_GUARD and a two-limb input: hand the trailing limb to LANE_MASKED_MM (x_lo=...) so its product runs as
# one more lane of the masked kernel (same weight tiles, same float32 DST) instead of a separate product + float32 add
LANE_MASKED_LO = False
# And the linear's bias: LANE_MASKED_MM(..., bias=b) pre-fills its float32 output blocks with the bias rows, so the
# products accumulate onto it in L1 (no separate float32 bias add over the output). Single-weight linears only.
LANE_MASKED_BIAS = False
# The exact linears without their guard: the exact-lane sum plus the trailing limbs' products, in the same order, with
# no dense check product, no negated product and no guard tail (the lanes' rare glitches are not voted out)
LINEAR_NO_GUARD = False
# With LINEAR_NO_GUARD: the input-side exact lanes of a linear as 4 (8 nonzero K terms per 32-group, the masked-lane
# kernel's count) -- the 8 lanes' disjoint pairs summed -- so half the lane products run
INPUT_LANES4 = False
# The unguarded linears' lead limb as ONE plain product, no exact lanes (with INPUT_LANES_MSTACK: [lead; lo] stacked
# along M, 2 row blocks instead of 5) -- the QK^T's QK_LANES1 for the linears
INPUT_LANES1 = False
# ... and without the lo limb's product: the input rounded to bf16 against the weight, ONE product per weight
INPUT_DROP_LO = False
# With INPUT_LANES1: the plain product even where the weight-side lanes would apply (inputs >= 2x the weights' N)
PLAIN_OVER_WEIGHT_LANES = False
# Optional slab sum for the input-side lanes stacked along M with the lo limb: INPUT_LANES_MSTACK(y [n, rows, N], n)
# -> the left-to-right float32 sum of the n row blocks (the C++ sum_parts), or None (the per-lane products)
INPUT_LANES_MSTACK = None
# Optional fused input for it: LANES4_MSTACK(lead, lo) -> [lane 0..3; lo] as one [5 x rows, K] bf16 tensor in one pass
# (no separate lane tensors, no concat), or None
LANES4_MSTACK = None
# Optional math fidelity of the input-side exact-lane products alone (default: the dense product's DN_FIDELITY)
INPUT_LANE_FIDELITY = None
_ROW_LANE_MASKS = {}


def _row_lane_masks(device, k, dtype):
    """The strided lane masks as [K, 1] columns (row r of a weight kept by lane _lane_of(r))."""
    key = (id(device), k, dtype)
    if key not in _ROW_LANE_MASKS:
        lane = [_lane_of(i, "strided") for i in range(k)]
        masks = []
        for r in range(EXACT_LANES):
            m = ttnn.Tensor(
                [1.0 if lane[i] == r else 0.0 for i in range(k)], [k, 1], ttnn.float32, ttnn.TILE_LAYOUT, device
            )
            masks.append(ttnn.typecast(m, dtype))
        _ROW_LANE_MASKS[key] = masks
    return _ROW_LANE_MASKS[key]


def linear_reads_lead_only(x, ws):
    """True when the exact (guarded-mode) linears of x by ws read x only through its bf16 lead limb: lanes and lo
    limb both dropped (INPUT_LANES1 + INPUT_DROP_LO, unguarded) and x too small for the weight-lane path (which folds
    the lo limb in)."""
    if not (EXACT_MODE == "guarded" and INPUT_LANES1 and INPUT_DROP_LO and LINEAR_NO_GUARD):
        return False
    if PLAIN_OVER_WEIGHT_LANES:
        return True
    rows = 1
    for d in list(x.padded_shape)[:-1]:
        rows *= d
    return not (WEIGHT_LANES and 2 * sum(w.shape[-1] for w in ws) <= rows)


def _weight_lane_sums(lead, ws, lo=None, folded=None, bias=None):
    """[sum_r lead @ (w masked to lane r's rows) for w in ws] (the exact-lane sums), or None when the weights
    are not small beside the input. lo: the trailing limb to fold into the masked kernel (LANE_MASKED_LO); then
    folded[0] is set True when every output already carries lo @ w."""
    if not WEIGHT_LANES or ws is None:
        return None
    rows = 1
    for d in list(lead.padded_shape)[:-1]:
        rows *= d
    if 2 * sum(w.shape[-1] for w in ws) > rows or any(len(w.shape) != 2 for w in ws):
        return None
    if LANE_MASKED_MM is not None and LANE_STACK is not None and WEIGHT_LANE_SPLIT is not None:
        n_all = sum(w.shape[-1] for w in ws)
        if not LANE_STACK_MAX_K_PER_N or lead.shape[-1] <= LANE_STACK_MAX_K_PER_N * n_all:
            outs = []
            if LANE_MASKED_MM2 is not None and len(ws) == 2:
                pair = LANE_MASKED_MM2(lead, ws[0], ws[1], LANE_STACK_FIDELITY)
                if pair is not None:
                    return list(pair)
            if bias is not None and lo is not None and len(ws) == 1 and folded is not None:
                y = LANE_MASKED_MM(lead, ws[0], LANE_STACK_FIDELITY, x_lo=lo, bias=bias)
                if y is not None:
                    folded[0] = True
                    folded[1] = True
                    return [y]
            for w in ws:
                y = (
                    LANE_MASKED_MM(lead, w, LANE_STACK_FIDELITY)
                    if lo is None
                    else LANE_MASKED_MM(lead, w, LANE_STACK_FIDELITY, x_lo=lo)
                )
                if y is None:
                    for t in outs:
                        ttnn.deallocate(t)
                    outs = None
                    break
                outs.append(y)
            if outs is not None:
                if lo is not None and folded is not None:
                    folded[0] = True
                return outs
            if lo is not None:  # the kernel refused the lo fold: the plain path below, lo's product added by the caller
                return _weight_lane_sums(lead, ws)
    accs = [_LaneAcc() for _ in ws]
    cache = LANE_CACHE if WEIGHT_LANE_SPLIT is not None else None
    if cache is not None:
        for w in ws:
            if id(w) not in cache:
                cache[id(w)] = WEIGHT_LANE_SPLIT(w)
        split = [cache[id(w)] for w in ws]
    else:
        split = None if WEIGHT_LANE_SPLIT is None else [WEIGHT_LANE_SPLIT(w) for w in ws]
    if split is not None and any(lanes is None for lanes in split):
        split = None
        cache = None
    n_all = sum(w.shape[-1] for w in ws)
    fits = not LANE_STACK_MAX_K_PER_N or lead.shape[-1] <= LANE_STACK_MAX_K_PER_N * n_all
    if LANE_STACK is not None and split is not None and fits:
        stacks = []
        for i, w in enumerate(ws):
            got = None if cache is None else cache.get(("stack", id(w)))
            if got is None:
                got = [ttnn.concat(list(split[i]), dim=0)]  # [8K, N]: lane r's rows at r * K
                if cache is not None:
                    cache[("stack", id(w))] = got
            stacks.append(got[0])
        xr = LANE_STACK(lead, len(split[0]))
        if xr is not None:
            outs = [_linear_mm(xr, st, LANE_STACK_FIDELITY)(xr) for st in stacks]
            ttnn.deallocate(xr)
            if cache is None:
                for st in stacks:
                    ttnn.deallocate(st)
                for lanes in split:
                    for t in lanes:
                        ttnn.deallocate(t)
            return outs
    if LANE_NSTACK is not None and split is not None:
        ys = []
        for i, w in enumerate(ws):
            got = None if cache is None else cache.get(("nstack", id(w)))
            if got is None:
                got = [ttnn.concat(list(split[i]), dim=1)]  # [K, 8N]: lane r's columns at r * N
                if cache is not None:
                    cache[("nstack", id(w))] = got
            ys.append(LANE_NSTACK(_linear_mm(lead, got[0])(lead), len(split[i])))
            if cache is None:
                ttnn.deallocate(got[0])
        if all(y is not None for y in ys):
            if cache is None:
                for lanes in split:
                    for t in lanes:
                        ttnn.deallocate(t)
            return ys
        raise RuntimeError("LANE_NSTACK refused an N-stacked lane product")
    # the lead limb, read by every lane product, staged in L1 once when it is small (the vision qkv 14.4 MB, proj
    # 17.3 MB per chip)
    vol = 2
    for d in lead.padded_shape:
        vol *= d
    src = ttnn.to_memory_config(lead, ttnn.L1_MEMORY_CONFIG) if vol <= 18 * 2**20 else lead
    for r, m in enumerate(_row_lane_masks(lead.device(), lead.shape[-1], ws[0].dtype)):
        for i, w in enumerate(ws):
            wr = ttnn.multiply(w, m) if split is None else split[i][r]  # 0 / 1: exact
            accs[i].push(_linear_mm(src, wr)(src))
            if cache is None:
                ttnn.deallocate(wr)
    if src is not lead:
        ttnn.deallocate(src)
    return [acc.value() for acc in accs]


def _guarded_sums(mms, parts, b_norms, lo_mms=None, nn_mms=None, ws=None, bias=None, bias_folded=None):
    """EXACT_MODE "guarded" for linears of ONE input: mms[i](p) = p @ w_i; parts = the input's bf16 limbs.
    The input side (each lane, the negated lead limb, its row norms) is formed once for all the weights,
    one lane at a time; each weight's own sums run in the same order as alone, so every output is the one
    a call for that weight alone would give. lo_mms: the matmuls for the trailing limb (default mms). ws: the
    weights themselves (for the weight-side lanes, WEIGHT_LANES)."""
    lo_mms = lo_mms or mms
    nn_mms = nn_mms or mms
    lead = parts[0]
    folded = [False, False]
    fold_lo = LANE_MASKED_LO and LINEAR_NO_GUARD and len(parts) == 2
    fold_b = bias if (fold_lo and LANE_MASKED_BIAS and bias_folded is not None) else None
    plain = PLAIN_OVER_WEIGHT_LANES and INPUT_LANES1 and LINEAR_NO_GUARD and len(parts) >= 2
    exs = None if plain else _weight_lane_sums(lead, ws, parts[1] if fold_lo else None, folded, fold_b)
    if bias_folded is not None:
        bias_folded[0] = folded[1]
    neg_lead = None
    if exs is None:
        accs = [_LaneAcc() for _ in mms]
        lane_mms = mms
        if INPUT_LANE_FIDELITY is not None and ws is not None and all(len(w.shape) == 2 for w in ws):
            lane_mms = [_linear_mm(lead, w, INPUT_LANE_FIDELITY) for w in ws]
        st_fused = None
        # (with 3 limbs -- the vision tower's -- the lead's plain product goes through the lane loop below and the
        # trailing limbs' products are added after it, as for lanes)
        lanes1 = INPUT_LANES1 and LINEAR_NO_GUARD and len(parts) >= 2
        if (
            not lanes1
            and LANES4_MSTACK is not None
            and INPUT_LANES_MSTACK is not None
            and INPUT_LANES4
            and LINEAR_NO_GUARD
            and len(parts) == 2
            and ws is not None
            and all(len(w.shape) == 2 for w in ws)
        ):
            st_fused = LANES4_MSTACK(lead, parts[1])
        if lanes1:
            lanes, neg_lead = [lead], None  # (the lead limb itself: owned by parts, never freed here)
            if INPUT_DROP_LO and ws is not None and all(len(w.shape) == 2 for w in ws):
                fid = INPUT_LANE_FIDELITY if INPUT_LANE_FIDELITY is not None else DN_FIDELITY
                exs = [_linear_mm(lead, w, fid)(lead) for w in ws]
                folded[0] = True  # (lo @ w left out on purpose: not added below either)
                lanes = []
        else:
            lanes, neg_lead = ([], None) if st_fused is not None else _lead_lanes(lead)
        if INPUT_LANES4 and LINEAR_NO_GUARD:
            # 4 lanes (j % 4 == r) as the 8 lanes' disjoint pairs r, r + 4 summed (exact): half the lane products
            l8 = list(lanes)
            if len(l8) == 8:
                lanes = []
                for r in range(4):
                    lanes.append(ttnn.add(l8[r], l8[r + 4]))
                    ttnn.deallocate(l8[r])
                    ttnn.deallocate(l8[r + 4])
            else:
                lanes = l8
        lanes = list(lanes)
        if st_fused is not None or (
            INPUT_LANES_MSTACK is not None
            and LINEAR_NO_GUARD
            and len(parts) == 2
            and ws is not None
            and all(len(w.shape) == 2 for w in ws)
            and 2 <= len(lanes) + 1 <= 6
        ):
            # the lanes and the lo limb stacked along M: ONE product per weight (the weight read once, not 5 times),
            # its row blocks summed left to right in float32 (INPUT_LANES_MSTACK, the C++ slab sum) -- the lo product
            # then runs at the lanes' fidelity and is not added again below
            k = lead.shape[-1]
            rows = 1
            for d in list(lead.shape)[:-1]:
                rows *= d
            if st_fused is not None:
                n_blk, st = 5, st_fused
            else:
                n_blk = len(lanes) + 1
                st = ttnn.concat([ttnn.reshape(t, (rows, k)) for t in lanes + [parts[1]]], dim=0)
                for t in lanes:
                    if t is not lead:
                        ttnn.deallocate(t)
            exs = []
            for i, w in enumerate(ws):
                # (the product configured for the stacked input's own shape, at the lanes' fidelity)
                y = _linear_mm(st, w, INPUT_LANE_FIDELITY if INPUT_LANE_FIDELITY is not None else DN_FIDELITY)(st)
                n = w.shape[-1]
                tot = INPUT_LANES_MSTACK(ttnn.reshape(y, (n_blk, rows, n)), n_blk)
                ttnn.deallocate(y)
                exs.append(ttnn.reshape(tot, list(lead.shape)[:-1] + [n]))
            ttnn.deallocate(st)
            folded[0] = True
            lanes = []
        for lane in lanes:
            for i, mm in enumerate(lane_mms):
                accs[i].push(mm(lane))
            if lane is not lead:
                ttnn.deallocate(lane)
        if not folded[0] or exs is None:
            exs = [acc.value() for acc in accs]
    if LINEAR_NO_GUARD:
        ys = []
        for i, mm in enumerate(mms):
            acc = _LaneAcc()
            acc.push(exs[i])
            exs[i] = None
            for part in parts[1:3] if not folded[0] else ():
                acc.push(lo_mms[i](part))
            for part in parts[3:]:
                acc.push(mm(part))
            ys.append(acc.value())
        return ys
    neg_lead = ttnn.neg(lead) if neg_lead is None else neg_lead
    a_norm = _norm_last(lead)
    ys = []
    for i, mm in enumerate(mms):
        dn = mm(lead)
        # the trailing limbs' first two products go into the fused tail; any further ones are added after it
        # (both at the trailing-limb fidelity: the third limb is ~2^-16 of x)
        rest = [lambda p=part, mm=lo_mms[i]: mm(p) for part in parts[1:3]]
        y = _guarded(exs[i], dn, nn_mms[i](neg_lead), a_norm, b_norms[i], *rest)
        exs[i] = None
        acc = _LaneAcc()
        acc.push(y)
        for part in parts[3:]:
            acc.push(mm(part))
        ys.append(acc.value())
    return ys


def _exact_sum(mm, parts):
    """median over LANE_PATTERNS of sum_{part, lane} mm(lane(part))."""
    ests = []
    for pattern in LANE_PATTERNS:
        y = None
        for part in parts:
            for lane in _lanes(part, pattern):
                t = mm(lane)
                y = t if y is None else ttnn.add(y, t)
        ests.append(y)
    return _median3(*ests)


_LINEAR_CONFIGS = {}


def _largest_divisor(n, cap, step=1):
    """Largest d <= cap dividing n with d % step == 0 (at least step)."""
    for d in range(min(n, cap), 0, -1):
        if n % d == 0 and d % step == 0:
            return d
    return step


def _small_linear_config(mt, kt, nt, grid):
    """1D config for a linear too narrow for the 2D blocks (the VAE's 96 -> 192 1x1 shortcut over 16384 voxels:
    K = 3, N = 6 tiles): the weight multicast to every core, the M tiles split evenly over the whole grid, the whole
    K in one step (the K order of each output tile unchanged). The auto pick ran it on 24 of the 64 cores. None
    unless M splits evenly and the blocks fit ~1000 KB of L1. A deep K (the denoiser's 3072 -> 32 shard: 96 tiles)
    takes the largest K step whose blocks fit instead."""
    cores = grid.x * grid.y
    if mt % cores or nt > 16:
        return None
    pcm = mt // cores

    def fits(bw):
        return 2 * (pcm * bw + bw * nt) * 2048 + pcm * nt * 4096 <= 1000 * 1024

    bw = kt if fits(kt) else next((d for d in range(kt, 0, -1) if kt % d == 0 and fits(d)), 0)
    if not bw:
        return None
    key = ("small", mt, kt, nt, grid.x, grid.y)
    if key not in _LINEAR_CONFIGS:
        sbw = _largest_divisor(nt, 4)
        _LINEAR_CONFIGS[key] = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            in0_block_w=bw,
            out_subblock_h=_largest_divisor(pcm, max(1, 4 // sbw)),
            out_subblock_w=sbw,
            per_core_M=pcm,
            per_core_N=nt,
            fuse_batch=True,
            fused_activation=None,
            mcast_in0=False,
        )
    return _LINEAR_CONFIGS[key]


# Round a prime / odd per-core tile count up to a nearby one with small factors when the grid rows / columns used
# stay the same (the LM's 245 row tiles: per_core_M 31 -> 32; gate/up's 296 column tiles: 37 -> 40). A prime per-core
# M forces out_block_h 1 and 1-row subblocks: every core then re-streams its weight block once per output tile row.
LINEAR_SMOOTH_PER_CORE = True


def _smooth_per_core(base, tiles):
    """For an odd base: the smallest c in [base, base + base // 4 + 1] that splits `tiles` over as many cores as base does, preferring
    a multiple of 8, then 4, then 2 (base itself when none does better)."""
    if base <= 2 or base % 2 == 0:  # (an even count already admits 2-row / 2-wide subblocks)
        return base
    used = -(-tiles // base)
    best, best_rank = base, (0 if base % 2 else 1) + (base % 4 == 0) + (base % 8 == 0)
    for c in range(base + 1, base + base // 4 + 2):
        if -(-tiles // c) != used:
            continue
        rank = (0 if c % 2 else 1) + (c % 4 == 0) + (c % 8 == 0)
        if rank > best_rank:
            best, best_rank = c, rank
    return best


def linear_program_config(x, w):
    """2D-multicast config for a batched float32-output linear x [..., M, K] @ w [K, N], or None (auto).

    The auto pick for these shapes is a 1D in0-multicast config with fuse_batch off: it loops over the
    batch and streams the whole weight from DRAM once per batch entry (LM gate/up at B=32: ~1.1 GB per
    matmul per chip), on the N/3 cores the N width fills. Folding the batch into M and multicasting both
    operands over the full grid reads each weight column block once per output block row; the per-core
    float32 output streams through L1 in out_block_h x out_block_w blocks. The K reduction runs in
    in0_block_w steps with float32 partials either way."""
    # tile layout pads every batch entry's rows to a tile, so the batch folds over the PADDED rows (a
    # 110-token text stream is 4 tile rows per sample either way)
    xs, ws = list(x.padded_shape), list(w.shape)
    if x.layout != ttnn.TILE_LAYOUT or len(ws) != 2 or xs[-1] % 32 or ws[-1] % 32:
        return None
    rows = 1
    for d in xs[:-1]:
        rows *= d
    mt, kt, nt = rows // 32, xs[-1] // 32, ws[-1] // 32
    if mt < 8 or kt < 4 or nt < 8:
        return _small_linear_config(mt, kt, nt, w.device().compute_with_storage_grid_size())
    grid = w.device().compute_with_storage_grid_size()
    key = (mt, kt, nt, grid.x, grid.y)
    if key not in _LINEAR_CONFIGS:
        gx, gy = grid.x, grid.y
        pcm = -(-mt // gy)
        pcn = -(-nt // gx)
        if LINEAR_SMOOTH_PER_CORE:
            pcm, pcn = _smooth_per_core(pcm, mt), _smooth_per_core(pcn, nt)
        even = pcn + (pcn % 2 if pcn > 1 else 0)  # an even width admits 2-wide subblocks
        # ... unless rounding it up leaves grid columns idle (the VAE's 384 -> 1152: 36 tiles on 6 of 8 columns)
        pcn = even if -(-nt // even) >= -(-nt // pcn) else pcn
        obw = _largest_divisor(pcn, 24)
        sbw = 2 if obw % 2 == 0 else 1
        # output block <= 120 float32 tiles (480 KB), height a multiple of the subblock height
        sbh_pref = 2 if sbw == 2 else 4
        obh = _largest_divisor(pcm, max(1, 120 // obw))
        sbh = _largest_divisor(obh, sbh_pref)
        if sbh * sbw > 4:
            sbh = 1
        bw = _largest_divisor(kt, 4)
        while bw > 1 and obw * bw * 2 * 2048 > 320 * 1024:  # double-buffered bf16 in1 block <= 320 KB
            bw = _largest_divisor(kt, bw - 1)
        # a deeper K step halves the float32 partial spill / reload per output block (packer_l1_acc is off)
        # when a >= 3-row output block still fits ~1000 KB of L1 beside the doubled operand blocks
        # when an output block of >= 4 x 4 tiles still fits ~1000 KB of L1 beside the doubled operand blocks
        if kt % 8 == 0:
            obw8 = _largest_divisor(pcn, 12, sbw)
            obh8 = _largest_divisor(pcm, max(1, (1000 * 1024 // 4096 - obw8 * 8) // (obw8 + 8)), sbh)
            if obh8 >= 4 and obw8 >= 4 and obh8 % sbh == 0 and obw8 % sbw == 0:
                obh, obw, bw = obh8, obw8, 8
        _LINEAR_CONFIGS[key] = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(gx, gy),
            in0_block_w=bw,
            out_subblock_h=sbh,
            out_subblock_w=sbw,
            out_block_h=obh,
            out_block_w=obw,
            per_core_M=pcm,
            per_core_N=pcn,
            transpose_mcast=False,
            fused_activation=None,
            fuse_batch=True,
        )
    return _LINEAR_CONFIGS[key]


# Optional kernel for the precise linears' products: LINEAR_KERNEL(p, w, fidelity) -> p @ w in float32, or None for
# a product it does not take.
LINEAR_KERNEL = None


def _linear_mm(x, w, fidelity=ttnn.MathFidelity.HiFi4):
    """p -> p @ w in float32 for the bf16 parts p of x (the precise linears' matmul)."""
    cfg = precise_config(fidelity)
    pc = linear_program_config(x, w)
    if pc is not None:  # the hand config's float32 output CB takes the K-step partials in L1 directly
        cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )

    def mm(p):
        y = None if LINEAR_KERNEL is None else LINEAR_KERNEL(p, w, fidelity)
        return (
            y if y is not None else ttnn.linear(p, w, compute_kernel_config=cfg, dtype=ttnn.float32, program_config=pc)
        )

    return mm


def _add_bias(y, bias):
    # bias added separately in float32 (the fused bias add of ttnn.linear rounds: 3.1e-4 -> 5.1e-4)
    return ttnn.add(y, ttnn.typecast(bias, ttnn.float32)) if bias is not None else y


def split_linears(x, ws, biases=None, compute_kernel_config=None, exact=True, limbs=2):
    """[split_linear(x, w, b) for w, b in zip(ws, biases)] (the same values), the input-side work of the
    guarded mode (limbs, lanes, negation, norms) done once for all of them -- e.g. an MLP's gate and up."""
    biases = biases or [None] * len(ws)
    if not (exact and EXACT_MODE == "guarded"):
        return [split_linear(x, w, b, compute_kernel_config, exact, limbs) for w, b in zip(ws, biases)]
    parts = split_bf16(x, limbs)
    lo_mms = [_linear_mm(x, w, LO_FIDELITY) for w in ws]
    nn_mms = [_linear_mm(x, w, NN_FIDELITY) for w in ws]
    ys = _guarded_sums(
        [_linear_mm(x, w, DN_FIDELITY) for w in ws], parts, [_col_norms(w) for w in ws], lo_mms, nn_mms, ws=ws
    )
    return [_add_bias(y, b) for y, b in zip(ys, biases)]


def split_linear(x, w, bias=None, compute_kernel_config=None, exact=True, limbs=2, parts=None):
    """float32 x @ bf16 w (+ bias) -> float32. x is carried as `limbs` bf16 parts (exact products). With
    exact=True the K reduction is the exact lane sum (see above); otherwise one matmul per part. parts: x's
    limbs already split (x is then only its shape)."""
    parts = split_bf16(x, limbs) if parts is None else tuple(parts)
    mm = _linear_mm(x, w)
    b_done = [False]
    if exact and EXACT_MODE == "guarded":
        y = _guarded_sums(
            [_linear_mm(x, w, DN_FIDELITY)],
            parts,
            [_col_norms(w)],
            [_linear_mm(x, w, LO_FIDELITY)],
            [_linear_mm(x, w, NN_FIDELITY)],
            ws=[w],
            bias=bias,
            bias_folded=b_done,
        )[0]
        if b_done[0]:
            return y
    elif exact:
        y = _exact_sum(mm, parts)
    else:
        y = None
        for part in parts:
            t = mm(part)
            y = t if y is None else ttnn.add(y, t)
    return _add_bias(y, bias)


# Optional fused kernel for the vision attention's padded rotary embedding: ROPE_PAD(t, cos, sin, d) ->
# add(multiply(t, cos), multiply(rotate_half_padded(t, d), sin)) bit-identical (in DRAM), or None.
ROPE_PAD = None


def rotate_half(t):
    """HF rotate_half(x) = cat(-x[..., D/2:], x[..., :D/2]) by slicing (exact; the x @ R form rounds)."""
    shape = list(t.shape)
    half = shape[-1] // 2
    lo_end = shape[:-1] + [half]
    x1 = ttnn.slice(t, [0] * len(shape), lo_end)
    x2 = ttnn.slice(t, [0] * (len(shape) - 1) + [half], shape)
    return ttnn.concat([ttnn.neg(x2), x1], dim=-1)


def rotate_half_padded(t, d):
    """rotate_half over the first d columns of t (the rest zero, kept zero): cat(-x[d/2:d], x[:d/2], x[d:])."""
    shape = list(t.shape)
    half = d // 2
    z = [0] * len(shape)
    x1 = ttnn.slice(t, z, shape[:-1] + [half])
    x2 = ttnn.slice(t, z[:-1] + [half], shape[:-1] + [d])
    x3 = ttnn.slice(t, z[:-1] + [d], shape)
    return ttnn.concat([ttnn.neg(x2), x1, x3], dim=-1)


# Optional program-config hook for split_matmul's batched products: BMM_CONFIG(p, q, transpose_b) -> a program
# config for p @ q (q transposed when transpose_b), or None (auto).
BMM_CONFIG = None
# Optional kernel for split_matmul's batched products: BMM_KERNEL(p, q, transpose_b) -> p @ q in float32, or None.
BMM_KERNEL = None
# Optional kernel for the vision head split: HEADS_KERNEL(qkv, heads, memory_config) -> (q, k, v) as
# nlp_create_qkv_heads (num_kv_heads = heads, no k transpose) returns them, or None.
HEADS_KERNEL = None
_BMM_CONFIGS = {}


def bmm_program_config(p, q, transpose_b=False):
    """Full-grid config for a batched bf16 product p [..., M, K] @ q [..., K, N] (q [..., N, K] if transpose_b)
    with float32 output: one batch entry's whole M x N output block per work unit, spread over the whole grid,
    and the whole K in one step (the K reduction order of each output tile is unchanged). The auto pick for
    the vision attention products (32 images x 4 heads, 352 tokens) used 36 / 18 of the 64 cores. None when
    the shape does not suit it."""
    ps, qs = list(p.padded_shape), list(q.padded_shape)
    if len(ps) < 3 or ps[:-2] != qs[:-2] or ps[-1] % 32 or ps[-2] % 32:
        return None
    mt, kt = ps[-2] // 32, ps[-1] // 32
    nt = (qs[-2] if transpose_b else qs[-1]) // 32
    batch = 1
    for d in ps[:-2]:
        batch *= d
    grid = q.device().compute_with_storage_grid_size()
    cores = grid.x * grid.y

    def fits(m):  # double-buffered bf16 operand blocks + the float32 output block within ~1 MB of L1
        return 2 * (m * kt + kt * nt) * 2048 + m * nt * 4096 <= 1000 * 1024

    # one batch entry's whole M per work unit; with fewer entries than cores (the LM's 32 sequences x 1 kv head,
    # M = 7 heads x 192 tokens) the widest M block that still gives every core a unit. The M-split units must be a
    # whole number of waves over the cores: 16 entries x 6 blocks = 96 units on 64 cores computed the first wave's
    # entries wrong, and 16 x 3 = 48 units computed every entry wrong, so other batches keep the auto config.
    pcm = (
        mt
        if batch >= cores
        else next((d for d in range(mt, 0, -1) if mt % d == 0 and batch * (mt // d) % cores == 0), 0)
    )
    if not pcm or not fits(pcm):
        return None
    key = (mt, kt, nt, pcm, grid.x, grid.y)
    if key not in _BMM_CONFIGS:
        sbw = _largest_divisor(nt, 4)
        sbh = _largest_divisor(pcm, max(1, 4 // sbw))
        _BMM_CONFIGS[key] = ttnn.MatmulMultiCoreReuseProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            in0_block_w=kt,
            out_subblock_h=sbh,
            out_subblock_w=sbw,
            per_core_M=pcm,
            per_core_N=nt,
        )
    return _BMM_CONFIGS[key]


# split_matmul with b_rep > 1 and no batched kernel: a's b_rep entries per b entry as ONE entry of b_rep x M rows
# against b's entry (no repeat of b). Off by default; the pipeline's hooks switch it on.
B_REP_FOLD = False


def _repeat_entries(t, rep):
    """[E, 1, R, C] -> [E * rep, 1, R, C]: each entry rep times in a row (entry e of the result is entry e // rep)."""
    e, _, r, c = t.shape
    return ttnn.reshape(ttnn.repeat(ttnn.reshape(t, (e, 1, r, c)), ttnn.Shape([1, rep, 1, 1])), (e * rep, 1, r, c))


def split_matmul(a, b, transpose_b=False, compute_kernel_config=None, exact=True, limbs=2, b_rep=1, b_pre=None):
    """float32 a @ float32 b over bf16 limbs of both operands, keeping the limb products whose order
    (i + j) is below `limbs` (2 limbs: ah.bh + ah.bl + al.bh; 3 limbs: six terms, ~float32). With
    exact=True each term's K reduction is the exact lane sum (the lanes mask a's last dim). b_rep: b holds one
    entry per b_rep consecutive entries of a (a's entry e uses b's entry e // b_rep) -- never materialised when the
    batched kernel takes it. b_pre: (b's limbs, b's column norms) formed earlier (b itself then unused: None)."""
    cfg = precise_config()
    if QK1_KCAT is not None and b_pre is None and _qk1_kcat_applies(a, b, transpose_b, exact, limbs, b_rep):
        # (the one-product QK^T's K-concatenated operands from the split directly; the keys' side cached per b)
        y = _qk1_kcat(a, b, B_SIDE_CACHE is not None)
        if y is not None:
            return y
    keep_b = False
    if B_SIDE_CACHE is not None and b_pre is None and b is not None and exact and EXACT_MODE == "guarded":
        ent = B_SIDE_CACHE.get(("b", id(b), transpose_b, limbs))
        if ent is None or ent[0] is not b:
            # (with LAZY_B_NORMS the column norms are formed only by a path that reads them: the guarded tail; the
            # one-product unguarded QK^T never does)
            ent = (b, split_bf16(b, limbs), None if LAZY_B_NORMS else _col_norms(b, transpose_b, cache=False))
            B_SIDE_CACHE[("b", id(b), transpose_b, limbs)] = ent
        b_pre, keep_b = (ent[1], ent[2]), True
    pa_all = split_bf16(a, limbs)
    pb_all = split_bf16(b, limbs) if b_pre is None else b_pre[0]
    terms = [
        (pa_all[i], pb_all[j])
        for i in range(limbs)
        for j in range(limbs)
        if i + j < limbs and not (transpose_b and limbs == 3 and (i, j) in QK_DROP_TERMS)
    ]

    reps = {}  # (each b operand's entries repeated once per call, not once per product: the lanes share one b limb)

    def mm(p, q):
        y = None
        if BMM_KERNEL is not None:
            y = BMM_KERNEL(p, q, transpose_b) if b_rep == 1 else BMM_KERNEL(p, q, transpose_b, b_rep=b_rep)
        if y is not None:
            return y
        if b_rep > 1 and B_REP_FOLD:
            # a's b_rep consecutive entries share b's entry: view them as ONE entry of b_rep x M rows (a free view for
            # tile-aligned M) against b's entry itself -- no b_rep-fold copy of b
            sp, sq = list(p.shape), list(q.shape)
            if (
                len(sp) == 4
                and len(sq) == 4
                and sp[1] == 1
                and sq[1] == 1
                and sp[0] == sq[0] * b_rep
                and sp[2] % 32 == 0
            ):
                pf = ttnn.reshape(p, (sq[0], 1, b_rep * sp[2], sp[3]))
                yf = ttnn.matmul(
                    pf,
                    q,
                    transpose_b=transpose_b,
                    compute_kernel_config=cfg,
                    dtype=ttnn.float32,
                    program_config=None if BMM_CONFIG is None else BMM_CONFIG(pf, q, transpose_b),
                )
                return ttnn.reshape(yf, (sp[0], 1, sp[2], yf.shape[-1]))
        if b_rep > 1:
            ent = reps.get(id(q))
            if ent is None or ent[0] is not q:
                ent = (q, _repeat_entries(q, b_rep))
                reps[id(q)] = ent
            q = ent[1]
        return ttnn.matmul(
            p,
            q,
            transpose_b=transpose_b,
            compute_kernel_config=cfg,
            dtype=ttnn.float32,
            program_config=None if BMM_CONFIG is None else BMM_CONFIG(p, q, transpose_b),
        )

    if not exact:
        y = None
        for pa, pb in terms:
            t = mm(pa, pb)
            y = t if y is None else ttnn.add(y, t)
        return y
    if EXACT_MODE == "guarded":
        return _guarded_terms(
            mm, terms, a, b, transpose_b, b_rep=b_rep, b_norm=None if b_pre is None else b_pre[1], keep_b=keep_b
        )
    ests = []
    for pattern in LANE_PATTERNS:
        y = None
        for pa, pb in terms:
            for lane in _lanes(pa, pattern):
                t = mm(lane, pb)
                y = t if y is None else ttnn.add(y, t)
        ests.append(y)
    return _median3(*ests)


def onehot_matmul(a, b, limbs=2):
    """split_matmul(a, b, limbs=limbs) for a 0/1 matrix a with at most one 1 per row (a row selection: the
    vision token permutations). Each output entry is then one product, exact in any accumulation order, so the
    exact lanes and the guard return its value unchanged: a's single bf16 limb against each of b's limbs, summed
    in order (b's limbs, as the guarded sum adds them) -- the same value from `limbs` dense matmuls."""
    cfg = precise_config()
    a = a if a.dtype == ttnn.bfloat16 else ttnn.typecast(a, ttnn.bfloat16)  # 0 / 1: exact
    acc = _LaneAcc()
    for part in split_bf16(b, limbs):
        pc = None if BMM_CONFIG is None else BMM_CONFIG(a, part)
        acc.push(ttnn.matmul(a, part, compute_kernel_config=cfg, dtype=ttnn.float32, program_config=pc))
    return acc.value()


B_LIMB_L1 = False
# The batch (entries) from which B_LIMB_L1 stages the lead b limb in L1.
B_LIMB_L1_MIN_BATCH = 64


# Optional fused kernel for the weight-side lane split: B_LANE_SPLIT(w2d) -> the 8 strided-lane row-masked copies of a
# bf16 [K, N] tile tensor (guard_kernel.weight_lanes), or None.
B_LANE_SPLIT = None


def _b_side_lanes(pa, pb, transpose_b):
    """The 8 exact lanes of a batched product formed on b's K rows instead of a's K columns, when b is the smaller
    operand (a [..., M, K] @ b [..., K, N] with N < M); None otherwise."""
    if B_LANE_SPLIT is None or transpose_b:
        return None
    sa, sb = list(pa.padded_shape), list(pb.padded_shape)
    if len(sb) < 3 or sb[-1] >= sa[-2] or sb[-2] % 32 or list(pb.shape) != sb:
        return None
    rows = 1
    for d in sb[:-1]:
        rows *= d
    lanes = B_LANE_SPLIT(ttnn.view(pb, (rows, sb[-1])))  # K % 32 == 0: row r's lane is r % 8 in every entry
    return None if lanes is None else [ttnn.view(t, sb) for t in lanes]


def _b_side(keep_b, tag, key, make):
    """make() -- or, with keep_b (b's limbs come from B_SIDE_CACHE), its value cached there under (tag, key) for the
    rest of the owner's row chunks. Returns (value, cached): a cached value is freed by the cache's owner."""
    if not keep_b or B_SIDE_CACHE is None:
        return make(), False
    k = (tag,) + tuple(id(t) for t in key)
    ent = B_SIDE_CACHE.get(k)
    if ent is None or any(x is not y for x, y in zip(ent[0], key)):
        ent = (tuple(key), make())
        B_SIDE_CACHE[k] = ent
    return ent[1], True


def free_b_side(cache):
    """Free what a B_SIDE_CACHE dict holds (b's limbs, norms, repeated / K-concatenated limbs; never b itself)."""
    for k, ent in cache.items():
        vals = [ent[1], ent[2]] if k[0] == "b" else [ent[1]]
        held = ent[0] if k[0] == "b" else None
        for v in vals:
            for t in v if isinstance(v, (tuple, list)) else (v,):
                if t is not None and t is not held:
                    ttnn.deallocate(t)
    cache.clear()


def _unguarded_qk(stacked, pa0, pb0, rest, keep):
    """QK_NO_GUARD: [lanes | rest a limbs] @ [K-repeated lead | rest b limbs]^T as one float32 product (transpose_b,
    single-entry b: the K-stacked path's shapes); the b side is cached across query chunks."""
    xs, _ = stacked
    n_lanes = len(_lane_masks(pa0.device(), pa0.shape[-1], pa0.dtype, "strided"))
    rest_b = [pb for _, pb in rest]

    def _kr_fold():
        kr = LANE_STACK(pb0, n_lanes)
        y = ttnn.concat([kr] + rest_b, dim=-1)
        ttnn.deallocate(kr)
        return y

    kr2, kr2_kept = _b_side(keep, "kr_fold", [pb0] + rest_b, _kr_fold)
    xs2 = ttnn.concat([xs] + [pa for pa, _ in rest], dim=-1)
    ttnn.deallocate(xs)
    pc = None if BMM_CONFIG is None else BMM_CONFIG(xs2, kr2, True)
    y = ttnn.matmul(
        xs2,
        kr2,
        transpose_b=True,
        compute_kernel_config=precise_config(QK_STACK_FIDELITY),
        dtype=ttnn.float32,
        program_config=pc,
    )
    ttnn.deallocate(xs2)
    if not kr2_kept:
        ttnn.deallocate(kr2)
    return y


def _unguarded_qk1(pa0, pb0, rest, keep):
    """_unguarded_qk with NO exact lanes: [a's lead | rest a limbs] @ [b's lead | rest b]^T as one product."""
    if QK1_DROP_REST is not None and len(rest) > 1:  # (one trailing limb term dropped: K one D narrower)
        rest = [t for i, t in enumerate(rest) if i != QK1_DROP_REST]
    rest_b = [pb for _, pb in rest]
    kr2, kr2_kept = _b_side(keep, "kr_fold1", [pb0] + rest_b, lambda: ttnn.concat([pb0] + rest_b, dim=-1))
    xs2 = ttnn.concat([pa0] + [pa for pa, _ in rest], dim=-1)
    if QK_TTL is not None:  # the product as one tt-lang pass against the keys' side transposed (once per attention)
        held = []

        def _krt():
            krt, krt_kept = _b_side(keep, "kr_fold1_t", [kr2], lambda: ttnn.transpose(kr2, -2, -1))
            if not krt_kept:
                held.append(krt)
            return krt

        y = QK_TTL(xs2, kr2, _krt)
        for t in held:
            ttnn.deallocate(t)
        if y is not None:
            ttnn.deallocate(xs2)
            if not kr2_kept:
                ttnn.deallocate(kr2)
            return y
    pc = None if BMM_CONFIG is None else BMM_CONFIG(xs2, kr2, True)
    y = ttnn.matmul(
        xs2,
        kr2,
        transpose_b=True,
        compute_kernel_config=precise_config(QK_STACK_FIDELITY),
        dtype=ttnn.float32,
        program_config=pc,
    )
    ttnn.deallocate(xs2)
    if not kr2_kept:
        ttnn.deallocate(kr2)
    return y


def _qk1_kcat_applies(a, b, transpose_b, exact, limbs, b_rep):
    """split_matmul(a, b, transpose_b=True, exact, limbs=2) would reach _unguarded_qk1 with its trailing term a1 x b0
    dropped (QK1_DROP_REST == 1): the product [a0 | a0] @ [b0 | b1]^T (see _guarded_terms / _unguarded_qk4)."""
    if not (exact and EXACT_MODE == "guarded" and transpose_b and limbs == 2 and b_rep == 1 and b is not None):
        return False
    if not (QK_LANES4 and QK_LANES1 and QK_NO_GUARD and REST_KCAT and LANE_STACK is not None and QK1_DROP_REST == 1):
        return False
    if QK_STACK_FIDELITY == ttnn.MathFidelity.HiFi4 and not QK_NO_GUARD_HIFI4:
        return False
    return a.shape[-1] % 32 == 0 and b.shape[-1] == a.shape[-1]


def _qk1_kcat(a, b, keep):
    """_unguarded_qk1's product with its K-concatenated operands written directly by the limb split (QK1_KCAT):
    [a0 | a0] and [b0 | b1] (the latter cached per b with keep) -- the same bytes as split + concat. None (nothing
    formed) when the kernel does not take a or b."""
    a32 = a if a.dtype == ttnn.float32 else ttnn.typecast(a, ttnn.float32)
    b32 = b if b.dtype == ttnn.float32 else ttnn.typecast(b, ttnn.float32)
    if keep and B_SIDE_CACHE is not None:
        kr2, kr2_kept = _b_side(True, "kcat_hl", [b], lambda: QK1_KCAT(b32, "hl"))
        if kr2 is None:
            B_SIDE_CACHE.pop(("kcat_hl", id(b)), None)
            return None
    else:
        kr2, kr2_kept = QK1_KCAT(b32, "hl"), False
        if kr2 is None:
            return None
    xs2 = QK1_KCAT(a32, "hh")
    if xs2 is None:
        if not kr2_kept:
            ttnn.deallocate(kr2)
        return None
    if QK_TTL is not None:  # (as _unguarded_qk1)
        held = []

        def _krt():
            krt, krt_kept = _b_side(keep, "kr_fold1_t", [kr2], lambda: ttnn.transpose(kr2, -2, -1))
            if not krt_kept:
                held.append(krt)
            return krt

        y = QK_TTL(xs2, kr2, _krt)
        for t in held:
            ttnn.deallocate(t)
        if y is not None:
            ttnn.deallocate(xs2)
            if not kr2_kept:
                ttnn.deallocate(kr2)
            return y
    pc = None if BMM_CONFIG is None else BMM_CONFIG(xs2, kr2, True)
    y = ttnn.matmul(
        xs2,
        kr2,
        transpose_b=True,
        compute_kernel_config=precise_config(QK_STACK_FIDELITY),
        dtype=ttnn.float32,
        program_config=pc,
    )
    ttnn.deallocate(xs2)
    if not kr2_kept:
        ttnn.deallocate(kr2)
    return y


def _unguarded_qk4(pa0, pb0, rest, keep):
    """_unguarded_qk with 4 exact lanes: [4 lanes of a's lead | rest a limbs] @ [b's lead x4 along K | rest b]^T."""
    if QK_LANES1:
        return _unguarded_qk1(pa0, pb0, rest, keep)
    lanes = [ttnn.multiply(pa0, m) for m in _qk_masks4(pa0.device(), pa0.shape[-1], pa0.dtype)]
    rest_b = [pb for _, pb in rest]

    def _kr_fold():
        kr = LANE_STACK(pb0, 4)
        y = ttnn.concat([kr] + rest_b, dim=-1)
        ttnn.deallocate(kr)
        return y

    kr2, kr2_kept = _b_side(keep, "kr_fold4", [pb0] + rest_b, _kr_fold)
    xs2 = ttnn.concat(lanes + [pa for pa, _ in rest], dim=-1)
    for t in lanes:
        ttnn.deallocate(t)
    pc = None if BMM_CONFIG is None else BMM_CONFIG(xs2, kr2, True)
    y = ttnn.matmul(
        xs2,
        kr2,
        transpose_b=True,
        compute_kernel_config=precise_config(QK_STACK_FIDELITY),
        dtype=ttnn.float32,
        program_config=pc,
    )
    ttnn.deallocate(xs2)
    if not kr2_kept:
        ttnn.deallocate(kr2)
    return y


def _guarded_terms(mm, terms, a, b, transpose_b, b_rep=1, b_norm=None, keep_b=False):
    """EXACT_MODE "guarded" for a @ b over limb terms: the leading term (hi x hi) exact-lane and guarded,
    the rest dense. The bound uses the float32 operands' norms (not cached: b is an activation)."""
    (pa0, pb0), rest = terms[0], terms[1:]
    k = pa0.shape[-1]
    if LANE_SPLIT is not None and k % 32:
        # a K that is not tile-aligned (the vision head dim, 80) is zero-padded on both lead limbs: zero terms add
        # nothing (the matmul already took the tile padding as zeros) and the one-pass lane split then takes them
        kp = -(-k // 32) * 32
        pad_a = [(0, 0)] * (len(pa0.shape) - 1) + [(0, kp - k)]
        pad_b = [(0, 0)] * (len(pb0.shape) - 1) + [(0, kp - k)] if transpose_b else None
        if not transpose_b:
            pad_b = [(0, 0)] * (len(pb0.shape) - 2) + [(0, kp - k), (0, 0)]
        pa0, pb0 = ttnn.pad(pa0, pad_a, 0.0), ttnn.pad(pb0, pad_b, 0.0)
    # the lead b limb is read by all ten lane / dense / negated products: from an L1 copy when it is small and
    # the batch fills the grid (the vision attention's 32 images x 4 heads; the LM's 32 x 1 measured slower)
    shape = list(pb0.padded_shape)
    vol, batch = 2, 1
    for d in shape:
        vol *= d
    for d in shape[:-2]:
        batch *= d
    small = vol <= 16 * 2**20 and batch >= B_LIMB_L1_MIN_BATCH
    pb0_l1 = ttnn.to_memory_config(pb0, ttnn.L1_MEMORY_CONFIG) if B_LIMB_L1 and small else pb0
    acc = _LaneAcc()
    b_lanes = _b_side_lanes(pa0, pb0, transpose_b)
    if b_lanes is not None:
        # the exact lanes on the smaller operand's K rows (the vision P @ V: V is 3.7x smaller than the probs):
        # lane r = a @ (b with only lane r's K rows) -- the same nonzero terms in every tile product
        ar = LANE_STACK(pa0, len(b_lanes)) if B_LANE_KSTACK and LANE_STACK is not None else None
        if ar is not None:
            bl = ttnn.concat(b_lanes, dim=-2)
            for lane in b_lanes:
                ttnn.deallocate(lane)
            acc.push(mm(ar, bl))
            ttnn.deallocate(ar)
            ttnn.deallocate(bl)
        else:
            for lane in b_lanes:
                acc.push(mm(pa0, lane))
                ttnn.deallocate(lane)
        neg0 = None
    else:
        stacked = None
        if (
            QK_LANES4
            and QK_NO_GUARD
            and REST_KCAT
            and LANE_STACK is not None
            and transpose_b
            and b_rep == 1
            and len(rest) > 1
            and pa0.shape[-1] % 32 == 0
            and (QK_STACK_FIDELITY != ttnn.MathFidelity.HiFi4 or QK_NO_GUARD_HIFI4)
        ):
            return _unguarded_qk4(pa0, pb0, rest, keep_b and pb0 is terms[0][1])
        # (a repeated b -- b_rep > 1 -- takes the K-stack too when its product goes through mm, which repeats b once)
        if (
            LANE_KSTACK is not None
            and LANE_STACK is not None
            and transpose_b
            and (b_rep == 1 or QK_STACK_FIDELITY == ttnn.MathFidelity.HiFi4)
        ):
            stacked = LANE_KSTACK(pa0)
        if (
            stacked is not None
            and QK_NO_GUARD
            and REST_KCAT
            and len(rest) > 1
            and (QK_STACK_FIDELITY != ttnn.MathFidelity.HiFi4 or QK_NO_GUARD_HIFI4)
        ):
            return _unguarded_qk(stacked, pa0, pb0, rest, keep_b and pb0 is terms[0][1])
        if stacked is not None:
            xs, neg0 = stacked
            n_lanes = len(_lane_masks(pa0.device(), pa0.shape[-1], pa0.dtype, "strided"))
            # (a padded lead limb is formed per call: cached only when it is the cached limb itself)
            kr, kr_kept = _b_side(keep_b and pb0 is terms[0][1], "kr", (pb0,), lambda: LANE_STACK(pb0, n_lanes))
            if QK_STACK_FIDELITY != ttnn.MathFidelity.HiFi4:
                pc = None if BMM_CONFIG is None else BMM_CONFIG(xs, kr, True)
                acc.push(
                    ttnn.matmul(
                        xs,
                        kr,
                        transpose_b=True,
                        compute_kernel_config=precise_config(QK_STACK_FIDELITY),
                        dtype=ttnn.float32,
                        program_config=pc,
                    )
                )
            else:
                acc.push(mm(xs, kr))
            ttnn.deallocate(xs)
            if not kr_kept:
                ttnn.deallocate(kr)
        else:
            y = None
            if LANE_MASKED_BMM is not None and not transpose_b:
                y = LANE_MASKED_BMM(pa0, pb0_l1, b_rep)
            if y is not None:
                acc.push(y)
                neg0 = None
            else:
                lanes, neg0 = _lead_lanes(pa0)
                for lane in lanes:
                    acc.push(mm(lane, pb0_l1))
                    ttnn.deallocate(lane)
    ex = acc.value()
    dn = mm(pa0, pb0_l1)
    kcat = REST_KCAT and transpose_b and b_rep == 1 and len(rest) > 1
    if kcat:
        # every trailing limb term is only added after the guard, so they are ONE product over the K-concatenated
        # limbs ([a_i | ...] @ [b_j | ...]^T): one float32 output instead of len(rest), summed in the matmul's fp32 DST
        def _kcat_rest():
            ac = ttnn.concat([pa for pa, _ in rest], dim=-1)
            bc, bc_kept = _b_side(
                keep_b, "kcat", [pb for _, pb in rest], lambda: ttnn.concat([pb for _, pb in rest], dim=-1)
            )
            r = mm(ac, bc)
            ttnn.deallocate(ac)
            if not bc_kept:
                ttnn.deallocate(bc)
            return r

        first = [_kcat_rest]
    else:
        first = [lambda pa=pa, pb=pb: mm(pa, pb) for pa, pb in rest[:2]]
    if GUARD_NO_NN and GUARD_TAIL_NORMS is not None:
        nn = None
    else:
        neg0 = ttnn.neg(pa0) if neg0 is None else neg0
        nn = mm(neg0, pb0_l1)
    if pb0_l1 is not pb0:
        ttnn.deallocate(pb0_l1)
    if b_norm is None:
        b_norm = _col_norms(b, transpose_b, cache=False)
        if keep_b and LAZY_B_NORMS:  # (formed once per cached b: kept with its limbs for the next row chunks)
            for ck, ent in list(B_SIDE_CACHE.items()):
                if ck[:3] == ("b", id(b), transpose_b) and ent[0] is b and ent[2] is None:
                    B_SIDE_CACHE[ck] = (ent[0], ent[1], b_norm)
    if b_rep > 1:  # b's per-entry norms to a's entries (small)
        b_norm = _repeat_entries(b_norm, b_rep)
    y = _guarded(ex, dn, nn, _norm_last(a), b_norm, *first)
    # the further terms (3 limbs: three more) summed after it, in order, through the lane-sum pass
    if kcat:
        return y
    acc = _LaneAcc()
    acc.push(y)
    for pa, pb in rest[2:]:
        acc.push(mm(pa, pb))
    return acc.value()


def pad_rows(array, s_pad):
    out = np.zeros((s_pad,) + array.shape[1:], dtype=np.float32)
    out[: array.shape[0]] = array
    return out


# softmax_f32's exp(s - max) as the subtract's post-activation: one pass over the scores, not two.
SOFTMAX_FUSED_EXP = True


def softmax_f32(scores, compute_kernel_config=None):
    """float32 softmax along the last dim, written out rather than fused: the fused op mis-scales some
    masked window rows (one token of block 12 measured 6.7% off with exact inputs). Both precise paths
    and the segmented one take it from here so the three cannot drift apart."""
    mx = ttnn.max(scores, dim=-1, keepdim=True)
    if SOFTMAX_FUSED_EXP:  # exp(s - max) in the subtract's own pass (exp_tile<0>, ttnn.exp's exact exp)
        e = ttnn.subtract(scores, mx, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.EXP, 0.0)])
    else:
        e = ttnn.exp(ttnn.subtract(scores, mx))
    return ttnn.divide(e, ttnn.sum(e, dim=-1, keepdim=True, compute_kernel_config=compute_kernel_config))


class TtVisionAttention:
    def __init__(self, device, torch_module):
        self.device = device
        _, self.tp = mesh_shape(device)
        self.num_heads = int(torch_module.num_heads)
        dim = torch_module.qkv.in_features
        self.dim = dim
        self.head_dim = dim // self.num_heads
        assert self.num_heads % self.tp == 0, f"{self.num_heads} heads not divisible by TP={self.tp}"
        self.local_heads = self.num_heads // self.tp
        self.scale = 1.0 / math.sqrt(self.head_dim)
        H, D, hp = self.num_heads, self.head_dim, self.local_heads

        w = torch_module.qkv.weight.detach().float()  # [3*C, C] rows = [q | k | v], each head-major
        b = torch_module.qkv.bias.detach().float()
        wq, wk, wv = (t.reshape(H, D, dim) for t in w.split(dim, dim=0))
        bq, bk, bv = (t.reshape(H, D) for t in b.split(dim, dim=0))
        # Regroup so chip d's contiguous column block is [q_d | k_d | v_d] for its heads.
        w_blocks, b_blocks = [], []
        for d in range(self.tp):
            sl = slice(d * hp, (d + 1) * hp)
            w_blocks += [wq[sl].reshape(-1, dim), wk[sl].reshape(-1, dim), wv[sl].reshape(-1, dim)]
            b_blocks += [bq[sl].reshape(-1), bk[sl].reshape(-1), bv[sl].reshape(-1)]
        wqkv_t = torch.cat(w_blocks, dim=0).t().contiguous()  # [C, 3*C] column-parallel
        bqkv = torch.cat(b_blocks, dim=0).reshape(1, 1, 1, -1)
        self.wqkv = upload(device, wqkv_t, mapper=shard_mapper(device, -1))
        self.bqkv = upload(device, bqkv, mapper=shard_mapper(device, -1))
        # precise: every head's D columns (q, k, v) and proj rows zero-padded to a tile multiple Dp, so the head
        # split / merge are the tile-aligned head kernels (the ragged D = 80 took a ~2.3 ms re-tiling reshape per
        # q / k / v / output per layer) and the P @ V products take the fused guard tail; the zero columns add
        # nothing to any product
        Dp = -(-D // 32) * 32
        self.head_dim_pad = Dp

        def _pad_heads(t, axis):  # t's `axis` = (..., heads, D) groups -> (..., heads, Dp), zeros (host numpy)
            sh = list(t.shape)
            n = sh[axis] // D
            a = t.numpy().reshape(sh[:axis] + [n, D] + sh[axis + 1 :])
            widths = [(0, 0)] * (axis + 1) + [(0, Dp - D)] + [(0, 0)] * (len(sh) - axis - 1)
            return torch.from_numpy(np.pad(a, widths).reshape(sh[:axis] + [n * Dp] + sh[axis + 1 :]).copy())

        self.wqkv_p = upload(device, _pad_heads(wqkv_t, 1), mapper=shard_mapper(device, -1))
        self.bqkv_p = upload(device, _pad_heads(bqkv, 3), mapper=shard_mapper(device, -1))
        wproj_t = torch_module.proj.weight.detach().float().t().contiguous()  # [H*D, C] rows head-major
        self.wproj_p = upload(device, _pad_heads(wproj_t, 0), mapper=shard_mapper(device, 0))
        self.wproj_cols_p = upload(device, _pad_heads(wproj_t, 0), mapper=shard_mapper(device, -1))
        self._tables_p = {}
        self.head_pad = True
        # proj: row-parallel -- input rows are head-major, so chip d's rows match its local heads.
        self.wproj = upload(
            device, torch_module.proj.weight.detach().float().t().contiguous(), mapper=shard_mapper(device, 0)
        )
        self.bproj = upload(device, torch_module.proj.bias.detach().float().reshape(1, 1, 1, -1))
        # proj column-parallel too (precise path): every chip takes the gathered heads and forms its output
        # columns over the whole K, so no float32 partial sums cross the TP axis
        self.wproj_cols = upload(
            device, torch_module.proj.weight.detach().float().t().contiguous(), mapper=shard_mapper(device, -1)
        )
        # rotate_half(x) == x @ R
        half = D // 2
        r = np.zeros((D, D), dtype=np.float32)
        r[np.arange(half) + half, np.arange(half)] = -1.0
        r[np.arange(half), np.arange(half) + half] = 1.0
        self.rot = upload(device, r.reshape(1, 1, D, D))
        self.compute_cfg = hifi4_config()
        # precise: q/k/v, RoPE, scores and softmax in float32, output projection in float32 with an exact
        # TP reduce (the bf16 path loses PCC over 32 blocks x 324 tokens; see forward_padded).
        self.precise = False

    def rope_tables(self, cos, sin, s_pad):
        """Host cos/sin [S, D] -> padded [1, 1, s_pad, D] device tables."""
        D = self.head_dim
        cos = pad_rows(np.asarray(cos, dtype=np.float32), s_pad).reshape(1, 1, s_pad, D)
        sin = pad_rows(np.asarray(sin, dtype=np.float32), s_pad).reshape(1, 1, s_pad, D)
        return upload(self.device, cos), upload(self.device, sin)

    def _attend_by_segments(self, q, k, v, plan, score_mm, soft, out_mm, v_prep=None):
        """probs @ v over `plan`'s row chunks, concatenated and padded back to the sequence.

        The whole-sequence form holds [N, heads, s_pad, s_pad] scores; this holds one chunk's worth. The
        result is the same tensor: the softmax is taken along a row, so a row's probabilities depend on
        its own scores and on nothing above or below it, and every column that chunk leaves out is a
        column `plan` says that row masks away.

        score_mm(q_chunk, k_chunk) -> chunk scores, soft(scores) -> probabilities, out_mm(probs, value)
        -> that chunk's output rows, and v_prep(v_chunk) -> whatever out_mm takes as its value argument
        (the chunk's own, since a value reduction over keys is a reduction over the chunk's keys only).

        Rows beyond `plan.s` are not computed. They are keys no real row attends to -- every mask this
        tower builds masks the padded columns out of every real row -- so what the tower carries there
        cannot reach an output, and the rows are sliced away before it returns."""
        n, hp, s_pad, dim = q.shape[0], q.shape[1], q.shape[-2], q.shape[-1]
        vd = v.shape[-1]
        outs = []
        for chunk in plan.chunks(hp):
            r0, r1, c0, c1 = chunk
            qc = ttnn.slice(q, [0, 0, r0, 0], [n, hp, r1, dim])
            whole = (c0, c1) == (0, k.shape[-2])
            kc = k if whole else ttnn.slice(k, [0, 0, c0, 0], [n, hp, c1, dim])
            vc = v if whole else ttnn.slice(v, [0, 0, c0, 0], [n, hp, c1, vd])
            scores = ttnn.multiply(score_mm(qc, kc), self.scale)
            m = plan.mask(self.device, chunk)
            if m is not None:
                scores = ttnn.add(scores, m)
            outs.append(out_mm(soft(scores), vc if v_prep is None else v_prep(vc)))
        o = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=-2)
        rows = o.shape[-2]
        if rows < s_pad:  # the padded tail, which no real row reads
            o = ttnn.pad(o, [(0, 0), (0, 0), (0, s_pad - rows), (0, 0)], 0.0)
        return o

    def forward_padded(self, x, tt_cos, tt_sin, tt_mask, resid=None):
        """x: [N, 1, s_pad, C] replicated (N independent images) -> [N, 1, s_pad, C] (bias included).
        tt_cos / tt_sin [1, 1, s_pad, D] and tt_mask [1, 1, s_pad, s_pad] broadcast over N.
        With resid: resid + that (the block's residual update; on the out-projection's column slice, see
        _resid_cols)."""
        D, hp = self.head_dim, self.local_heads
        n, s_pad = x.shape[0], x.shape[-2]
        if self.precise:
            return self._forward_precise(x, tt_cos, tt_sin, tt_mask, resid=resid)
        if resid is not None:
            return ttnn.add(resid, _f32(self.forward_padded(x, tt_cos, tt_sin, tt_mask)))
        # column-parallel qkv on local heads: [1, 1, S, 3*hp*D]
        qkv = ttnn.linear(x, self.wqkv, bias=self.bqkv, compute_kernel_config=self.compute_cfg)
        loc = hp * D

        def _heads(i):
            t = ttnn.slice(qkv, [0, 0, 0, i * loc], [n, 1, s_pad, (i + 1) * loc])
            t = ttnn.reshape(t, (n, s_pad, hp, D))
            return ttnn.permute(t, (0, 2, 1, 3))  # [N, hp, S, D]

        q, k, v = _heads(0), _heads(1), _heads(2)

        def _rope(t):
            rot = ttnn.matmul(t, self.rot, compute_kernel_config=self.compute_cfg)
            return ttnn.add(ttnn.multiply(t, tt_cos), ttnn.multiply(rot, tt_sin))

        q, k = _rope(q), _rope(k)

        if isinstance(tt_mask, SegmentPlan):
            o = self._attend_by_segments(
                q,
                k,
                v,
                tt_mask,
                lambda a, b: ttnn.matmul(a, ttnn.transpose(b, -2, -1), compute_kernel_config=self.compute_cfg),
                lambda sc: ttnn.softmax(sc, dim=-1, numeric_stable=True),
                lambda p, vc: ttnn.matmul(p, vc, compute_kernel_config=self.compute_cfg),
            )
        else:
            scores = ttnn.matmul(q, ttnn.transpose(k, -2, -1), compute_kernel_config=self.compute_cfg)
            scores = ttnn.add(ttnn.multiply(scores, self.scale), tt_mask)
            probs = ttnn.softmax(scores, dim=-1, numeric_stable=True)
            o = ttnn.matmul(probs, v, compute_kernel_config=self.compute_cfg)  # [N, hp, S, D]
        o = ttnn.permute(o, (0, 2, 1, 3))
        o = ttnn.reshape(o, (n, 1, s_pad, loc))

        # row-parallel proj: partial sums over local heads, then reduce across the TP axis.
        out = ttnn.linear(o, self.wproj, compute_kernel_config=self.compute_cfg)
        if self.tp > 1:
            out = ttnn.all_reduce(out, cluster_axis=1, topology=ttnn.Topology.Linear)
        return ttnn.add(out, self.bproj)

    def _padded_tables(self, tt_cos, tt_sin):
        """The rotary tables zero-padded to Dp columns (float32), cached per table pair."""
        key = (id(tt_cos), id(tt_sin))
        if key not in self._tables_p:
            Dp, D = self.head_dim_pad, self.head_dim
            out = []
            for t in (tt_cos, tt_sin):
                t = t if t.dtype == ttnn.float32 else ttnn.typecast(t, ttnn.float32)
                out.append(ttnn.pad(t, [(0, 0)] * (len(t.shape) - 1) + [(0, Dp - D)], 0.0))
            self._tables_p[key] = (tt_cos, tt_sin, out[0], out[1])  # (the sources kept: their ids stay unique)
        return self._tables_p[key][2:]

    def _forward_precise_padded(self, x, tt_cos, tt_sin, tt_mask, resid=None):
        """_forward_precise with every head's columns zero-padded to Dp (see __init__)."""
        D, Dp, hp = self.head_dim, self.head_dim_pad, self.local_heads
        cfg = self.compute_cfg
        L = getattr(self, "limbs", 2)
        qkv = split_linear(x, self.wqkv_p, bias=self.bqkv_p, compute_kernel_config=cfg, limbs=L)
        heads = None if HEADS_KERNEL is None else HEADS_KERNEL(qkv, hp, ttnn.L1_MEMORY_CONFIG)
        q, k, v = (
            heads
            if heads is not None
            else ttnn.experimental.nlp_create_qkv_heads(
                qkv, num_heads=hp, num_kv_heads=hp, transpose_k_heads=False, memory_config=ttnn.L1_MEMORY_CONFIG
            )
        )  # (the heads into L1: the rope reads them there)
        ttnn.deallocate(qkv)
        cos, sin = self._padded_tables(tt_cos, tt_sin)

        def _rope(t):
            y = None if ROPE_PAD is None else ROPE_PAD(t, cos, sin, D)
            if y is not None:
                return y
            return ttnn.add(
                ttnn.multiply(t, cos),
                ttnn.multiply(rotate_half_padded(t, D), sin),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        q, k = _rope(q), _rope(k)
        # v's limbs and column norms (all P @ V takes of it) formed from L1 straight into DRAM: no copy of v
        dram = ttnn.DRAM_MEMORY_CONFIG

        def _v_pre(t):
            vt = ttnn.transpose(t, -2, -1, memory_config=dram)
            pre = (split_bf16(t, L, memory_config=dram), ttnn.transpose(_norm_last(vt), -2, -1))
            ttnn.deallocate(vt)
            return pre

        if isinstance(tt_mask, SegmentPlan):
            # A chunk's value limbs and column norms are its own: the P @ V reduction runs over the keys
            # that chunk holds, so the norms must be taken over those same keys and not the sequence.
            o = self._attend_by_segments(
                q,
                k,
                v,
                tt_mask,
                lambda a, b: split_matmul(a, b, transpose_b=True, compute_kernel_config=cfg, limbs=L),
                lambda sc: softmax_f32(sc, cfg),
                lambda p, pre: split_matmul(p, None, compute_kernel_config=cfg, limbs=L, b_pre=pre),
                v_prep=_v_pre,
            )
            ttnn.deallocate(v)
        else:
            v_pre = _v_pre(v)
            ttnn.deallocate(v)
            mask = tt_mask if tt_mask.dtype == ttnn.float32 else ttnn.typecast(tt_mask, ttnn.float32)
            scores = split_matmul(q, k, transpose_b=True, compute_kernel_config=cfg, limbs=L)
            scores = ttnn.add(ttnn.multiply(scores, self.scale), mask)
            probs = softmax_f32(scores, cfg)
            o = split_matmul(probs, None, compute_kernel_config=cfg, limbs=L, b_pre=v_pre)  # [N, hp, S, Dp]
        o = ttnn.experimental.nlp_concat_heads(o)  # [N, 1, S, hp * Dp]
        if self.tp > 1:
            o = ttnn.all_gather(o, dim=3, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear)
            out = split_linear(o, self.wproj_cols_p, compute_kernel_config=cfg, limbs=L)
            if resid is not None and RESID_COLS:
                return self._resid_cols(out, resid)
            out = ttnn.all_gather(out, dim=3, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear)
        else:
            out = split_linear(o, self.wproj_p, compute_kernel_config=cfg, limbs=L)
        out = ttnn.add(out, ttnn.typecast(self.bproj, ttnn.float32))
        return out if resid is None else ttnn.add(resid, out)

    def _resid_cols(self, out_s, resid):
        """resid + (gather(out_s) + bias) with the bias and residual adds on this chip's out-projection column slice
        out_s (ttnn.mesh_partition cuts the matching slices) and the UPDATED RESIDUAL gathered: the same gather
        bytes, the two full-width float32 adds 1/tp wide, the same per-element ops (bit-identical)."""
        dim = len(out_s.shape) - 1
        b32 = ttnn.typecast(self.bproj, ttnn.float32)
        b_s = ttnn.mesh_partition(b32, len(b32.shape) - 1, 1)
        t = ttnn.add(out_s, b_s)
        ttnn.deallocate(out_s)
        ttnn.deallocate(b_s)
        r_s = ttnn.mesh_partition(_f32(resid), dim, 1)
        y_s = ttnn.add(r_s, t)
        ttnn.deallocate(r_s)
        ttnn.deallocate(t)
        y = ttnn.all_gather(y_s, dim=dim, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear)
        ttnn.deallocate(y_s)
        return y

    def _forward_precise(self, x, tt_cos, tt_sin, tt_mask, resid=None):
        if self.head_pad and self.head_dim % 32:
            return self._forward_precise_padded(x, tt_cos, tt_sin, tt_mask, resid=resid)
        D, hp = self.head_dim, self.local_heads
        n, s_pad = x.shape[0], x.shape[-2]
        loc = hp * D
        cfg = self.compute_cfg
        L = getattr(self, "limbs", 2)
        qkv = split_linear(x, self.wqkv, bias=self.bqkv, compute_kernel_config=cfg, limbs=L)

        def _heads(i):
            t = ttnn.slice(qkv, [0, 0, 0, i * loc], [n, 1, s_pad, (i + 1) * loc])
            t = ttnn.reshape(t, (n, s_pad, hp, D))
            return ttnn.permute(t, (0, 2, 1, 3))

        q, k, v = _heads(0), _heads(1), _heads(2)
        cos = tt_cos if tt_cos.dtype == ttnn.float32 else ttnn.typecast(tt_cos, ttnn.float32)
        sin = tt_sin if tt_sin.dtype == ttnn.float32 else ttnn.typecast(tt_sin, ttnn.float32)

        def _rope(t):
            return ttnn.add(ttnn.multiply(t, cos), ttnn.multiply(rotate_half(t), sin))

        q, k = _rope(q), _rope(k)
        if isinstance(tt_mask, SegmentPlan):
            o = self._attend_by_segments(
                q,
                k,
                v,
                tt_mask,
                lambda a, b: split_matmul(a, b, transpose_b=True, compute_kernel_config=cfg, limbs=L),
                lambda sc: softmax_f32(sc, cfg),
                lambda p, vc: split_matmul(p, vc, compute_kernel_config=cfg, limbs=L),
            )
        else:
            mask = tt_mask if tt_mask.dtype == ttnn.float32 else ttnn.typecast(tt_mask, ttnn.float32)
            scores = split_matmul(q, k, transpose_b=True, compute_kernel_config=cfg, limbs=L)
            scores = ttnn.add(ttnn.multiply(scores, self.scale), mask)
            probs = softmax_f32(scores, cfg)
            o = split_matmul(probs, v, compute_kernel_config=cfg, limbs=L)
        o = ttnn.permute(o, (0, 2, 1, 3))
        o = ttnn.reshape(o, (n, 1, s_pad, loc))
        if self.tp > 1:
            # the heads gathered (exact data movement), this chip's output columns over the whole K, gathered back
            o = ttnn.all_gather(o, dim=3, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear)
            out = split_linear(o, self.wproj_cols, compute_kernel_config=cfg, limbs=L)
            if resid is not None and RESID_COLS:
                return self._resid_cols(out, resid)
            out = ttnn.all_gather(out, dim=3, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear)
        else:
            out = split_linear(o, self.wproj, compute_kernel_config=cfg, limbs=L)
        # float32 bias: adding a bf16 tensor to a float32 one rounds the SUM to bf16 (~4e-4 relative)
        out = ttnn.add(out, ttnn.typecast(self.bproj, ttnn.float32))
        return out if resid is None else ttnn.add(resid, out)

    def __call__(self, hidden_states, cu_seqlens=None, position_embeddings=None, **kwargs):
        s = hidden_states.shape[0]
        s_pad = pad_to_tile(s)
        cos, sin = position_embeddings
        tt_cos, tt_sin = self.rope_tables(cos.float().numpy(), sin.float().numpy(), s_pad)
        bounds = cu_seqlens.tolist() if cu_seqlens is not None else [0, s]
        tt_mask = upload(self.device, block_mask(bounds, s, s_pad))

        x = ttnn.reshape(hidden_states, (1, 1, s, hidden_states.shape[-1]))
        if s_pad != s:
            x = ttnn.pad(x, [(0, 0), (0, 0), (0, s_pad - s), (0, 0)], 0.0)
        out = self.forward_padded(x, tt_cos, tt_sin, tt_mask)
        if s_pad != s:
            out = ttnn.slice(out, [0, 0, 0, 0], [1, 1, s, out.shape[-1]])
        return ttnn.reshape(out, (s, out.shape[-1]))


def build(device, torch_module=None):
    return TtVisionAttention(device, torch_module)


def attention(device, torch_module=None):
    return TtVisionAttention(device, torch_module)


# Optional: a transpose_b guarded product's trailing limb terms as one K-concatenated product (see _guarded_terms).
REST_KCAT = False


# Optional: the guard's row / column norms staged in L1 for the tolerance outer product (see _guarded).
NORMS_L1 = False

# Within one row-chunked product against a fixed b (the denoiser's query-row score chunks against the same keys):
# a dict that keeps b's limbs and column norms, its K-repeated lead limb and its K-concatenated trailing limbs from
# the first chunk for the rest (None = formed per call). Its owner frees it with free_b_side when the chunks are done.
B_SIDE_CACHE = None
# split_matmul's cached b side: its column norms formed on first use (not with the limbs), so the unguarded QK^T paths
# that never read them skip the norm / transpose passes
LAZY_B_NORMS = False
