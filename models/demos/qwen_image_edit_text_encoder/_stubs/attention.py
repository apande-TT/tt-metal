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


# fn(t, dtype, layout, device, mesh_mapper) -> the device tensor ttnn.from_torch makes (e.g. tilized on the host);
# None: ttnn.from_torch
FROM_TORCH_FN = None


def _from_torch(t, dtype, layout, device, mapper):
    if FROM_TORCH_FN is not None:
        return FROM_TORCH_FN(t, dtype, layout, device, mapper)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, mesh_mapper=mapper)


def upload(device, array, dtype=ttnn.bfloat16, mapper=None):
    """numpy / torch host tensor -> tile-layout device tensor (replicated by default)."""
    t = torch.from_numpy(np.ascontiguousarray(array)) if isinstance(array, np.ndarray) else array.contiguous()
    return _from_torch(t, dtype, ttnn.TILE_LAYOUT, device, mapper or replicate(device))


def block_mask(cu_seqlens, s, s_pad):
    """[1, 1, s_pad, s_pad] additive mask: 0 within a cu_seqlens segment, MASK_NEG elsewhere.
    Padded key columns are masked; padded query rows are left unmasked (they are sliced away)."""
    seg = np.full((s_pad,), -1, dtype=np.int64)
    bounds = [int(v) for v in cu_seqlens]
    for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        seg[lo:hi] = i
    mask = np.where((seg[:, None] == seg[None, :]) & (seg[None, :] >= 0), 0.0, MASK_NEG).astype(np.float32)
    mask[s:, :] = 0.0
    return mask.reshape(1, 1, s_pad, s_pad)


def upload_rows(device, arrays, dtype=ttnn.bfloat16, col_dim=None, layout=ttnn.TILE_LAYOUT):
    """Row-staged upload: one array per pipeline stage; the mesh rows are split into len(arrays) equal
    contiguous groups and every device of group s receives arrays[s], sharded over the TP columns
    along `col_dim` (None = replicated over the columns). Used to place DIFFERENT layers on the row
    groups of an RxN mesh (pipeline stages: rows [0, R/2) and [R/2, R) for two stages) while every
    layer keeps its TP split over the columns. On a 2xN mesh this is one array per row."""
    rows, cols = mesh_shape(device)
    n = len(arrays)
    assert n >= 1 and rows % n == 0, f"{n} stages do not split the {rows} mesh rows evenly"
    per = rows // n
    ts = [torch.from_numpy(np.ascontiguousarray(a)) if isinstance(a, np.ndarray) else a.contiguous() for a in arrays]
    ts = [t for t in ts for _ in range(per)]  # stage s on rows [s*per, (s+1)*per)
    t = torch.stack(ts, 0)
    cd = None if col_dim is None else (col_dim + 1 if col_dim >= 0 else col_dim)
    mapper = ttnn.ShardTensor2dMesh(device, mesh_shape=(rows, cols), dims=(0, cd))
    tt = _from_torch(t, dtype, layout, device, mapper)
    return ttnn.reshape(tt, list(tt.shape)[1:])


# L1 bytes for one gathered chunk of exact_all_reduce (0: gather the whole tensor into DRAM)
EXACT_REDUCE_L1_BYTES = 0


def _gather_sum(y, n, cluster_axis, mem=None):
    """all_gather the float32 partials over `cluster_axis` and add the n slices in float32; the gathered
    tensor and the running sum live in `mem` (None: the input's memory config)."""
    shape = list(y.shape)
    kw = {} if mem is None else {"memory_config": mem}
    g = ttnn.all_gather(
        ttnn.reshape(y, [1] + shape), dim=0, cluster_axis=cluster_axis, num_links=1, topology=ttnn.Topology.Linear, **kw
    )
    out = None
    for i in range(n):
        part = ttnn.slice(g, [i] + [0] * len(shape), [i + 1] + shape, **kw)
        out = part if out is None else ttnn.add(out, part, **kw)
    ttnn.deallocate(g)
    return ttnn.reshape(out, shape)


# exact reduce as an all_to_all over the batch (each device receives every partial of its 1/n of the batch),
# local float32 adds in source order, and an all_gather of the sums: ~2(n-1)/n of the tensor on the fabric
# instead of (n-1)x, and 1/n of the slices/adds (same adds, same order)
A2A_REDUCE = False
# fn(g, n, part, memory_config) -> the sum of g's n leading-dim blocks of shape `part` in source order (e.g. one
# fused kernel), used when each device keeps one batch item (the blocks are then contiguous); None: slices + adds
A2A_SUM_FN = None
# the all_to_all reduce's received partials in L1 when y takes at most this many bytes (0: DRAM)
A2A_L1_BYTES = 0
# the one-item-per-device reduce's gathered sum in L1 when it takes at most this many bytes (0: DRAM); the
# caller's next op (the bias add) writes DRAM
A2A_GATHER_L1_BYTES = 0
# exact_all_reduce_residual's gathered residual in L1 up to this many bytes (0: DRAM)
A2A_RESIDUAL_GATHER_L1_BYTES = 0
# with A2A_SUM_FN and several batch items per device: fold each device's B / n items into its rows before the
# all_to_all ([n, 1, (B / n) * S, C]) so every source's partial arrives as one contiguous block for the fused sum
A2A_FOLD = False
# the folded all_to_all's received partials in L1 up to this many bytes (0: A2A_L1_BYTES)
A2A_FOLD_L1_BYTES = 0
# the unfolded (one item per device) all_to_all's received partials in L1 up to this many bytes (0: A2A_L1_BYTES)
A2A_ITEM_L1_BYTES = 0
# exact_all_reduce_add's fused sum + bias + residual slice in L1 (read once by its all_gather) up to this many bytes
A2A_RESIDUAL_SUM_L1_BYTES = 0


def _a2a(y, cluster_axis, l1_bytes=None):
    """all_to_all of the reduce: split out_dim 0, stack the sources along in_dim 1 (L1 per A2A_L1_BYTES, or
    l1_bytes)."""
    kw = {}
    l1_bytes = max(A2A_L1_BYTES, A2A_ITEM_L1_BYTES) if l1_bytes is None else l1_bytes
    if l1_bytes and math.prod(list(y.shape)) * 4 <= l1_bytes:
        kw["memory_config"] = ttnn.L1_MEMORY_CONFIG
    return ttnn.experimental.all_to_all_async_generic(
        y, in_dim=1, out_dim=0, cluster_axis=cluster_axis, topology=ttnn.Topology.Linear, **kw
    )


def _a2a_sum(y, n, cluster_axis):
    """y [B, 1, S, C] with B % n == 0. The all_to_all splits out_dim 0 over the devices and stacks the
    sources along in_dim 1: [B / n, n, S, C], block i = source device i's partial of this device's batch."""
    shape = list(y.shape)
    part = [shape[0] // n, 1] + shape[2:]
    if A2A_FOLD and A2A_SUM_FN is not None and part[0] > 1 and shape[2] % 32 == 0:
        rows = [1, 1, part[0] * shape[2], shape[3]]  # device j's items j * B / n .. stay rows of block j
        g = _a2a(ttnn.reshape(y, [n] + rows[1:]), cluster_axis, max(A2A_L1_BYTES, A2A_FOLD_L1_BYTES))
        l1 = A2A_L1_BYTES and math.prod(rows) * 4 <= A2A_L1_BYTES  # the local sum in L1 for the all_gather
        out = A2A_SUM_FN(
            ttnn.reshape(g, [n] + rows[1:]), n, rows, ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(g)
        s = ttnn.reshape(out, part)
        kw = {"memory_config": ttnn.DRAM_MEMORY_CONFIG} if l1 else {}
        res = ttnn.all_gather(s, dim=0, cluster_axis=cluster_axis, num_links=1, topology=ttnn.Topology.Linear, **kw)
        if l1:
            ttnn.deallocate(out)
        return res
    g = _a2a(y, cluster_axis)
    if A2A_SUM_FN is not None and part[0] == 1:
        # [1, n, S, C] -> [n, 1, S, C] moves only leading dims: block i stays source i's partial
        out = A2A_SUM_FN(ttnn.reshape(g, [n, 1] + shape[2:]), n, part, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(g)
        l1 = A2A_GATHER_L1_BYTES and math.prod(shape) * 4 <= A2A_GATHER_L1_BYTES
        kw = {"memory_config": ttnn.L1_MEMORY_CONFIG} if l1 else {}
        return ttnn.all_gather(out, dim=0, cluster_axis=cluster_axis, num_links=1, topology=ttnn.Topology.Linear, **kw)
    out = None
    for i in range(n):
        p = ttnn.slice(g, [0, i, 0, 0], [part[0], i + 1] + shape[2:])
        out = p if out is None else ttnn.add(out, p)
    ttnn.deallocate(g)
    return ttnn.all_gather(out, dim=0, cluster_axis=cluster_axis, num_links=1, topology=ttnn.Topology.Linear)


# exact_all_reduce_add on one item ([1, 1, S, C], S a multiple of 32 * n): its rows split into n contiguous blocks so the
# all_to_all reduce, bias and residual add run per block (the same float32 adds in the same order)
A2A_ROW_FOLD = False
# fn(g, n, part, memory_config, bias_rows, gate, residual, split_dim, cluster_axis) -> this device's
# residual slice + (local sum [+ bias]) in one pass (block_sum.fused_block_sum_gated, gate None), for
# exact_all_reduce_add; None: exact_all_reduce_add does not apply
A2A_RESIDUAL_FN = None


def exact_all_reduce_add(y, device, residual, bias_rows=None, cluster_axis=1, out_mem=None):
    """residual + (exact_all_reduce(y) [+ bias]) with the all_to_all reduce's local sum, the bias and the residual
    add in one pass on each device's batch item before the all_gather (the same float32 adds in the same order).
    -> (that sum, True); (exact_all_reduce(y), False) when the kernel does not take the shapes (the caller adds the
    bias and the residual); None, with nothing run, where this path does not apply. y, residual: [n, 1, S, C].
    out_mem: the gathered result's memory config (None: the all_gather's default)."""
    n = mesh_shape(device)[cluster_axis]
    shape = list(y.shape)
    unfold = None
    if (
        A2A_ROW_FOLD
        and n > 1
        and len(shape) == 4
        and shape[0] == 1
        and shape[1] == 1
        and shape[2] % (32 * n) == 0
        and list(residual.shape) == shape
    ):
        # one item: its token rows as n contiguous blocks (a view), so each device sums / biases / adds one block
        unfold = shape
        shape = [n, 1, shape[2] // n, shape[3]]
        y, residual = ttnn.reshape(y, shape), ttnn.reshape(residual, shape)
    if A2A_RESIDUAL_FN is None or n == 1 or not A2A_REDUCE or len(shape) != 4 or shape[1] != 1 or shape[0] != n:
        return None
    if list(residual.shape) != shape or residual.dtype != ttnn.float32 or y.dtype != ttnn.float32:
        return None
    if unfold is not None:
        r = exact_all_reduce_add(y, device, residual, bias_rows, cluster_axis, out_mem)
        return None if r is None else (ttnn.reshape(r[0], unfold), r[1])
    g = _a2a(y, cluster_axis)
    part = [1, 1] + shape[2:]
    blocks = ttnn.reshape(g, [n, 1] + shape[2:])  # block i = source i's partial of this device's batch item
    r3 = ttnn.reshape(residual, [shape[0]] + shape[2:])
    sum_l1 = 0 < math.prod(part) * 4 <= A2A_RESIDUAL_SUM_L1_BYTES
    out = A2A_RESIDUAL_FN(
        blocks,
        n,
        part,
        ttnn.L1_MEMORY_CONFIG if sum_l1 else ttnn.DRAM_MEMORY_CONFIG,
        bias_rows,
        None,
        r3,
        1,
        cluster_axis,
    )
    if out is None:  # shapes the kernel does not take: sum, bias and residual add as separate ops
        out = A2A_SUM_FN(blocks, n, part, ttnn.DRAM_MEMORY_CONFIG) if A2A_SUM_FN is not None else None
        if out is None:
            out = None
            for i in range(n):
                p = ttnn.slice(g, [0, i, 0, 0], [1, i + 1] + shape[2:])
                out = p if out is None else ttnn.add(out, p)
        ttnn.deallocate(g)
        return ttnn.all_gather(out, dim=0, cluster_axis=cluster_axis, num_links=1, topology=ttnn.Topology.Linear), False
    ttnn.deallocate(g)
    kw = {} if out_mem is None else {"memory_config": out_mem}
    if sum_l1 and out_mem is None:
        kw = {"memory_config": ttnn.DRAM_MEMORY_CONFIG}  # the gathered result where the L1 slice's would have gone
    res = ttnn.all_gather(out, dim=0, cluster_axis=cluster_axis, num_links=1, topology=ttnn.Topology.Linear, **kw)
    if sum_l1:
        ttnn.deallocate(out)
    return res, True


def exact_all_reduce_residual(y, device, residual, cluster_axis=1):
    """residual + exact_all_reduce(y) for several batch items per device (A2A_FOLD): the folded all_to_all's local
    sum and the residual add in one pass (A2A_RESIDUAL_FN on the device's rows of the [1, B * S, C] residual), then
    the all_gather -- the same float32 adds in the same order as the reduce followed by ttnn.add. None where this
    path does not apply (nothing run). y, residual: [B, 1, S, C] float32."""
    n = mesh_shape(device)[cluster_axis]
    shape = list(y.shape)
    if A2A_RESIDUAL_FN is None or A2A_SUM_FN is None or not (A2A_REDUCE and A2A_FOLD) or n == 1:
        return None
    if len(shape) != 4 or shape[1] != 1 or shape[0] % n or shape[0] // n < 2 or shape[2] % 32:
        return None
    if list(residual.shape) != shape or residual.dtype != ttnn.float32 or y.dtype != ttnn.float32:
        return None
    part = [shape[0] // n, 1] + shape[2:]
    rows = [1, 1, part[0] * shape[2], shape[3]]
    g = _a2a(ttnn.reshape(y, [n] + rows[1:]), cluster_axis, max(A2A_L1_BYTES, A2A_FOLD_L1_BYTES))
    r3 = ttnn.reshape(residual, [1, shape[0] * shape[2], shape[3]])  # device k's rows: its items k * B / n ..
    l1 = A2A_L1_BYTES and math.prod(rows) * 4 <= A2A_L1_BYTES
    mem = ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG
    out = A2A_RESIDUAL_FN(ttnn.reshape(g, [n] + rows[1:]), n, rows, mem, None, None, r3, 2, cluster_axis)
    if out is None:  # shapes the kernel does not take: the sum, then the caller's add
        s = A2A_SUM_FN(ttnn.reshape(g, [n] + rows[1:]), n, rows, mem)
        ttnn.deallocate(g)
        res = ttnn.all_gather(
            ttnn.reshape(s, part),
            dim=0,
            cluster_axis=cluster_axis,
            num_links=1,
            topology=ttnn.Topology.Linear,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if l1:
            ttnn.deallocate(s)
        return ttnn.add(residual, res, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(g)
    # the updated residual gathered into L1 when it fits A2A_RESIDUAL_GATHER_L1_BYTES (its readers: the next norm and
    # the next reduce's residual add)
    gl1 = A2A_RESIDUAL_GATHER_L1_BYTES and math.prod(shape) * 4 <= A2A_RESIDUAL_GATHER_L1_BYTES
    res = ttnn.all_gather(
        ttnn.reshape(out, part),
        dim=0,
        cluster_axis=cluster_axis,
        num_links=1,
        topology=ttnn.Topology.Linear,
        memory_config=ttnn.L1_MEMORY_CONFIG if gl1 else ttnn.DRAM_MEMORY_CONFIG,
    )
    if l1:
        ttnn.deallocate(out)
    return res


def exact_all_reduce(y, device, cluster_axis=1):
    """Sum over the TP axis without rounding: gather the float32 partials (bit-exact data movement) and
    add them in float32. ttnn.all_reduce rounds float32 partials at bf16 level (measured ~7e-3 abs on
    O(3) sums on this T3K), which a 32-block fp32 residual stream accumulates.

    With EXACT_REDUCE_L1_BYTES set, a tensor whose gather would not fit is reduced in leading-dim chunks
    whose gather + slices + adds stay in L1 (the same adds in the same order; only the final sum of each
    chunk is written back to DRAM)."""
    n = mesh_shape(device)[cluster_axis]
    if n == 1:
        return y
    shape = list(y.shape)
    if A2A_REDUCE and len(shape) == 4 and shape[1] == 1 and shape[0] % n == 0:
        return _a2a_sum(y, n, cluster_axis)
    per_item = n * math.prod(shape[1:]) * 4
    if not EXACT_REDUCE_L1_BYTES or len(shape) < 2 or per_item > EXACT_REDUCE_L1_BYTES:
        return _gather_sum(y, n, cluster_axis)
    c = max(d for d in range(1, shape[0] + 1) if shape[0] % d == 0 and d * per_item <= EXACT_REDUCE_L1_BYTES)
    outs = []
    for b0 in range(0, shape[0], c):
        yc = ttnn.slice(y, [b0] + [0] * (len(shape) - 1), [b0 + c] + shape[1:])
        s = _gather_sum(yc, n, cluster_axis, mem=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(yc)
        outs.append(ttnn.to_memory_config(s, ttnn.DRAM_MEMORY_CONFIG))
        ttnn.deallocate(s)
    out = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=0)
    return out


# optional replacement for the 2-limb split of a float32 tensor: a callable x32 -> (hi, lo), e.g. a
# fused kernel; None: typecast / typecast / subtract / typecast
SPLIT_FN = None


def split_bf16(x, limbs=2):
    """float32 -> `limbs` bf16 parts summing to x (2 limbs ~16 mantissa bits, 3 limbs ~24 = float32).
    A matmul consumes its inputs as bf16; the limbs keep every product exact against bf16 weights."""
    x32 = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
    if limbs == 2 and SPLIT_FN is not None and x32.layout == ttnn.TILE_LAYOUT and x32.is_sharded() is False:
        return tuple(SPLIT_FN(x32))
    parts = []
    rest = x32
    for i in range(limbs):
        p = ttnn.typecast(rest, ttnn.bfloat16)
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
EXACT_LANES = 8
LANE_PATTERNS = ("strided", "rot1", "rot3")
_LANE_MASKS = {}


def precise_config():
    """HiFi4 + fp32 dest, packer_l1_acc OFF. With L1 accumulation on, the auto-picked matmul configs of
    several of this model's shapes lose 3-5x (measured: vision qkv 1.4e-3, LM gate 1.7e-3 relative vs
    3.1e-4 with it off, bf16-exact operands)."""
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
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


def _patterns(exact):
    """exact=True -> all LANE_PATTERNS (median of three); a tuple of pattern names -> just those."""
    return tuple(exact) if isinstance(exact, (tuple, list)) else LANE_PATTERNS


def _vote(ests):
    return ests[0] if len(ests) == 1 else _median3(*ests)


# small exact-lane products keep their lane copies, products and running sums in L1 (bytes per float32
# product; 0: everything in DRAM)
EXACT_SUM_L1_BYTES = 0


def _exact_sum(mm, parts, patterns=LANE_PATTERNS, out_bytes=0):
    """median over `patterns` of sum_{part, lane} mm(lane(part)). mm(lane, memory_config) -> product.
    With EXACT_SUM_L1_BYTES >= out_bytes the lane copies, products and sums live in L1 (one lane copy
    at a time) and only the voted result goes to DRAM."""
    l1 = bool(EXACT_SUM_L1_BYTES) and 0 < out_bytes <= EXACT_SUM_L1_BYTES
    mem = ttnn.L1_MEMORY_CONFIG if l1 else None
    kw = {"memory_config": mem} if l1 else {}
    ests = []
    for pattern in patterns:
        y = None
        for part in parts:
            for m in _lane_masks(part.device(), part.shape[-1], part.dtype, pattern):
                lane = ttnn.multiply(part, m, **kw)
                t = mm(lane, mem)
                ttnn.deallocate(lane)
                y = t if y is None else ttnn.add(y, t, **kw)
        ests.append(y)
    out = _vote(ests)
    return ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG) if l1 else out


# split_linear's exact-lane products (EXACT_LINEAR_FN) split x's two bf16 limbs straight into L1 when they take at
# most this many bytes (0: the split's default placement)
EXACT_PARTS_L1_BYTES = 0
# projections of one activation share its bf16 limb split (MLP gate / up)
SHARE_SPLIT = False
# core grid for the non-exact split_linear products (None: ttnn.linear picks its own)
LINEAR_CORE_GRID = None
# split_matmul's exact-lane products up to this many float32 bytes keep lane copies, products and sums in
# L1 (0: DRAM)
EXACT_BMM_L1_BYTES = 0
# core grid for split_matmul's exact-lane batched products, each on a full-K batch-parallel config
# (None: ttnn picks its own; a core_grid alone gets in0_block_w=1, whose fp32 partial reloads break
# the exact-lane sum: e2e PCC 0.9395)
EXACT_CORE_GRID = None
# split_matmul's plain (exact=False) limb products on this core grid (None: ttnn picks its own)
BMM_CORE_GRID = None
# the vision attention's float32 RoPE intermediates (x * cos, rotate_half(x), its * sin) in L1 when q / k take at most
# this many bytes (0: DRAM)
VISION_ROPE_L1_BYTES = 0
# the vision attention's logit scale applied as the mask add's input activation (False: multiply + add)
VISION_FUSED_SCALE_MASK = False
# fn(qkv, off, heads, head_dim, mem) -> [N, heads, S, head_dim] head-major (the column block off + h * head_dim per
# head) or None; the vision attention's q / k / v heads in one call instead of slice + reshape + permute
VISION_HEADS_FN = None
# fn(o, mem) -> the head-major P @ V output [N, heads, S, head_dim] merged to [N, 1, S, heads * head_dim] in one call
# (e.g. joint_heads.fused_face_merge_heads), or None; None: permute + reshape
VISION_MERGE_FN = None
# fn(x, cos, sin, mem) -> x * cos + rotate_half(x) * sin in one call for the vision q / k (e.g.
# rope_rows.fused_rope_rows), or None where it does not take the shapes; None: the stock chain
VISION_ROPE_FN = None
# fn(s, None, mem) -> softmax(s, dim=-1) bit-identical to the max / subtract / exp / sum (HiFi4, fp32 DEST) / divide
# chain the vision attention runs after its scale + mask add (e.g. softmax_rows.fused_softmax_rows); None: the chain
VISION_SOFTMAX_FN = None
# core grid for split_linear's exact-lane products (None: ttnn.linear picks its own)
EXACT_LINEAR_CORE_GRID = None
# split_linear's exact-lane products stage the bf16 weight and the activation limbs in L1 once per call when
# together they take at most this many bytes (each of the limbs x lanes x patterns products re-reads them;
# 0: read from DRAM)
EXACT_OPERANDS_L1_BYTES = 0
# fn(a_limbs, b_limbs, lanes, transpose_b, memory_config) -> one lane pattern's exact-lane product
# (sum over limb terms and lanes; lanes = lane id of each K entry), or None to run the stock ops
# (None: ttnn multiply + matmul + add per lane)
EXACT_BMM_FN = None
# fn(limbs, w, lanes, memory_config) -> one lane pattern's exact-lane linear (sum over limbs and lanes of
# (limb * mask_r) @ w), or None to run the stock ops (None: ttnn multiply + linear + add per lane)
EXACT_LINEAR_FN = None
# fn(limbs, w, [lanes per pattern], memory_config) -> every lane pattern's exact-lane linear and their vote in one
# call, or None (then EXACT_LINEAR_FN per pattern / the stock ops)
EXACT_LINEAR_PATTERNS_FN = None
# an EXACT_LINEAR_PATTERNS_FN result staged in L1 whose bias is added separately stays there for that add (which
# writes DRAM) instead of being copied to DRAM first
EXACT_BIAS_FROM_L1 = False
# lane patterns of the vision attention's P @ V exact-lane product (None: the attention's own `exact`,
# i.e. the median of all LANE_PATTERNS; e.g. ("strided",): one pattern, no vote)
VISION_PV_PATTERNS = None
# likewise for the vision attention's QK^T exact-lane product (None: the attention's own `exact`)
VISION_QK_PATTERNS = None
# hand-shaped 2-D multicast config for those products on LINEAR_CORE_GRID (False: core_grid only;
# ttnn then picks per_core_N=19 for the LM MLP, i.e. 1x1 subblocks and 2-row output blocks that
# re-stream the weight per block)
LINEAR_BLOCK = False
# True: M over the grid columns (x), N over the rows (y)
LINEAR_BLOCK_TRANSPOSE = False
# per shape, the multicast orientation whose per-core shares occupy more of the grid (False: LINEAR_BLOCK_TRANSPOSE)
LINEAR_BLOCK_MOST_CORES = False
# L1 tiles per core for the float32 output block
_OUT_BLOCK_TILES = 160


def _divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def _block_config(x, w, lofi=False):
    """2-D multicast with the output block / subblock picked per shape: every core re-receives its in0
    rows once per output-block column pass and its in1 columns once per output-block row pass, so the
    pick minimises that per-core traffic divided by sqrt(subblock tiles) (subblocks up to 4 tiles with
    the fp32 dest), with the output block within _OUT_BLOCK_TILES. Per-core M/N are rounded up to even
    tile counts so a 2-wide subblock always exists (ttnn's own pick for the LM MLP, per_core_N=19, is
    stuck at 1x1). None when the shapes are not tile aligned or M is a single tile row.

    lofi: the config of a LoFi product, its subblock both ways >= 2 tiles wherever the per-core block has one. A
    Wormhole LoFi matmul whose subblock is 1 tile on a side clears the source register it is done with inside its
    MOP's last MVMUL (the high-fidelity MOPs, and every 2-D subblock, clear it with a separate SETRWC /
    CLEARDVALID), and that leaves the core's source-register handshake out of step at random: measured at a
    1024 x 1024 area, the LM MLP down's LoFi lower-limb product (4 x 1 subblocks) left cores on which the next
    one-tile op never finished. The subblock only groups output tiles: the product is bit-identical."""
    grid = LINEAR_CORE_GRID
    xs, ws = [int(d) for d in x.shape], [int(d) for d in w.shape]
    m = math.prod(xs[:-1])
    if m % TILE or ws[-2] % TILE or ws[-1] % TILE or m // TILE < 2:
        return None
    m_t, k_t, n_t = m // TILE, ws[-2] // TILE, ws[-1] // TILE
    # rounded up to even only past one tile: a single-tile-row share would otherwise double to two and leave half
    # the grid rows idle (the LM MLP down on its 8 suffix tile rows: 32 of 64 cores)
    even = lambda v: v + (v % 2) if v > 1 else v  # noqa: E731

    def shares(transpose):
        rows, cols = (grid.x, grid.y) if transpose else (grid.y, grid.x)
        pm, pn = even(-(-m_t // rows)), even(-(-n_t // cols))
        return pm, pn, -(-m_t // pm) * -(-n_t // pn)  # per-core M / N tiles, cores occupied

    transpose = LINEAR_BLOCK_TRANSPOSE
    if LINEAR_BLOCK_MOST_CORES:  # the orientation whose shares occupy more cores (ties: LINEAR_BLOCK_TRANSPOSE)
        if shares(not transpose)[2] > shares(transpose)[2]:
            transpose = not transpose
    per_m, per_n, _ = shares(transpose)
    blocks = [(h, w_) for h in _divisors(per_m) for w_ in _divisors(per_n) if h * w_ <= _OUT_BLOCK_TILES]

    def subblocks(out_h, out_w):
        return [(sh, sw) for sh in _divisors(out_h) for sw in _divisors(out_w) if sh * sw <= 4]

    two_d = lofi and any(min(s) >= 2 for b in blocks for s in subblocks(*b))
    best = None
    for out_h, out_w in blocks:
        subs = [s for s in subblocks(out_h, out_w) if min(s) >= 2 or not two_d]
        if subs:
            sub = max(subs, key=lambda t: (t[0] * t[1], t[1]))
            traffic = per_m * (per_n // out_w) + per_n * (per_m // out_h)
            score = traffic / math.sqrt(sub[0] * sub[1])
            if best is None or score < best[0]:
                best = (score, out_h, out_w, sub)
    _, out_h, out_w, (sub_h, sub_w) = best
    # in0 / in1 K blocks double-buffered next to the output block
    in0_w = max(d for d in _divisors(k_t) if d <= 8 and 2 * (out_h + out_w) * d * 2048 <= 512 * 1024)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        in0_block_w=in0_w,
        out_subblock_h=sub_h,
        out_subblock_w=sub_w,
        out_block_h=out_h,
        out_block_w=out_w,
        per_core_M=per_m,
        per_core_N=per_n,
        transpose_mcast=transpose,
        fused_activation=None,
        fuse_batch=True,
    )


def _bias_rows(bias):
    """float32 [1, 1, 32, N] TILE with the [.., 1, N] bias in every row, built on device once per bias tensor
    (0 + bias). Build it at load time: a first build inside a trace capture replays with every call."""
    if id(bias) not in _BIAS_ROWS:
        b = ttnn.typecast(bias, ttnn.float32)
        n = int(b.shape[-1])
        zeros = ttnn.zeros([1, 1, TILE, n], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=b.device())
        _BIAS_ROWS[id(bias)] = (bias, ttnn.add(zeros, b))  # the source kept alive with its rows: ids stay unique
    return _BIAS_ROWS[id(bias)][1]


_BIAS_ROWS = {}


def _exact_linear_fn(parts, w, patterns, out_bytes, bias=None):
    """_exact_sum of split_linear's products through EXACT_LINEAR_FN (one call per lane pattern; L1 / DRAM as
    _exact_sum places them), or None when it declines a pattern. -> (result, bias applied): with LINEAR_BIAS_FUSED
    the [1, 1, 1, N] bias is added inside EXACT_LINEAR_PATTERNS_FN after the vote when it takes it."""
    l1 = bool(EXACT_SUM_L1_BYTES) and 0 < out_bytes <= EXACT_SUM_L1_BYTES
    mem = ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG
    k = int(parts[0].shape[-1])
    if EXACT_LINEAR_PATTERNS_FN is not None:
        lane_lists = [[_lane_of(i, pt) for i in range(k)] for pt in patterns]
        out = None
        if LINEAR_BIAS_FUSED and bias is not None:
            out = EXACT_LINEAR_PATTERNS_FN(parts, w, lane_lists, mem, bias=_bias_rows(bias))
            if out is not None:
                return (ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG) if l1 else out), True
        out = EXACT_LINEAR_PATTERNS_FN(parts, w, lane_lists, mem)
        if out is not None:
            if l1 and bias is not None and EXACT_BIAS_FROM_L1:
                return out, False  # left in L1: split_linear's bias add reads it there and writes DRAM
            return (ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG) if l1 else out), False
    ests = []
    for pattern in patterns:
        y = EXACT_LINEAR_FN(parts, w, [_lane_of(i, pattern) for i in range(k)], mem)
        if y is None:
            for t in ests:
                ttnn.deallocate(t)
            return None, False
        ests.append(y)
    out = _vote(ests)
    return (ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG) if l1 else out), False


# split_linear's exact-lane products take their float32 bias add inside EXACT_LINEAR_PATTERNS_FN, after the vote
# (fn(..., bias=rows)), instead of a separate ttnn.add (False: the separate add)
LINEAR_BIAS_FUSED = False
# split_linear's exact-lane products of a K that is not whole tiles (the vision MLP down projection: 1176 per chip) run
# EXACT_LINEAR_FN on x's limbs and w zero-padded to whole K tiles (False: the stock lane products)
EXACT_PAD_K = False


# fn(hi, lo, w) -> hi @ w + lo @ w as float32 (one call: the weight streamed once for both limbs, the same fp32
# products and add) or None to run the stock ops; used by split_linear's non-exact two-limb products
LIMB_LINEAR_FN = None
# split_linear's non-exact two-limb products from the hi limb alone (no lo @ w product) while set; the caller scopes
# it (e.g. the vision tower's forward)
DENSE_HI_ONLY = False
# with DENSE_HI_ONLY: the stock path's single hi @ w product's math fidelity (None: HiFi4)
DENSE_HI_FIDELITY = None
# with DENSE_HI_ONLY: split_linear's own split of x as one bf16 cast (its hi limb) instead of the two-limb split
DENSE_HI_CAST = False
# math fidelity of the lower-limb products of split_linear's stock non-exact two-limb path (the linears LIMB_LINEAR_FN
# declines; the lower limb is ~2^-8 of the value, so a lower fidelity's error on it sits below the leading product's
# rounding); None: HiFi4 for every term
LO_FIDELITY = None
# split_linear's stock non-exact two-limb path: limb products of at most this many float32 bytes each are written to
# L1 for their add (0: DRAM)
LIMB_PRODUCTS_L1_BYTES = 0


_DENSE_ZERO = {}


def _dense_hi_only(parts):
    """(hi, persistent zero registered in the transformer's _precise.ZERO_LO): the fused limb linear skips the lo
    product; the stock path drops it (see split_linear)."""
    from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import _precise as _tr_precise

    hi = parts[0]
    key = (tuple(hi.padded_shape), tuple(hi.shape), hi.dtype)
    if key not in _DENSE_ZERO:
        _DENSE_ZERO[key] = ttnn.zeros(
            hi.shape, dtype=hi.dtype, layout=ttnn.TILE_LAYOUT, device=hi.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        _tr_precise.ZERO_LO.add(id(_DENSE_ZERO[key]))
    return hi, _DENSE_ZERO[key]


def _lo_config(fidelity=None):
    """precise_config() at `fidelity` (None: LO_FIDELITY)."""
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=fidelity or LO_FIDELITY, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )


_PADDED_K_W = {}


def _padded_k_weight(w, kp):
    """w [K, N] with its K rows zero-padded to kp (built once per weight tensor)."""
    hit = _PADDED_K_W.get(id(w))
    if hit is None or hit[0] is not w:
        hit = (w, ttnn.pad(w, [(0, kp - int(w.shape[0])), (0, 0)], 0.0))
        _PADDED_K_W[id(w)] = hit
    return hit[1]


def split_linear(
    x, w, bias=None, compute_kernel_config=None, exact=True, limbs=2, parts=None, lo_fidelity=None, bias_out_mem=None
):
    """float32 x @ bf16 w (+ bias) -> float32. x is carried as `limbs` bf16 parts (exact products). With
    exact=True the K reduction is the exact lane sum (see above); otherwise one matmul per part.
    parts: split_bf16(x, limbs) when several projections share x (split once, not once per projection).
    lo_fidelity: this call's lower-limb fidelity on the stock non-exact path (None: LO_FIDELITY).
    bias_out_mem: memory config of the separate float32 bias add's output (None: the add's default)."""
    cfg = precise_config()
    own_l1 = (
        parts is None
        and exact
        and limbs == 2
        and bool(EXACT_PARTS_L1_BYTES)
        and EXACT_LINEAR_FN is not None
        and SPLIT_FN is not None
        and x.dtype == ttnn.float32
        and x.layout == ttnn.TILE_LAYOUT
        and not x.is_sharded()
        and 2 * 2 * math.prod(int(d) for d in x.padded_shape) <= EXACT_PARTS_L1_BYTES
    )
    if own_l1:  # the fused lane linear reads its limbs from L1 (freed after the product)
        parts = tuple(SPLIT_FN(x, ttnn.L1_MEMORY_CONFIG))
    if parts is None and DENSE_HI_ONLY and DENSE_HI_CAST and not exact and limbs == 2:
        # only the hi limb is read: one bf16 cast of x instead of the two-limb split
        x32 = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
        parts = _dense_hi_only((ttnn.typecast(x32, ttnn.bfloat16), None))
    parts = split_bf16(x, limbs) if parts is None else parts

    staged = []
    # every stock lane product re-reads the weight and a limb: stage them in L1 (EXACT_LINEAR_FN reads them once)
    if exact and EXACT_OPERANDS_L1_BYTES and EXACT_LINEAR_FN is None:
        w_bytes = 2 * math.prod([int(d) for d in w.padded_shape])
        p_bytes = 2 * math.prod([int(d) for d in parts[0].padded_shape])
        if w.dtype == ttnn.bfloat16 and w_bytes + len(parts) * p_bytes <= EXACT_OPERANDS_L1_BYTES:
            w = ttnn.to_memory_config(w, ttnn.L1_MEMORY_CONFIG)
            parts = tuple(ttnn.to_memory_config(p, ttnn.L1_MEMORY_CONFIG) for p in parts)
            staged = [w, *parts]

    def mm(p, mem=None):
        kw = {} if mem is None else {"memory_config": mem}
        return ttnn.linear(p, w, compute_kernel_config=cfg, dtype=ttnn.float32, core_grid=EXACT_LINEAR_CORE_GRID, **kw)

    if exact:
        out_bytes = 4 * math.prod([int(d) for d in x.padded_shape][:-1]) * int(w.padded_shape[-1])
        y = None
        if EXACT_LINEAR_FN is not None:
            k = int(parts[0].shape[-1])
            if EXACT_PAD_K and k % TILE and len(w.shape) == 2:
                # K not whole tiles (EXACT_LINEAR_FN takes whole K tiles only): x's limbs and w zero-padded to whole
                # tiles -- the padded entries' products are exactly 0, so every lane sum is unchanged
                kp = -(-k // TILE) * TILE
                pp = tuple(ttnn.pad(t, [(0, 0)] * (len(t.shape) - 1) + [(0, kp - k)], 0.0) for t in parts)
                y, fused = _exact_linear_fn(pp, _padded_k_weight(w, kp), _patterns(exact), out_bytes, bias)
                for t in pp:
                    ttnn.deallocate(t)
            else:
                y, fused = _exact_linear_fn(parts, w, _patterns(exact), out_bytes, bias)
            bias = None if fused else bias
        if y is None:
            y = _exact_sum(mm, parts, _patterns(exact), out_bytes=out_bytes)
        for t in staged:
            ttnn.deallocate(t)
        if own_l1:
            for t in parts:
                ttnn.deallocate(t)
    else:
        y = None
        if DENSE_HI_ONLY and len(parts) == 2:
            parts = _dense_hi_only(parts)
        if LIMB_LINEAR_FN is not None and len(parts) == 2:
            # LIMB_OUT_L1_WITH_BIAS: the product in L1 too when the bias add writes L1 (freed after the add)
            l1y = LIMB_OUT_L1_WITH_BIAS and bias is not None and bias_out_mem is not None
            l1y = l1y and bias_out_mem.buffer_type == ttnn.BufferType.L1
            kw = {"mem": ttnn.L1_MEMORY_CONFIG} if l1y else {}
            y = LIMB_LINEAR_FN(parts[0], parts[1], w, **kw)
        pc = _block_config(x, w) if y is None and LINEAR_BLOCK and LINEAR_CORE_GRID is not None else None
        kw = dict(program_config=pc) if pc is not None else dict(core_grid=LINEAR_CORE_GRID)
        out_bytes = 4 * math.prod([int(d) for d in x.padded_shape][:-1]) * int(w.padded_shape[-1])
        l1 = y is None and len(parts) == 2 and out_bytes <= LIMB_PRODUCTS_L1_BYTES
        if y is None and DENSE_HI_ONLY and len(parts) == 2:
            parts = parts[:1]  # the lo limb is a known zero: no product
            if DENSE_HI_FIDELITY is not None:  # the one bf16 x bf16 product at this fidelity
                cfg = _lo_config(DENSE_HI_FIDELITY)
        l1 = l1 and len(parts) == 2
        for i, part in enumerate(parts if y is None else ()):
            c = cfg if i == 0 or (lo_fidelity or LO_FIDELITY) is None else _lo_config(lo_fidelity)
            mem = dict(memory_config=ttnn.L1_MEMORY_CONFIG) if l1 else {}
            pk = kw
            if pc is not None and c.math_fidelity == ttnn.MathFidelity.LoFi:
                pk = dict(program_config=_block_config(x, w, lofi=True))  # 2-D subblocks (see _block_config)
            t = ttnn.linear(part, w, compute_kernel_config=c, dtype=ttnn.float32, **pk, **mem)
            if y is None:
                y = t
            else:
                s = ttnn.add(y, t, memory_config=ttnn.DRAM_MEMORY_CONFIG) if l1 else ttnn.add(y, t)
                if l1:
                    ttnn.deallocate(y)
                    ttnn.deallocate(t)
                y = s
    # bias added separately in float32 (the fused bias add of ttnn.linear rounds: 3.1e-4 -> 5.1e-4)
    if bias is None:
        return y
    y_l1 = y.memory_config().buffer_type == ttnn.BufferType.L1
    out_mem = bias_out_mem if bias_out_mem is not None else (ttnn.DRAM_MEMORY_CONFIG if y_l1 else None)
    kw = {} if out_mem is None else {"memory_config": out_mem}
    out = ttnn.add(y, ttnn.typecast(bias, ttnn.float32), **kw)
    if y_l1:
        ttnn.deallocate(y)
    return out


def rotate_half(t, mem=None):
    """HF rotate_half(x) = cat(-x[..., D/2:], x[..., :D/2]) by slicing (exact; the x @ R form rounds).
    mem: memory config of the halves and the result (None: the ops' defaults)."""
    shape = list(t.shape)
    half = shape[-1] // 2
    lo_end = shape[:-1] + [half]
    kw = {} if mem is None else {"memory_config": mem}
    x1 = ttnn.slice(t, [0] * len(shape), lo_end, **kw)
    x2 = ttnn.slice(t, [0] * (len(shape) - 1) + [half], shape, **kw)
    out = ttnn.concat([ttnn.neg(x2, **kw), x1], dim=-1, **kw)
    if mem is not None and mem.buffer_type == ttnn.BufferType.L1:
        ttnn.deallocate(x1)
        ttnn.deallocate(x2)
    return out


def _bmm_full_k_config(a, b, transpose_b):
    """Batch-parallel (one output block per core) config for an exact-lane batched product, with the
    WHOLE K in one in0 block: each output tile is formed in the fp32 dest in one pass, never spilled
    and reloaded between K blocks. None when the shapes are not tile aligned or the blocks overflow L1."""
    a_s, b_s = [int(d) for d in a.padded_shape], [int(d) for d in b.padded_shape]
    k, n = (b_s[-1], b_s[-2]) if transpose_b else (b_s[-2], b_s[-1])
    m = a_s[-2]
    if m % TILE or k % TILE or n % TILE:
        return None
    m_t, k_t, n_t = m // TILE, k // TILE, n // TILE
    # double-buffered bf16 in0/in1 blocks + the float32 output block must fit one core's L1
    if (2 * m_t * k_t + 2 * k_t * n_t) * 2048 + m_t * n_t * 4096 > 1024 * 1024:
        return None
    sub_w = max(d for d in range(1, min(n_t, 4) + 1) if n_t % d == 0)
    sub_h = max(d for d in range(1, min(m_t, 4 // sub_w) + 1) if m_t % d == 0)
    grid = EXACT_CORE_GRID
    return ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        in0_block_w=k_t,
        out_subblock_h=sub_h,
        out_subblock_w=sub_w,
        per_core_M=m_t,
        per_core_N=n_t,
    )


def _bmm_split_m_config(a, b, transpose_b):
    """Full-grid config for a plain batched limb product on BMM_CORE_GRID: the whole K in one in0 block (each output
    tile formed in the fp32 dest in one pass) and M split into the fewest row blocks per batch that still give every
    core at most one block. None when the shapes are not tile aligned or a block overflows L1."""
    a_s, b_s = [int(d) for d in a.padded_shape], [int(d) for d in b.padded_shape]
    k, n = (b_s[-1], b_s[-2]) if transpose_b else (b_s[-2], b_s[-1])
    m = a_s[-2]
    if m % TILE or k % TILE or n % TILE:
        return None
    m_t, k_t, n_t = m // TILE, k // TILE, n // TILE
    batches = math.prod(a_s[:-2])
    cores = BMM_CORE_GRID.x * BMM_CORE_GRID.y
    fits = [d for d in range(1, m_t + 1) if m_t % d == 0 and batches * (m_t // d) <= cores]
    if not fits:
        return None
    per_m = min(fits)
    if (2 * per_m * k_t + 2 * k_t * n_t) * 2048 + per_m * n_t * 4096 > 1024 * 1024:
        return None
    sub_w = max(d for d in range(1, min(n_t, 4) + 1) if n_t % d == 0)
    sub_h = max(d for d in range(1, min(per_m, 4 // sub_w) + 1) if per_m % d == 0)
    return ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=(BMM_CORE_GRID.x, BMM_CORE_GRID.y),
        in0_block_w=k_t,
        out_subblock_h=sub_h,
        out_subblock_w=sub_w,
        per_core_M=per_m,
        per_core_N=n_t,
    )


# split_matmul's exact-lane product over K chunks of at most this many tiles when EXACT_BMM_FN cannot take the whole K
# at once (each chunk exact, the chunk outputs added in float32; 0: the stock lane products then)
EXACT_BMM_K_CHUNK = 0
# split_matmul's exact-lane products (EXACT_BMM_FN) split both operands' two bf16 limbs straight into L1 when together
# they take at most this many bytes (0: the split's default placement)
EXACT_BMM_LIMBS_L1_BYTES = 0
# split_matmul's plain products on _bmm_split_m_config (M split over the grid) instead of BMM_CORE_GRID alone
BMM_SPLIT_M = False
# split_linear: LIMB_LINEAR_FN's float32 product written to L1 (LIMB_LINEAR_FN(..., mem=)) when its separate bias add
# writes L1 (bias_out_mem), and freed after that add
LIMB_OUT_L1_WITH_BIAS = False
# BMM_CONCAT_K: each stacked operand ([ah | ah | al], [bh ; bl ; bh]) concatenated into L1 when it takes at most
# this many bytes (0: the concat's default placement)
BMM_CONCAT_L1_BYTES = 0
# split_matmul's plain two-limb products as one product over the limbs concatenated along K (False: three products
# + two adds)
BMM_CONCAT_K = False
# fn(ah, al, bh, bl) -> (ah @ bh + ah @ bl) + al @ bh in float32 (b as [K, N]) or None; split_matmul's plain two-limb
# products without transpose_b (P @ V) as one call (None: the stock matmuls)
LIMB_BMM_FN = None


# LIMB_BMM_FN's operand limbs split straight into L1 when an operand's two limbs take at most this many bytes (0: the
# split's default placement)
BMM_LIMBS_L1_BYTES = 0


def _bmm_limbs(x):
    """split_bf16(x, 2) for LIMB_BMM_FN, into L1 within BMM_LIMBS_L1_BYTES."""
    x32 = x if x.dtype == ttnn.float32 else None
    if BMM_LIMBS_L1_BYTES and SPLIT_FN is not None and x32 is not None and x32.layout == ttnn.TILE_LAYOUT:
        if not x32.is_sharded() and 2 * 2 * math.prod(int(d) for d in x32.padded_shape) <= BMM_LIMBS_L1_BYTES:
            return tuple(SPLIT_FN(x32, ttnn.L1_MEMORY_CONFIG))
    return split_bf16(x, 2)


def _exact_bmm_k_chunks(pa_all, pb_all, patterns, mem):
    """EXACT_BMM_FN of a @ b (b as [..., K, N]) whose K does not fit the kernel at once: run over K chunks of at most
    EXACT_BMM_K_CHUNK tiles (each chunk's lane products exact, as the kernel makes them; the largest chunk that fits)
    and add the chunk outputs in float32 in K order. None when no chunk size fits."""
    k = int(pa_all[0].shape[-1])
    a_s, b_s = [int(d) for d in pa_all[0].shape], [int(d) for d in pb_all[0].shape]
    if k % TILE or len(pa_all) != 2 or len(pb_all) != 2:
        return None
    k_t = k // TILE
    ests = []
    for pattern in patterns:
        lanes = [_lane_of(i, pattern) for i in range(k)]
        y = None
        kc = min(k_t, EXACT_BMM_K_CHUNK)
        k0 = 0
        while k0 < k_t:
            k1 = min(k_t, k0 + kc)
            pa = [ttnn.slice(t, [0] * (len(a_s) - 1) + [k0 * TILE], a_s[:-1] + [k1 * TILE]) for t in pa_all]
            pb = [ttnn.slice(t, [0] * (len(b_s) - 2) + [k0 * TILE, 0], b_s[:-2] + [k1 * TILE, b_s[-1]]) for t in pb_all]
            t_ = EXACT_BMM_FN(pa, pb, lanes[k0 * TILE : k1 * TILE], False, mem)
            for x in pa + pb:
                ttnn.deallocate(x)
            if t_ is None:
                if y is not None or kc == 1:
                    return None
                kc -= 1  # the first chunk sizes the rest: the largest that fits
                continue
            y = t_ if y is None else ttnn.add(y, t_)
            k0 = k1
        ests.append(y)
    return _vote(ests)


def split_matmul(a, b, transpose_b=False, compute_kernel_config=None, exact=True, limbs=2, out_mem=None, k_tiles=None):
    """float32 a @ float32 b over bf16 limbs of both operands, keeping the limb products whose order
    (i + j) is below `limbs` (2 limbs: ah.bh + ah.bl + al.bh; 3 limbs: six terms, ~float32). With
    exact=True each term's K reduction is the exact lane sum (the lanes mask a's last dim). out_mem: the
    BMM_CONCAT_K product's output memory config (None: the matmul's default). k_tiles: optional [batch, M / 32]
    count of a's leading K tiles per output tile row past which a is exactly zero, handed to LIMB_BMM_FN (k_tiles=)."""
    cfg = precise_config()
    if not exact and limbs == 2 and LIMB_BMM_FN is not None and not transpose_b:
        # the three limb terms in one C++ program (b as [K, N]: P @ V)
        pa2, pb2 = _bmm_limbs(a), _bmm_limbs(b)
        kw = {} if k_tiles is None else {"k_tiles": k_tiles}
        y = LIMB_BMM_FN(pa2[0], pa2[1], pb2[0], pb2[1], **kw)
        for t in list(pa2) + list(pb2):
            ttnn.deallocate(t)
        if y is not None:
            return y
    own = (
        exact
        and limbs == 2
        and bool(EXACT_BMM_LIMBS_L1_BYTES)
        and EXACT_BMM_FN is not None
        and SPLIT_FN is not None
        and all(t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT and not t.is_sharded() for t in (a, b))
        and 2 * 2 * sum(math.prod(int(d) for d in t.padded_shape) for t in (a, b)) <= EXACT_BMM_LIMBS_L1_BYTES
    )
    if own:  # both operands' limbs split straight into L1 (freed before returning)
        pa_all, pb_all = tuple(SPLIT_FN(a, ttnn.L1_MEMORY_CONFIG)), tuple(SPLIT_FN(b, ttnn.L1_MEMORY_CONFIG))
    else:
        pa_all = split_bf16(a, limbs)
        pb_all = split_bf16(b, limbs)

    def _free():
        if own:
            for t in pa_all + pb_all:
                ttnn.deallocate(t)

    terms = [(pa_all[i], pb_all[j]) for i in range(limbs) for j in range(limbs) if i + j < limbs]
    pc = _bmm_full_k_config(pa_all[0], pb_all[0], transpose_b) if exact and EXACT_CORE_GRID is not None else None
    if pc is None and not exact and BMM_SPLIT_M and BMM_CORE_GRID is not None:
        pc = _bmm_split_m_config(pa_all[0], pb_all[0], transpose_b)

    def mm(p, q, **kw):
        if pc is None and not exact and BMM_CORE_GRID is not None:
            kw["core_grid"] = BMM_CORE_GRID
        return ttnn.matmul(
            p, q, transpose_b=transpose_b, compute_kernel_config=cfg, dtype=ttnn.float32, program_config=pc, **kw
        )

    if not exact and BMM_CONCAT_K and limbs == 2 and int(pa_all[0].shape[-1]) % TILE == 0:
        # the three terms as ONE product over a 3x K: [ah | ah | al] @ [bh ; bl ; bh], accumulated in the fp32 dest
        def _l1(parts):  # BMM_CONCAT_L1_BYTES: the stacked operand in L1 (freed right after the product)
            nbytes = 3 * 2 * math.prod(int(d) for d in parts[0].padded_shape)
            return {"memory_config": ttnn.L1_MEMORY_CONFIG} if 0 < nbytes <= BMM_CONCAT_L1_BYTES else {}

        a3 = ttnn.concat([pa_all[0], pa_all[0], pa_all[1]], dim=-1, **_l1(pa_all))
        b3 = ttnn.concat([pb_all[0], pb_all[1], pb_all[0]], dim=-1 if transpose_b else -2, **_l1(pb_all))
        pc3 = _bmm_split_m_config(a3, b3, transpose_b) if BMM_SPLIT_M and BMM_CORE_GRID is not None else None
        kw = {} if pc3 is not None or BMM_CORE_GRID is None else {"core_grid": BMM_CORE_GRID}
        if out_mem is not None:
            kw["memory_config"] = out_mem
        y = ttnn.matmul(
            a3, b3, transpose_b=transpose_b, compute_kernel_config=cfg, dtype=ttnn.float32, program_config=pc3, **kw
        )
        ttnn.deallocate(a3)
        ttnn.deallocate(b3)
        return y
    if not exact:
        y = None
        for pa, pb in terms:
            t = mm(pa, pb)
            y = t if y is None else ttnn.add(y, t)
        return y
    # small products keep their lane copies (one at a time), products and running sums in L1
    a_s, b_s = [int(d) for d in pa_all[0].padded_shape], [int(d) for d in pb_all[0].padded_shape]
    out_bytes = 4 * math.prod(a_s[:-1]) * (b_s[-2] if transpose_b else b_s[-1])
    l1 = bool(EXACT_BMM_L1_BYTES) and out_bytes <= EXACT_BMM_L1_BYTES
    kw = {"memory_config": ttnn.L1_MEMORY_CONFIG} if l1 else {}
    ests = []
    if EXACT_BMM_FN is not None:
        k = int(pa_all[0].shape[-1])
        mem = ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG
        for pattern in _patterns(exact):
            y = EXACT_BMM_FN(pa_all, pb_all, [_lane_of(i, pattern) for i in range(k)], transpose_b, mem)
            if y is None:
                break
            ests.append(y)
        else:
            out = _vote(ests)
            _free()
            return ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG) if l1 else out
        ests = []
        if EXACT_BMM_K_CHUNK and not transpose_b:
            out = _exact_bmm_k_chunks(pa_all, pb_all, _patterns(exact), mem)
            if out is not None:
                _free()
                return ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG) if l1 else out
    for pattern in _patterns(exact):
        y = None
        for pa, pb in terms:
            for m in _lane_masks(pa.device(), pa.shape[-1], pa.dtype, pattern):
                lane = ttnn.multiply(pa, m, **kw)
                t = mm(lane, pb, **kw)
                ttnn.deallocate(lane)
                y = t if y is None else ttnn.add(y, t, **kw)
        ests.append(y)
    out = _vote(ests)
    _free()
    return ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG) if l1 else out


def pad_rows(array, s_pad):
    out = np.zeros((s_pad,) + array.shape[1:], dtype=np.float32)
    out[: array.shape[0]] = array
    return out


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
        # LINEAR_BIAS_FUSED's bias rows, built on host: the bias rounded to bf16 by ttnn's own conversion (as uploaded),
        # replicated over a tile's rows, tilized on host and moved to the device (no device op, never in a trace)
        b16 = ttnn.to_torch(ttnn.from_torch(bqkv, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)).float()
        rows = b16.expand(1, 1, TILE, -1).contiguous()
        rows = ttnn.from_torch(rows, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard_mapper(device, -1))
        _BIAS_ROWS[id(self.bqkv)] = (self.bqkv, ttnn.to_device(rows, device))
        # proj: row-parallel -- input rows are head-major, so chip d's rows match its local heads.
        self.wproj = upload(
            device, torch_module.proj.weight.detach().float().t().contiguous(), mapper=shard_mapper(device, 0)
        )
        self.bproj = upload(device, torch_module.proj.bias.detach().float().reshape(1, 1, 1, -1))
        # add_to's bias rows likewise built on host: bproj's bf16 value in float32 over a tile's rows
        pb = torch_module.proj.bias.detach().float().reshape(1, -1)
        pb16 = ttnn.to_torch(ttnn.from_torch(pb, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)).float()
        prows = ttnn.from_torch(
            pb16.expand(TILE, -1).contiguous(),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=replicate(device),
        )
        self._b_rows = ttnn.to_device(prows, device)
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

    def forward_padded(self, x, tt_cos, tt_sin, tt_mask):
        """x: [N, 1, s_pad, C] replicated (N independent images) -> [N, 1, s_pad, C] (bias included).
        tt_cos / tt_sin [1, 1, s_pad, D] and tt_mask [1, 1, s_pad, s_pad] broadcast over N."""
        D, hp = self.head_dim, self.local_heads
        n, s_pad = x.shape[0], x.shape[-2]
        if self.precise:
            return self._forward_precise(x, tt_cos, tt_sin, tt_mask)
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

    def add_to(self, x, residual, tt_cos, tt_sin, tt_mask, out_mem=None):
        """residual + self.forward_padded(x, ...), with the output projection's exact TP reduce, its bias and the
        residual add in one per-device pass (exact_all_reduce_add: residual + (sum + bias), the same float32 adds
        in the same order); None, with nothing run, where that path does not apply (the caller runs both)."""
        if not (self.precise and self.tp > 1 and A2A_RESIDUAL_FN is not None and A2A_REDUCE):
            return None
        shape = list(residual.shape)
        one = A2A_ROW_FOLD and len(shape) == 4 and shape[0] == 1 and shape[2] % (32 * self.tp) == 0
        if len(shape) != 4 or shape[1] != 1 or (shape[0] != self.tp and not one) or residual.dtype != ttnn.float32:
            return None
        return self._forward_precise(x, tt_cos, tt_sin, tt_mask, residual=residual, out_mem=out_mem)

    def _forward_precise(self, x, tt_cos, tt_sin, tt_mask, residual=None, out_mem=None):
        D, hp = self.head_dim, self.local_heads
        n, s_pad = x.shape[0], x.shape[-2]
        loc = hp * D
        cfg = self.compute_cfg
        L = getattr(self, "limbs", 2)
        ex = getattr(self, "exact", True)
        qkv = split_linear(x, self.wqkv, bias=self.bqkv, compute_kernel_config=cfg, exact=ex, limbs=L)

        def _heads(i):
            if VISION_HEADS_FN is not None:
                t = VISION_HEADS_FN(qkv, i * loc, hp, D, ttnn.DRAM_MEMORY_CONFIG)
                if t is not None:
                    return t
            t = ttnn.slice(qkv, [0, 0, 0, i * loc], [n, 1, s_pad, (i + 1) * loc])
            t = ttnn.reshape(t, (n, s_pad, hp, D))
            return ttnn.permute(t, (0, 2, 1, 3))

        q, k, v = _heads(0), _heads(1), _heads(2)
        cos = tt_cos if tt_cos.dtype == ttnn.float32 else ttnn.typecast(tt_cos, ttnn.float32)
        sin = tt_sin if tt_sin.dtype == ttnn.float32 else ttnn.typecast(tt_sin, ttnn.float32)

        def _rope(t):
            if VISION_ROPE_FN is not None:
                out = VISION_ROPE_FN(t, cos, sin, ttnn.DRAM_MEMORY_CONFIG)
                if out is not None:
                    ttnn.deallocate(t)
                    return out
            if not (0 < 4 * math.prod([int(d) for d in t.padded_shape]) <= VISION_ROPE_L1_BYTES):
                return ttnn.add(ttnn.multiply(t, cos), ttnn.multiply(rotate_half(t), sin))
            # the rotation's intermediates in L1; only the result goes to DRAM
            l1 = ttnn.L1_MEMORY_CONFIG
            a = ttnn.multiply(t, cos, memory_config=l1)
            r = rotate_half(t, l1)
            b = ttnn.multiply(r, sin, memory_config=l1)
            ttnn.deallocate(r)
            out = ttnn.add(a, b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(a)
            ttnn.deallocate(b)
            return out

        q, k = _rope(q), _rope(k)
        mask = tt_mask if tt_mask.dtype == ttnn.float32 else ttnn.typecast(tt_mask, ttnn.float32)
        qk_ex = VISION_QK_PATTERNS if ex and VISION_QK_PATTERNS else ex
        scores = split_matmul(q, k, transpose_b=True, compute_kernel_config=cfg, exact=qk_ex, limbs=L)
        if VISION_FUSED_SCALE_MASK:  # the logit scale as the mask add's input activation (one pass)
            scale = [ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, self.scale)]
            scores = ttnn.add(scores, mask, input_tensor_a_activations=scale)
        else:
            scores = ttnn.add(ttnn.multiply(scores, self.scale), mask)
        # explicit float32 softmax (the fused op mis-scales some masked window rows: one token of block
        # 12 measured 6.7% off with exact inputs)
        if VISION_SOFTMAX_FN is not None:  # the max / subtract / exp / sum / divide chain as one kernel
            probs = VISION_SOFTMAX_FN(scores, None, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(scores)
        else:
            mx = ttnn.max(scores, dim=-1, keepdim=True)
            e = ttnn.exp(ttnn.subtract(scores, mx))
            probs = ttnn.divide(e, ttnn.sum(e, dim=-1, keepdim=True, compute_kernel_config=cfg))
        pv_ex = VISION_PV_PATTERNS if ex and VISION_PV_PATTERNS else ex
        o = split_matmul(probs, v, compute_kernel_config=cfg, exact=pv_ex, limbs=L)
        merged = VISION_MERGE_FN(o, ttnn.DRAM_MEMORY_CONFIG) if VISION_MERGE_FN is not None else None
        if merged is not None:
            ttnn.deallocate(o)
            o = merged
        else:
            o = ttnn.permute(o, (0, 2, 1, 3))
            o = ttnn.reshape(o, (n, 1, s_pad, loc))
        out = split_linear(o, self.wproj, compute_kernel_config=cfg, exact=ex, limbs=L)
        b32 = None
        if residual is not None:  # add_to: residual + (reduce + bias) in the reduce's pass
            r = exact_all_reduce_add(out, self.device, residual, self._b_rows, out_mem=out_mem)
            if r is not None and r[1]:
                return r[0]
            b32 = ttnn.typecast(self.bproj, ttnn.float32)
            if r is not None:  # the reduce ran, the bias and the residual add did not
                y = ttnn.add(r[0], b32)
                return ttnn.add(residual, y, **({} if out_mem is None else {"memory_config": out_mem}))
        if self.tp > 1:
            out = exact_all_reduce(out, self.device)
        # float32 bias: adding a bf16 tensor to a float32 one rounds the SUM to bf16 (~4e-4 relative)
        b32 = ttnn.typecast(self.bproj, ttnn.float32) if b32 is None else b32
        y = ttnn.add(out, b32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if out.memory_config().buffer_type == ttnn.BufferType.L1:
            ttnn.deallocate(out)
        if residual is not None:
            return ttnn.add(residual, y, **({} if out_mem is None else {"memory_config": out_mem}))
        return y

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
