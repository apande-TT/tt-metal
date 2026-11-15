# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Native TTNN port of `bidirectional_attention` (`acoustic_transformer.layers.0.attention`).

The canonical `models/tt_transformers/tt/attention.py` is not usable here: it builds itself from
`ModelArgs`, which resolves the model through `AutoConfig`, and this checkpoint is a native Mistral
`consolidated.safetensors` with no `config.json` / `model_type` -- `ModelArgs` raises before
reading a weight. Its math is also the wrong math (see below). So this is a direct ttnn forward
over the resolved submodule's own weights.

Despite tensor names identical to the text backbone (`wq/wk/wv/wo`), this attention is
**bidirectional and RoPE-free**: no positional encoding and no causal mask, so SDPA runs with
`is_causal=False` and nothing is rotated. The `rope_theta: 10000.0` under
`acoustic_transformer_args` in `params.json` is dead config -- `AcousticTransformerArgs` has no
such field.

GQA 32 query heads over 8 KV heads, head_dim 128, dim 3072, no biases. The reference returns
`wo(...).squeeze(0)`, i.e. `[S, dim]`; a leading-1 reshape is metadata only, so keeping rank
`[1, S, dim]` compares the same elements in the same order.

BATCH AXIS. The leading bound is read from the tensor, never assumed to be 1: a `[B, 1, S, dim]`
input keeps all B samples and comes back at rank 4, while the rank-<=3 input the component test
feeds is unchanged. A hardcoded leading 1 would silently drop samples 1..B-1.

`attn_mask=` is an additive mask applied to the scores (the flow-matching sampler pads its
3-token sequence to one 32-row tile and blocks columns 3..31). The whole attention runs in
float32 against bfloat16 weights at HiFi4 + `fp32_dest_acc_en` -- see `_attention` for why it is
written out instead of calling SDPA.
"""

from __future__ import annotations

import math

import torch

import ttnn
from models.demos.voxtral_4b_tts_2603.tt import cpp_pv_dec, cpp_scores_diag, cpp_softmax, cpp_softmax_diag

_COMPUTE = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True
)


# Tall (>= 8 tile rows) linears are compute-bound, so they run one fidelity rung below HiFi4.
_TALL_COMPUTE = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True
)
_TILE_BYTES = {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}
_L1_BUDGET = 1_100_000

# The fastest (per_core_N, K block) measured for the acoustic transformer's short float32 x bf16 linears on the
# P150 grid, by (row tiles, K tiles, N tiles), trace-timed per call. In a narrow K block each core's weight
# stream overlaps its math from the first block on; the widest block that fits L1 makes every core wait out a
# whole block first and leaves the last block's math after the stream. A narrower block regroups the same
# float32 K sum (within 2e-6 of the widest, 250x under the tf32 rounding of the activation itself). Listed
# shapes skip `_down_2d`, whose 2D grid streams the weight through one core per grid column.
_SHORT_TUNED = {
    (6, 96, 288): (3, 3),  # FFN gate / up, 192 rows: 193 -> 155 us
    (6, 96, 192): (2, 6),  # fused QKV, 192 rows: 125 -> 107 us
    (2, 96, 288): (3, 4),  # readout FFN gate / up, 64 rows: 161 -> 142 us
    (2, 288, 96): (2, 4),  # readout FFN down, 64 rows: 160 -> 140 us
    (2, 128, 96): (2, 4),  # readout o_proj, 64 rows: 81 -> 66 us
}


_MCAST_CFGS = {}


def _mcast_cfg(x, w, rows, out_dtype):
    """`_search_mcast_cfg`, searched once per shape: it reads nothing else, and searching costs the host more
    than dispatching the matmul it configures."""
    grid = x.device().compute_with_storage_grid_size()
    key = (int(grid.x), int(grid.y), int(rows), x.dtype, tuple(int(d) for d in w.shape), w.dtype, out_dtype)
    if key not in _MCAST_CFGS:
        _MCAST_CFGS[key] = _search_mcast_cfg(x, w, rows, out_dtype)
    return _MCAST_CFGS[key]


def _search_mcast_cfg(x, w, rows, out_dtype):
    """A full-grid 2D-multicast program config for a tall `[rows, K] x [K, N]` linear, or None.

    Left to itself ttnn picks a partial grid with small K-blocks for these shapes. This spreads M
    over the grid rows and N over the grid columns, takes the widest K-block whose double-buffered
    in0/in1 blocks plus the output block fit L1, and the largest subblock fp32 DEST allows (4 tiles).
    None when even the output block alone does not fit, so the caller keeps ttnn's default.
    """
    grid = x.device().compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    mt, kt, nt = rows // 32, int(w.shape[-2]) // 32, int(w.shape[-1]) // 32
    per_m, per_n = -(-mt // gy), -(-nt // gx)
    size = lambda dt: _TILE_BYTES.get(dt, 2048)
    fixed = per_m * per_n * (size(out_dtype) + (0 if out_dtype == ttnn.float32 else 4096))
    kb = next(
        (
            c
            for c in (16, 8, 4, 2, 1)
            if kt % c == 0 and fixed + 2 * c * (per_m * size(x.dtype) + per_n * size(w.dtype)) <= _L1_BUDGET
        ),
        None,
    )
    if kb is None:
        return None
    sub = max(
        ((h, s) for h in range(1, 5) for s in range(1, 5) if h * s <= 4 and per_m % h == 0 and per_n % s == 0),
        key=lambda hs: (hs[0] * hs[1], hs[1]),
    )
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=kb,
        out_subblock_h=sub[0],
        out_subblock_w=sub[1],
        per_core_M=per_m,
        per_core_N=per_n,
        transpose_mcast=False,
        fused_activation=None,
    )


def _short_cfg(x, w, rows, out_dtype, k_block=None):
    """A 1D in0-multicast config for a SHORT (1..7 tile rows) linear, or None.

    Such a linear is bound by streaming its weight, so every core should own a slice of N and
    read only its own weight columns while the small activation is multicast to all of them.
    Left to itself ttnn gives it small K-blocks, and each block is a multicast round trip that
    every core waits on; this takes the widest K-block that fits L1.
    """
    grid = x.device().compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    mt, kt, nt = rows // 32, int(w.shape[-2]) // 32, int(w.shape[-1]) // 32
    per_n = next(p for p in range(-(-nt // (gx * gy)), nt + 1) if nt % p == 0)
    tuned = None if k_block else _SHORT_TUNED.get((mt, kt, nt))
    if tuned:
        per_n = tuned[0]
    size = lambda dt: _TILE_BYTES.get(dt, 2048)
    fixed = mt * per_n * (size(out_dtype) + (0 if out_dtype == ttnn.float32 else 4096))
    kb = next(
        (
            c
            for c in ((k_block,) if k_block else (tuned[1],) if tuned else (32, 24, 16, 12, 8, 6, 4, 3, 2, 1))
            if kt % c == 0 and fixed + 2 * c * (mt * size(x.dtype) + per_n * size(w.dtype)) <= _L1_BUDGET
        ),
        None,
    )
    if kb is None:
        return None
    sub = max(
        ((h, s) for h in range(1, 5) for s in range(1, 5) if h * s <= 4 and mt % h == 0 and per_n % s == 0),
        key=lambda hs: (hs[0] * hs[1], hs[1]),
    )
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=kb,
        out_subblock_h=sub[0],
        out_subblock_w=sub[1],
        per_core_M=mt,
        per_core_N=per_n,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


def _lin(x, w, **kwargs):
    """`ttnn.linear` with the leading batch folded into M, so the weight streams ONCE.

    A `[B, 1, S, K]` activation against a 2-D weight runs as B separate `S x K x N` matmuls that
    each re-read the whole weight from DRAM; `[1, 1, B*S, K]` is one matmul that reads it once.
    Tall results (>= 8 tile rows) also get a hand-sized full-grid program config.
    """
    shape = [int(d) for d in x.shape]
    lead = 1
    for d in shape[:-2]:
        lead *= d
    rows = lead * shape[-2]
    if rows >= 256 and rows % 32 == 0 and "program_config" not in kwargs:
        cfg = _mcast_cfg(x, w, rows, kwargs.get("dtype") or x.dtype)
        if cfg is not None:
            kwargs["program_config"] = cfg
        kwargs["compute_kernel_config"] = _TALL_COMPUTE
    elif 32 <= rows < 256 and rows % 32 == 0 and "program_config" not in kwargs:
        cfg = _short_cfg(x, w, rows, kwargs.get("dtype") or x.dtype)
        if cfg is not None:
            kwargs["program_config"] = cfg
    if lead == 1:
        return ttnn.linear(x, w, **kwargs)
    y = ttnn.linear(ttnn.reshape(x, [1, 1, rows, shape[-1]]), w, **kwargs)
    return ttnn.reshape(y, shape[:-1] + [int(y.shape[-1])])


def _bmm(a, b, per_core_m=None, transpose_b=False, dtype=None, memory_config=None):
    """Head-batched `a @ b` spread over the full grid.

    Without a program config the `[B, H, 32, 128] x [B, H, 128, 32]` score product lands on ONE
    core (and probs @ V on four), running B*H tiny matmuls back to back. The reuse config makes
    every (batch, head) output block its own work unit, so they fan out across the grid.
    """
    m, k, n = int(a.shape[-2]) // 32, int(a.shape[-1]) // 32, int(b.shape[-2 if transpose_b else -1]) // 32
    grid = a.device().compute_with_storage_grid_size()
    batch = 1
    for d in list(a.shape)[:-2]:
        batch *= int(d)
    # A core that owns several output blocks steps a WHOLE batch (M x K tiles of `a`) between them,
    # so while M is split into blocks there must be no more blocks than cores -- otherwise a core's
    # second M block reads and writes the next head's rows (the 192-row compact acoustic attention,
    # 8 x 24 blocks, and the codec attention regression 27033d4462).
    per_m = next(
        p
        for p in range(min(per_core_m or m, m), m + 1)
        if m % p == 0 and (p == m or batch * (m // p) <= grid.x * grid.y)
    )
    cfg = ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        in0_block_w=k,
        out_subblock_h=1,
        # Must divide per_core_N; fp32 DEST holds 4 tiles.
        out_subblock_w=max(w for w in range(1, 5) if n % w == 0),
        per_core_M=per_m,
        per_core_N=n,
    )
    return ttnn.matmul(
        a,
        b,
        transpose_b=transpose_b,
        program_config=cfg,
        compute_kernel_config=_COMPUTE,
        dtype=dtype,
        memory_config=memory_config,
    )


def _leading(shape) -> int:
    """The product of every axis before `[seq, dim]` -- the real batch, from the tensor."""
    batch = 1
    for d in list(shape)[:-2]:
        batch *= int(d)
    return batch


def _down_2d(x, w, **kwargs):
    """The FFN down projection of a SHORT (1-7 tile row) activation on the full grid, as a 2D multicast.

    The 1D in0-multicast config `_lin` gives it puts one output column tile on each of 96 cores and
    leaves ONE core to read and multicast the whole float32 activation (7 MB at 192 rows) block by
    block, which every weight reader waits on. Here M goes over the grid rows (one activation row
    sender each) and N over the grid columns, at `_short_cfg`'s own K block, so each output tile
    sums the same K blocks in the same order. Falls back to `_lin`'s choice when the blocks outgrow L1,
    and keeps it for the shapes `_SHORT_TUNED` lists.
    """
    shape = [int(d) for d in x.shape]
    rows = 1
    for d in shape[:-1]:
        rows *= d
    tuned = (rows // 32, int(w.shape[-2]) // 32, int(w.shape[-1]) // 32) in _SHORT_TUNED
    if 32 <= rows < 256 and rows % 32 == 0 and "program_config" not in kwargs and not tuned:
        grid = x.device().compute_with_storage_grid_size()
        gx, gy = int(grid.x), int(grid.y)
        mt, nt = rows // 32, int(w.shape[-1]) // 32
        out_dtype = kwargs.get("dtype") or x.dtype
        kb = getattr(_short_cfg(x, w, rows, out_dtype), "in0_block_w", None)
        per_n = -(-nt // gx)
        size = lambda dt: _TILE_BYTES.get(dt, 2048)
        fits = kb and 2 * kb * (size(x.dtype) + per_n * size(w.dtype)) + per_n * 2 * 4096 <= _L1_BUDGET
        if fits and mt <= gy:
            kwargs["program_config"] = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(gx, gy),
                in0_block_w=kb,
                out_subblock_h=1,
                out_subblock_w=max(s for s in range(1, 5) if per_n % s == 0),
                per_core_M=1,
                per_core_N=per_n,
                transpose_mcast=False,
                fused_activation=None,
            )
    return _lin(x, w, **kwargs)


def _from_torch(t, device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    t = t.to(torch.bfloat16) if dtype == ttnn.bfloat16 else t.to(torch.float32)
    if layout == ttnn.TILE_LAYOUT and t.numel() <= 262144:
        # A small tensor (a gamma, a bias, a layer scale) tilizes on the HOST: tilized on the device it is
        # a whole single-core op (~80 us for a 1 x 1024 float32 row) at load time.
        mapper = ttnn.ReplicateTensorToMesh(device) if device.__class__.__name__ == "MeshDevice" else None
        return ttnn.to_device(ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=mapper), device)
    if device.__class__.__name__ == "MeshDevice":
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=layout,
            device=device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(device),
        )
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device)


def _attention(h, wqkv, wo, n_heads, n_kv_heads, scale, attn_mask):
    """GQA attention, bidirectional and non-causal, entirely in float32.

    NOT `ttnn.transformer.scaled_dot_product_attention`. SDPA rejects float32
    (`sdpa_device_operation.cpp:43`), so it forces Q/K/V down to bfloat16, and its softmax carries
    ~6e-3 of ABSOLUTE error on the attention probabilities -- measured on this chip against a
    float64 reference, and `ttnn.softmax` on its own is just as bad (6.2e-3) at either dtype and
    with `numeric_stable` either way. The same softmax written out as
    `max / exp / sum / divide` in float32 holds 6e-8. The sampler this feeds rounds onto 21
    levels 0.1 apart in x, so 6e-3 on a probability is worth roughly 7% of the output codes;
    6e-8 is worth none of them. The sequence here is one 32-row tile, so the explicit form costs
    four small ops per block and nothing measurable in time.

    The query heads are GROUPED BY KV HEAD rather than K/V being repeat_interleaved: query head
    h reads KV head h // repeats (the reference's `repeat_kv` mapping), and those `repeats` heads
    are contiguous, so `[B, H, S, D]` read as `[B, H_kv, repeats * S, D]` is a free view whose
    batch dims line up with K/V's. No K/V tensor is materialised `repeats` times. The mask only
    ever blocks COLUMNS, so its first row broadcasts over every stacked query row.
    """
    qkv = _lin(h, wqkv, dtype=ttnn.float32, compute_kernel_config=_COMPUTE)
    q, k, v = ttnn.experimental.nlp_create_qkv_heads(
        qkv, num_heads=n_heads, num_kv_heads=n_kv_heads, transpose_k_heads=False
    )
    batch, _, seq, head_dim = (int(d) for d in q.shape)
    repeats = n_heads // n_kv_heads
    q = ttnn.reshape(q, [batch, n_kv_heads, repeats * seq, head_dim])

    # The reference scales the QUERY before the product, not the scores after it.
    scores = _bmm(q if scale is None else ttnn.multiply(q, scale), ttnn.transpose(k, -2, -1))
    if attn_mask is not None:
        if int(attn_mask.shape[-2]) != 1:
            attn_mask = ttnn.slice(attn_mask, [0, 0, 0, 0], [1, 1, 1, int(attn_mask.shape[-1])])
        scores = ttnn.add(scores, attn_mask)
    weights = ttnn.subtract(scores, ttnn.max(scores, dim=-1, keepdim=True), activations=[ttnn.UnaryOpType.EXP])
    weights = ttnn.divide(weights, ttnn.sum(weights, dim=-1, keepdim=True))

    out = ttnn.reshape(_bmm(weights, v), [batch, n_heads, seq, head_dim])
    return _lin(
        ttnn.experimental.nlp_concat_heads(out),
        wo,
        dtype=ttnn.float32,
        compute_kernel_config=_COMPUTE,
    )


_COMPACT_MASKS = {}
_COMPACT_ROWS = (96, 192)

# Samples a compact attention group. The compact rows go group by group with each group's tokens contiguous --
# row `g * tokens * _GROUP + t * _GROUP + i` is token t of sample `g * _GROUP + i` -- so every key a sample
# attends lies in its own group. The groups ride the batch axis as separate sequences, and no row scores the
# other groups' keys, whose softmax weights the mask makes exactly 0 anyway.
_GROUP = 32


def _groups(rows, tokens):
    """The sample groups of a `rows`-row compact sequence: one when its samples are not a multiple of `_GROUP`."""
    samples = rows // tokens
    return samples // _GROUP if samples % _GROUP == 0 else 1


def _compact_sequence(parts):
    """The compact sequence `[1, 1, tokens * R, dim]` of the per-token `[1, 1, R, dim]` rows, in group order."""
    tokens = len(parts)
    samples, dim = int(parts[0].shape[-2]), int(parts[0].shape[-1])
    groups = _groups(tokens * samples, tokens)
    if groups == 1:
        return ttnn.concat(parts, dim=2)
    split = [ttnn.reshape(p, [groups, 1, samples // groups, dim]) for p in parts]
    return ttnn.reshape(ttnn.concat(split, dim=2), [1, 1, tokens * samples, dim])


def _first_token(h, tokens):
    """Token 0's rows of a compact sequence `[1, 1, tokens * R, dim]`, as `[1, 1, R, dim]` in sample order."""
    rows, dim = int(h.shape[-2]), int(h.shape[-1])
    groups = _groups(rows, tokens)
    if groups == 1:
        return ttnn.slice(h, [0, 0, 0, 0], [1, 1, rows // tokens, dim])
    seq = rows // groups
    first = ttnn.slice(ttnn.reshape(h, [groups, 1, seq, dim]), [0, 0, 0, 0], [groups, 1, seq // tokens, dim])
    return ttnn.reshape(first, [1, 1, rows // tokens, dim])


def _compact_mask(device, rows, tokens, repeats, q_rows=None):
    """Additive `[1, 1, repeats * rows, rows]` mask letting a row of one group attend only to its own sample.

    Row/column `t * R + r` of a group is token t of its sample r, so the allowed pairs are those with equal
    `index % R`; the `repeats` grouped query heads stack the same pattern vertically. One per
    (device, rows) shape, shared by every block and group, created at build time for the usual row counts
    so nothing is allocated inside a trace.
    """
    q_rows = rows if q_rows is None else q_rows
    key = (id(device), rows, tokens, repeats, q_rows)
    mask = _COMPACT_MASKS.get(key)
    if mask is None:
        sample = torch.arange(rows) % (rows // tokens)
        blk = torch.where(sample[:q_rows, None] == sample[None, :], 0.0, -1.0e9)
        mask = _from_torch(blk.repeat(repeats, 1).reshape(1, 1, repeats * q_rows, rows), device, dtype=ttnn.float32)
        _COMPACT_MASKS[key] = mask
    return mask


def _split_heads(qkv, n_heads, n_kv_heads):
    """`nlp_create_qkv_heads` on the fused `[G, 1, rows, (H + 2 H_kv) * D]` projection, split over HEADS.

    The fused q/k/v mode deals out one work unit per 32-row tile, so a 96-row compact projection
    runs on 3 cores. Its Q-only mode (`num_kv_heads=0`) deals out (row tile, head) pairs instead;
    q, k and v are the fused layout's consecutive head ranges, so the three are slices of one split.
    """
    total = n_heads + 2 * n_kv_heads
    heads, _, _ = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=total, num_kv_heads=0, transpose_k_heads=False)
    b, _, s, d = (int(v) for v in heads.shape)
    q = ttnn.slice(heads, [0, 0, 0, 0], [b, n_heads, s, d])
    k = ttnn.slice(heads, [0, n_heads, 0, 0], [b, n_heads + n_kv_heads, s, d])
    v = ttnn.slice(heads, [0, n_heads + n_kv_heads, 0, 0], [b, total, s, d])
    return q, k, v


def _compact_attention(h, wqkv, wo, n_heads, n_kv_heads, scale, tokens, readout=False):
    """The same attention on the COMPACT layout: `[1, 1, tokens * R, dim]` in `_compact_sequence`'s group order.

    No 32-row pad per sample, so nothing downstream computes on 29 padding rows. Each group of `_GROUP`
    samples is one sequence on the batch axis and a constant mask keeps each row to its own sample's
    tokens, so this is ordinary head-batched attention with last-axis reductions -- no per-key
    loop and no batch-axis reduction (which ttnn implements with a full permute) -- over a group's keys.
    """
    rows = int(h.shape[-2])
    groups = _groups(rows, tokens)
    seq = rows // groups
    repeats = n_heads // n_kv_heads
    # bf16 q/k/v for the head split; the scores come back float32 for the softmax.
    # Widest K blocks: the bf16 output is also the L1 partial-sum format, so fewer blocks round fewer times.
    qkv = _lin(
        h,
        wqkv,
        dtype=ttnn.float32,
        compute_kernel_config=_TALL_COMPUTE,
        program_config=_short_cfg(h, wqkv, rows, ttnn.float32),
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    q_tiles = 1 if readout else tokens
    if (
        scale is None
        and seq == tokens * 32
        and cpp_pv_dec.enabled()
        and cpp_scores_diag.supports(qkv, groups, n_heads, n_kv_heads, tokens, q_tiles)
    ):
        # A group of 32 samples leaves the mask only the diagonal of each score tile: the scores read q and k
        # in place from the projection and keep those (tt/cpp_scores_diag), the softmax runs on them alone
        # (tt/cpp_softmax_diag) and the P@V rebuilds the weight tiles, reading V in place -- bit for bit the
        # head split, score matmul, cpp_softmax and cpp_pv_dec below.
        raw = cpp_scores_diag.apply(qkv, groups, n_heads, n_kv_heads, tokens, q_tiles)
        pk = cpp_softmax_diag.apply(raw)
        ttnn.deallocate(raw)
        merged = cpp_pv_dec.apply_diag(
            pk,
            qkv,
            groups,
            n_heads,
            n_kv_heads,
            tokens,
            q_tiles,
            cpp_scores_diag.PACK,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        ttnn.deallocate(pk)
        return _down_2d(
            merged,
            wo,
            dtype=ttnn.float32,
            compute_kernel_config=_TALL_COMPUTE,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
    q, k, v = _split_heads(ttnn.reshape(qkv, [groups, 1, seq, int(qkv.shape[-1])]), n_heads, n_kv_heads)
    head_dim = int(q.shape[-1])
    # After the last block only token 0 is read out, so only its queries (each group's first seq / tokens
    # rows) go through the scores, softmax, context and o_proj. Every token's k/v is still needed.
    q_rows = seq // tokens if readout else seq
    if readout:
        q = ttnn.slice(q, [0, 0, 0, 0], [groups, n_heads, q_rows, head_dim])
    q = ttnn.reshape(q, [groups, n_kv_heads, repeats * q_rows, head_dim])

    q = q if scale is None else ttnn.multiply(q, scale)
    # 3 tile rows a core (64 cores), not 2 (96): each (head, key block) is re-read by 4 M blocks
    # instead of 6, a third fewer input tiles for the memory-bound scores.
    # The float32 scores land in L1 for the softmax alone, which writes DRAM and frees them, so nothing
    # big holds L1 through the softmax and the FFN behind it.
    raw = _bmm(q, k, per_core_m=3, transpose_b=True, dtype=ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
    cmask = _compact_mask(h.device(), seq, tokens, repeats, q_rows)
    if cpp_softmax.supports(raw, cmask):
        # The mask add and the whole softmax in ONE pass over the scores (tt/cpp_softmax): the same
        # float32 SFPU primitives in the same order as the five-op chain below, bit-identical.
        weights = cpp_softmax.apply(raw, cmask)
        ttnn.deallocate(raw)
    else:
        scores = ttnn.add(raw, cmask, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(raw)
        weights = ttnn.subtract(scores, ttnn.max(scores, dim=-1, keepdim=True), activations=[ttnn.UnaryOpType.EXP])
        weights = ttnn.divide(weights, ttnn.sum(weights, dim=-1, keepdim=True))

    # float32 context, into L1: o_proj is its only reader.
    if cpp_pv_dec.supports_rows(weights, v):
        # The C++ P@V, one (group, kv head, query tile row) unit a core, each writing its context tiles
        # straight to their place in the head-merged rows o_proj reads -- no head merge or reshard after it.
        merged = cpp_pv_dec.apply(weights, v, rb=seq // 32, memory_config=ttnn.L1_MEMORY_CONFIG, merge_heads=repeats)
    else:
        out = ttnn.reshape(_bmm(weights, v, per_core_m=3, dtype=ttnn.float32), [groups, n_heads, q_rows, head_dim])
        if groups == 1:
            merged = _concat_heads(out)
        else:
            merged = ttnn.experimental.nlp_concat_heads(out, memory_config=ttnn.L1_MEMORY_CONFIG)
            merged = ttnn.reshape(merged, [1, 1, groups * q_rows, n_heads * head_dim])
    # o_proj is a short, wide-K linear like the FFN down: the full grid as a 2D multicast (`_down_2d`).
    return _down_2d(
        merged,
        wo,
        dtype=ttnn.float32,
        compute_kernel_config=_TALL_COMPUTE,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )


def _concat_heads(out):
    """`nlp_concat_heads` with one HEAD per core instead of one 32-row tile per core.

    Interleaved, the op deals out a work unit per row tile, so 96 rows run on 3 cores (54 us).
    Height-sharded one head per core, every core copies its own head into its own column block
    of a width-sharded result; the result goes back to interleaved L1 for o_proj.
    """
    _, n_heads, rows, head_dim = (int(d) for d in out.shape)
    grid = out.device().compute_with_storage_grid_size()
    cores = ttnn.num_cores_to_corerangeset(n_heads, grid, row_wise=True)
    in_cfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, [rows, head_dim], ttnn.ShardOrientation.ROW_MAJOR),
    )
    out_cfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, [rows, head_dim], ttnn.ShardOrientation.ROW_MAJOR),
    )
    merged = ttnn.experimental.nlp_concat_heads(ttnn.to_memory_config(out, in_cfg), memory_config=out_cfg)
    return ttnn.to_memory_config(merged, ttnn.L1_MEMORY_CONFIG)


def build(device, torch_module):
    attn = torch_module
    n_heads = int(attn.n_local_heads)
    n_kv_heads = int(attn.n_local_kv_heads)
    head_dim = int(attn.head_dim)
    dim = int(attn.wq.in_features)
    out_dim = int(attn.wo.out_features)
    scale = 1.0 / math.sqrt(head_dim)

    wqkv = _from_torch(
        torch.cat(
            [
                # The query scale folded into Wq: the reference scales the query before the product.
                attn.wq.weight.detach().float().transpose(0, 1) * scale,
                attn.wk.weight.detach().float().transpose(0, 1),
                attn.wv.weight.detach().float().transpose(0, 1),
            ],
            dim=-1,
        ).contiguous(),
        device,
        dtype=ttnn.bfloat16,
    )
    wo = _from_torch(attn.wo.weight.detach().transpose(0, 1).contiguous(), device, dtype=ttnn.bfloat16)
    for rows in _COMPACT_ROWS:
        _compact_mask(device, rows, 3, n_heads // n_kv_heads)
        _compact_mask(device, rows, 3, n_heads // n_kv_heads, rows // 3)

    def bidirectional_attention(x, attn_mask=None, tokens=None, readout=False, **kwargs):
        if tokens:
            return _compact_attention(x, wqkv, wo, n_heads, n_kv_heads, None, tokens, readout)
        seq = int(x.shape[-2])
        batch = _leading(x.shape)
        rank = len(list(x.shape))

        # A bf16 input (a norm that already narrowed its output) feeds the qkv matmul as-is; the
        # projection writes float32, so the attention itself stays float32 either way.
        h = ttnn.reshape(x, [batch, 1, seq, dim])
        out = _attention(h, wqkv, wo, n_heads, n_kv_heads, None, attn_mask)
        if rank >= 4:
            return ttnn.reshape(out, [batch, 1, seq, out_dim])
        return ttnn.reshape(out, [batch, seq, out_dim])

    return bidirectional_attention
