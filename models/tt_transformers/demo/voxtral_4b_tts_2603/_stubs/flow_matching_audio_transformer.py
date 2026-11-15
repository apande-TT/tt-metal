# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Native TTNN port of `flow_matching_audio_transformer` (`acoustic_transformer`).

The deterministic core of the flow-matching sampler -- the velocity field plus the semantic head:

    t_proj   = time_projection(time_embedding(t))
    llm_proj = llm_projection(llm_hidden)
    seq      = [input_projection(x_t), t_proj, llm_proj]     # THREE tokens
    velocity = acoustic_codebook_output(norm(blocks(seq))[:, 0, :])
    semantic = semantic_codebook_output(llm_hidden)          # reads the RAW hidden state

The Euler loop around this is not ported here because it is not a function of its inputs: it draws
`x_0 = torch.randn(...)` inside the module. `x_t` is supplied instead, which leaves every weight
under test (see the note in `tests/pcc/test_flow_matching_audio_transformer.py`).

**The sequence is padded to one tile.** The real sequence is 3 tokens, which in TILE layout lives
inside a 32-row tile with 29 rows of padding. Rather than hope an op respects a sub-tile logical
length, the sequence is explicitly built 32 rows long and attention is given an additive mask that
blocks columns 3..31 -- so rows 0..2 attend to exactly the three real tokens, which is what the
reference computes. Only row 0 is ever read out.

The blocks are `AcousticTransformerBlock`s: bidirectional, RoPE-free, GQA 32/8, head_dim 128,
dim 3072, hidden 9216, `norm_eps` 1e-5, no biases.

The activation path runs in float32 (weights stay bfloat16 -- `ttnn.linear` takes a float32
activation against a bfloat16 weight). All-bfloat16 cleared the 0.99 target by only 0.0007, and
that margin is not worth holding: the residual accumulates over three blocks and the read-out is a
single row. The attention is written out rather than calling SDPA, which rejects float32
(`sdpa_device_operation.cpp:43`) -- see `_attention` -- because the sampler around this field
rounds onto 21 levels and SDPA's bfloat16 softmax was worth ~7% of the output codes.

THE 29-ROW TILE PAD IS A BUILD-TIME BUFFER. It used to be a `ttnn.zeros(...)` on every call,
which cannot live inside a captured trace (a trace replays kernels, it cannot allocate). It is
now a persistent device buffer, created once per distinct batch and reused; `build(..., batch=N)`
pre-creates the one the caller will actually use so nothing is allocated on the first traced
call. The numerics are unchanged -- same shape, same zeros, same concat.
"""

from __future__ import annotations

import math

import torch

import ttnn
from models.demos.voxtral_4b_tts_2603.tt import (
    cpp_bcast_mul,
    cpp_down,
    cpp_pv_dec,
    cpp_scores_diag,
    cpp_softmax,
    cpp_softmax_diag,
    cpp_sqmean,
    cpp_swiglu,
    ttl_down,
)

_TILE = 32
_MASK_NEG = -1.0e9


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


def _weight(linear, device):
    return _from_torch(linear.weight.detach().transpose(0, 1).contiguous(), device)


def _gamma(norm, device):
    """A norm's gamma as a `[1, 1, 1, dim]` float32 tile tensor, for `_rms_norm`."""
    return _from_torch(norm.weight.detach().reshape(1, 1, 1, -1).contiguous(), device, dtype=ttnn.float32)


def _scale_rows(x, scale, dtype=None, memory_config=None):
    """`x * scale` for a per-row `scale` (a norm's rsqrt): tt/cpp_bcast_mul -- the stock multiply's own bits,
    its reads and writes batched -- where it takes the shapes, else the stock multiply."""
    if cpp_bcast_mul.supports(x, scale, dtype, memory_config):
        return cpp_bcast_mul.mul_col(x, scale, dtype=dtype, memory_config=memory_config)
    return ttnn.multiply(x, scale, dtype=dtype, memory_config=memory_config)


def _rms_norm(x, gamma, eps, dtype=None):
    """RMSNorm in float32: `x * rsqrt(mean(x^2) + eps) * gamma`.

    NOT the `ttnn` layernorm op, which carries 2.7e-3 of RELATIVE error -- measured on this chip
    against a float64 reference, at either gamma dtype, with a float32 input and a float32
    output. Written out with `mean / rsqrt / multiply` the same normalization holds 1.2e-7. The
    sampler downstream rounds onto 21 levels 0.1 apart in x, so 2.7e-3 through seven norms is
    worth ~1% of the output codes and 1.2e-7 is worth none of them.
    """
    if cpp_sqmean.supports(x, site="acoustic"):
        # cpp: the square and the row mean as ONE generic_op, a tile row split over four cores (tt/cpp_sqmean) --
        # the stock float32 SFPU steps in the same order, so every mean is bit for bit the stock one (checked
        # against ttnn.mean(ttnn.square(x)) on every acoustic norm: max difference 0).
        mean = cpp_sqmean.sq_mean(x)
    else:
        mean = ttnn.mean(ttnn.square(x), dim=-1, keepdim=True)
    inv = ttnn.add(mean, eps, activations=[ttnn.UnaryOpType.RSQRT])
    if gamma is None:  # folded into the consuming weights
        return _scale_rows(x, inv, dtype=dtype or ttnn.float32)
    return ttnn.multiply(_scale_rows(x, inv), gamma, dtype=dtype or ttnn.float32)


_NORM_COMPUTE = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False
)
_NORM_COLS = 8


def _norm_layout(device, rows, dim):
    """Block-sharded layout for a `[rows, dim]` RMSNorm: one row tile per grid row, 8 cores across."""
    grid = device.compute_with_storage_grid_size()
    ht, wt = rows // _TILE, dim // _TILE
    if rows % _TILE or dim % (_TILE * _NORM_COLS) or ht > int(grid.y) or _NORM_COLS > int(grid.x):
        return None
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(_NORM_COLS - 1, ht - 1))})
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, [_TILE, dim // _NORM_COLS], ttnn.ShardOrientation.ROW_MAJOR),
    )
    cfg = ttnn.LayerNormShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=(_NORM_COLS, ht),
        subblock_w=1,
        block_h=1,
        block_w=wt // _NORM_COLS,
        inplace=False,
    )
    return mem, cfg


def _sharded_rms_norm(x, eps, dtype, gamma=None, memory_config=None):
    """`x * rsqrt(mean(x^2) + eps)` on the block-sharded layout, or None when the shape has none.

    The interleaved reduction deals one work unit per row tile, so a 96-row norm ran on 3 cores
    (23 us for the reduce alone). Sharded 8 cores across, each core reduces its own column block
    and the partial sums are combined over the row. The op's reduction scaler is a bfloat16
    rounding of `8 / dim`, a constant relative error that `_norm_scale` measures once and the
    consuming weights absorb.
    """
    shape = [int(d) for d in x.shape]
    rows = 1
    for d in shape[:-1]:
        rows *= d
    layout = _norm_layout(x.device(), rows, shape[-1])
    if layout is None:
        return None
    mem, cfg = layout
    y = ttnn.rms_norm(
        ttnn.to_memory_config(ttnn.reshape(x, [1, 1, rows, shape[-1]]), mem),
        epsilon=eps,
        weight=gamma,
        memory_config=mem,
        program_config=cfg,
        compute_kernel_config=_NORM_COMPUTE,
    )
    out_mem = ttnn.DRAM_MEMORY_CONFIG if memory_config is None else memory_config
    return ttnn.reshape(ttnn.sharded_to_interleaved(y, out_mem, output_dtype=dtype), shape)


# The SwiGLU kernel reads its activation from L1 on every core: land the norm output there.
_FFN_IN_MEM = ttnn.L1_MEMORY_CONFIG

_NORM_SCALE = {}


def _norm_scale(device, dim, eps):
    """The factor that makes `_sharded_rms_norm` exact: `exact / measured` on a row of ones."""
    # Accuracy: the block-sharded ttnn.rms_norm reduces through a bf16 scaler (~1e-3 relative error per
    # value, not only the constant factor measured here), which the 21-level acoustic grid cannot absorb.
    # None routes every in-block norm through the exact spelled-out _rms_norm.
    return None
    key = (id(device), dim, eps)
    if key not in _NORM_SCALE:
        ones = _from_torch(torch.ones(1, 1, _TILE, dim), device, dtype=ttnn.float32)
        got = _sharded_rms_norm(ones, eps, ttnn.float32)
        if got is None:
            _NORM_SCALE[key] = None
        else:
            if device.__class__.__name__ == "MeshDevice":
                host = ttnn.to_torch(got, mesh_composer=ttnn.ConcatMeshToTensor(device, dim=0))
            else:
                host = ttnn.to_torch(got)
            measured = host.double().mean().item()
            _NORM_SCALE[key] = (1.0 / math.sqrt(1.0 + eps)) / measured
    return _NORM_SCALE[key]


def _block_norm(h, eps, scale, dtype, memory_config=None):
    """The in-block RMSNorm whose output feeds weights pre-multiplied by `scale` (see `_norm_scale`)."""
    if scale is not None:
        y = _sharded_rms_norm(h, eps, dtype, memory_config=memory_config)
        if y is not None:
            return y
        sq = ttnn.multiply(ttnn.mean(ttnn.square(h), dim=-1, keepdim=True), scale * scale)
        return ttnn.multiply(h, ttnn.add(sq, eps * scale * scale, activations=[ttnn.UnaryOpType.RSQRT]), dtype=dtype)
    return _rms_norm(h, None, eps, dtype=dtype)


_COMPUTE = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True
)


# Tall (>= 8 tile rows) linears are compute-bound, so they run one fidelity rung below HiFi4.
# The readout block's 64-row gate/up: HiFi2 at the same float32 DEST + packer accumulation.
_READOUT_FFN_COMPUTE = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, packer_l1_acc=True
)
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


def _whole_k_cfg(x, w):
    """The velocity head's `[rows, K] x [K, 36]`: one output tile a core, the whole K as one block.

    ttnn's default for it (`MatmulMultiCoreProgramConfig`) reads K one tile pair at a time on four cores;
    this is the same sequential float32 DEST sum over K, bit for bit, read as one block a core (73 -> 18 us).
    None when the grid or L1 cannot hold it.
    """
    grid = x.device().compute_with_storage_grid_size()
    rows = 1
    for d in list(x.shape)[:-1]:
        rows *= int(d)
    mt, kt, nt = rows // 32, int(w.shape[-2]) // 32, int(w.padded_shape[-1]) // 32
    size = lambda dt: _TILE_BYTES.get(dt, 2048)
    if rows % 32 or mt > int(grid.y) or nt > int(grid.x) or kt * (size(x.dtype) + size(w.dtype)) > _L1_BUDGET:
        return None
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(int(grid.x), int(grid.y)),
        in0_block_w=kt,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=1,
        per_core_N=1,
        transpose_mcast=False,
        fused_activation=None,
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
    # The divisor of M NEAREST the requested block (ties to the smaller, more cores): 8 tile rows asked
    # for 3 get 2 (32 cores, 12.0 us) rather than 4 (16 cores, 16.4 us); 24 rows keep 3.
    want = per_core_m or m
    per_m = min(
        (p for p in range(1, m + 1) if m % p == 0 and (p == m or batch * (m // p) <= grid.x * grid.y)),
        key=lambda p: (abs(p - want), p),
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


def _residual_add(h, x):
    """The residual stream stays in L1: each block's norm and next add read it right back."""
    return ttnn.add(h, x, memory_config=ttnn.L1_MEMORY_CONFIG)


def _compile_block(device, blk, mask):
    """One `AcousticTransformerBlock` as a callable on `[B, 1, TILE, dim]`."""
    attn = blk.attention
    ff = blk.feed_forward
    n_heads = int(attn.n_local_heads)
    n_kv_heads = int(attn.n_local_kv_heads)
    head_dim = int(attn.head_dim)
    scale = 1.0 / math.sqrt(head_dim)

    # Each norm's gamma is folded into the weights that consume it: `(x * s * g) @ W` is
    # `(x * s) @ (g[:, None] * W)`, one full-width multiply fewer per norm.
    eps = float(blk.attention_norm.eps)
    norm_scale = _norm_scale(device, int(blk.attention_norm.weight.shape[0]), eps)
    fold = 1.0 if norm_scale is None else norm_scale
    g_attn_t = blk.attention_norm.weight.detach().float().reshape(-1, 1) * fold
    g_ffn_t = blk.ffn_norm.weight.detach().float().reshape(-1, 1) * fold
    wqkv = _from_torch(
        torch.cat(
            [
                # The query scale folded into Wq: the reference scales the query before the product.
                attn.wq.weight.detach().float().transpose(0, 1) * scale,
                attn.wk.weight.detach().float().transpose(0, 1),
                attn.wv.weight.detach().float().transpose(0, 1),
            ],
            dim=-1,
        )
        .mul(g_attn_t)
        .contiguous(),
        device,
        dtype=ttnn.bfloat16,
    )
    wo = _from_torch(attn.wo.weight.detach().transpose(0, 1).contiguous(), device, dtype=ttnn.bfloat16)
    # Weight-stream bound at 96 rows; bf8_b halves the bytes each FFN projection reads, and HiFi2
    # (two phases, enough for a bf8_b mantissa) halves the math that sits behind the stream.
    w1_t, w3_t = ((m.weight.detach().float().transpose(0, 1) * g_ffn_t).contiguous() for m in (ff.w1, ff.w3))
    w1, w3 = (_from_torch(t, device, dtype=ttnn.bfloat16) for t in (w1_t, w3_t))
    w13 = cpp_swiglu.fuse(w1_t, w3_t, device)
    # The down projection is DRAM-bound at 1024 rows; bf8_b halves the weight it streams.
    w2 = _from_torch(ff.w2.weight.detach().transpose(0, 1).contiguous(), device, dtype=ttnn.bfloat16)
    w2_ttl = ttl_down.weight(ff.w2.weight.detach().transpose(0, 1).contiguous(), device, _from_torch)
    w2_cpp = cpp_down.shard(ff.w2.weight.detach().transpose(0, 1).contiguous(), device)
    for rows in _COMPACT_ROWS:
        _compact_mask(device, rows, 3, n_heads // n_kv_heads)
        _compact_mask(device, rows, 3, n_heads // n_kv_heads, rows // 3)

    def run(h, tokens=None, readout=False):
        # qkv's input lands in L1, not DRAM: it is read once, by the next op.
        xn = _block_norm(h, eps, norm_scale, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
        if tokens:
            attn_out = _compact_attention(xn, wqkv, wo, n_heads, n_kv_heads, None, tokens, readout)
        else:
            attn_out = _attention(xn, wqkv, wo, n_heads, n_kv_heads, None, mask)
        if tokens and readout:
            h = _first_token(h, tokens)
        h = _residual_add(h, attn_out)

        hn = _block_norm(h, eps, norm_scale, ttnn.float32, memory_config=_FFN_IN_MEM if w13 is not None else None)
        if cpp_swiglu.serves(hn, w13):
            gated = cpp_swiglu.apply(hn, w13)
            if cpp_down.serves(gated, w2_cpp):
                return _residual_add(h, cpp_down.apply(gated, w2_cpp))
            if ttl_down.supports(gated, w2_ttl):
                return _residual_add(h, ttl_down.apply(gated, w2_ttl))
            return _residual_add(
                h,
                _lin(
                    gated,
                    w2,
                    dtype=ttnn.float32,
                    compute_kernel_config=_TALL_COMPUTE,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                ),
            )
        rows = int(hn.shape[0]) * int(hn.shape[1]) * int(hn.shape[2])
        short = rows < 128
        ckc = _READOUT_FFN_COMPUTE if short else _TALL_COMPUTE
        # shard: the float32 hidden (w1 / w3 outputs, the gated product) in L1 while it fits (<= 256 rows: the
        # frame's 192); `velocity`'s 16 tile-padded samples (512 rows, 19 MB each) clashed with the down
        # projection's circular buffers there.
        hid_mem = ttnn.L1_MEMORY_CONFIG if rows <= 256 else None
        gated = ttnn.multiply(
            _lin(hn, w1, dtype=ttnn.float32, compute_kernel_config=ckc, memory_config=hid_mem),
            _lin(hn, w3, dtype=ttnn.float32, compute_kernel_config=ckc, memory_config=hid_mem),
            input_tensor_a_activations=[ttnn.UnaryOpType.SILU],
            # Consumed once, by the down projection: hand it over in L1 (while it fits), not through DRAM.
            dtype=ttnn.float32,
            memory_config=hid_mem,
        )
        return _residual_add(
            h,
            _down_2d(
                gated, w2, dtype=ttnn.float32, compute_kernel_config=_TALL_COMPUTE, memory_config=ttnn.L1_MEMORY_CONFIG
            ),
        )

    return run


def build(device, torch_module, batch=None):
    at = getattr(torch_module, "inner", torch_module)
    args = at.acoustic_transformer_args
    dim = int(args.dim)
    n_real_tokens = 3

    # float32, not bfloat16: `inv_freq` is COMPUTED by the module (exp of an arange), not a
    # checkpoint tensor, so bfloat16 would put 0.4% of error into the sinusoidal phase that
    # nothing downstream can recover.
    inv_freq = _from_torch(at.time_embedding.inv_freq.detach().reshape(1, -1).contiguous(), device, dtype=ttnn.float32)
    w_time = _weight(at.time_projection, device)
    w_llm = _weight(at.llm_projection, device)
    w_input = _weight(at.input_projection, device)
    # The final norm's gamma, folded into the only weight that reads the normalised rows.
    w_acoustic = _from_torch(
        (
            at.acoustic_codebook_output.weight.detach().float().transpose(0, 1)
            * at.norm.weight.detach().float().reshape(-1, 1)
        ).contiguous(),
        device,
    )
    w_semantic = _weight(at.semantic_codebook_output, device)
    semantic_bias = None
    if at.semantic_codebook_output.bias is not None:
        semantic_bias = _from_torch(at.semantic_codebook_output.bias.detach().reshape(1, 1, 1, -1), device)

    # Columns 3..31 of the padded tile are not real tokens; block them so rows 0..2 attend to
    # exactly the three the reference builds.
    mask_torch = torch.zeros(1, 1, 1, _TILE)
    mask_torch[:, :, :, n_real_tokens:] = _MASK_NEG
    mask = _from_torch(mask_torch, device, dtype=ttnn.float32)

    # The 29 pad rows of the one-tile sequence, as a PERSISTENT buffer rather than a per-call
    # `ttnn.zeros` (which a trace cannot replay). One buffer per distinct batch.
    pad_rows = _TILE - n_real_tokens
    _pads = {}

    def _pad_for(rows):
        buf = _pads.get(rows)
        if buf is None:
            buf = _from_torch(torch.zeros(rows, 1, pad_rows, dim), device, dtype=ttnn.float32)
            _pads[rows] = buf
        return buf

    if batch is not None:
        _pad_for(int(batch))

    blocks = [_compile_block(device, at.layers[str(i)], mask) for i in at.layers_ids]
    g_final = None
    eps_final = float(at.norm.eps)

    acoustic_out = int(at.acoustic_codebook_output.out_features)
    semantic_out = int(at.semantic_codebook_output.out_features)

    def _time_projection(t):
        """`time_projection(time_embedding(t))` as `[1, 1, rows, dim]`, for a `[rows, 1]` timestep.

        Depends on nothing but `t`, so a caller with fixed timesteps can compute it once.
        """
        rows = int(t.shape[0])
        freqs = ttnn.matmul(
            ttnn.typecast(ttnn.reshape(t, [1, 1, rows, int(t.shape[-1])]), ttnn.float32),
            ttnn.typecast(inv_freq, ttnn.float32),
            compute_kernel_config=_COMPUTE,
        )
        t_emb = ttnn.concat([ttnn.cos(freqs), ttnn.sin(freqs)], dim=-1)
        return _lin(t_emb, w_time, compute_kernel_config=_COMPUTE)

    def _compact_forward(llm_hidden, x_t, t, batch, cache=None, t_proj=None):
        # Token t of every sample in its group's rows (`_compact_sequence`) -- no per-sample 29-row tile pad.
        # `llm_projection(llm_hidden)` and the semantic head read only `llm_hidden`, which is the
        # same at every Euler step of a frame: a caller-owned `cache` computes them once per frame.
        if cache is not None and "llm_proj" in cache:
            semantic, llm_proj = cache["semantic"], cache["llm_proj"]
        else:
            h_in = ttnn.typecast(ttnn.reshape(llm_hidden, [1, 1, batch, dim]), ttnn.float32)
            semantic = _lin(h_in, w_semantic, compute_kernel_config=_COMPUTE)
            if semantic_bias is not None:
                semantic = ttnn.add(semantic, semantic_bias)
            semantic = ttnn.reshape(semantic, [batch, semantic_out])
            llm_proj = _lin(h_in, w_llm, compute_kernel_config=_COMPUTE)
            if cache is not None:
                cache["semantic"], cache["llm_proj"] = semantic, llm_proj

        if t_proj is None:
            t_proj = _time_projection(t)
        x_in = ttnn.typecast(ttnn.reshape(x_t, [1, 1, batch, int(x_t.shape[-1])]), ttnn.float32)
        h = _compact_sequence([_lin(x_in, w_input, compute_kernel_config=_COMPUTE), t_proj, llm_proj])
        for i, block in enumerate(blocks):
            h = block(h, tokens=n_real_tokens, readout=i == len(blocks) - 1)
        # The norm is per row and only token 0 is read out, so normalise just those rows.
        first = _rms_norm(ttnn.slice(h, [0, 0, 0, 0], [1, 1, batch, dim]), g_final, eps_final)
        cfg = _whole_k_cfg(first, w_acoustic)
        velocity = _lin(first, w_acoustic, compute_kernel_config=_COMPUTE, **({"program_config": cfg} if cfg else {}))
        velocity = ttnn.reshape(velocity, [batch, acoustic_out])
        return velocity, semantic

    def flow_matching_audio_transformer(llm_hidden, x_t=None, t=None, step_cache=None, t_proj=None, **kwargs):
        batch = int(llm_hidden.shape[0])
        if batch % _TILE == 0:
            return _compact_forward(llm_hidden, x_t, t, batch, step_cache, t_proj)
        h_in = ttnn.reshape(llm_hidden, [batch, 1, 1, dim])

        h_in = ttnn.typecast(h_in, ttnn.float32)
        semantic = _lin(h_in, w_semantic, compute_kernel_config=_COMPUTE)
        if semantic_bias is not None:
            semantic = ttnn.add(semantic, semantic_bias)
        semantic = ttnn.reshape(semantic, [batch, semantic_out])

        # TimeEmbedding: outer product t (x) inv_freq, then cat(cos, sin).
        freqs = ttnn.matmul(
            ttnn.typecast(ttnn.reshape(t, [batch, 1, 1, int(t.shape[-1])]), ttnn.float32),
            ttnn.typecast(inv_freq, ttnn.float32),
            compute_kernel_config=_COMPUTE,
        )
        t_emb = ttnn.concat([ttnn.cos(freqs), ttnn.sin(freqs)], dim=-1)
        t_proj = _lin(t_emb, w_time, compute_kernel_config=_COMPUTE)
        llm_proj = _lin(h_in, w_llm, compute_kernel_config=_COMPUTE)
        x_proj = _lin(
            ttnn.typecast(ttnn.reshape(x_t, [batch, 1, 1, int(x_t.shape[-1])]), ttnn.float32),
            w_input,
            compute_kernel_config=_COMPUTE,
        )

        h = ttnn.concat([x_proj, t_proj, llm_proj, _pad_for(batch)], dim=2)

        for block in blocks:
            h = block(h)
        h = _rms_norm(h, g_final, eps_final)

        first = ttnn.slice(h, [0, 0, 0, 0], [batch, 1, 1, dim])
        velocity = ttnn.reshape(
            _lin(first, w_acoustic, compute_kernel_config=_COMPUTE),
            [batch, acoustic_out],
        )
        return velocity, semantic

    flow_matching_audio_transformer.time_projection = _time_projection
    return flow_matching_audio_transformer
