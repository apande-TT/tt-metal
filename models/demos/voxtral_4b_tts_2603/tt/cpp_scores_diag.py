# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The compact acoustic attention scores, straight from the fused QKV projection and kept on their diagonals
(kernels in tt/cpp_scores_diag_kernels).

A compact group holds 32 samples: key tile t is token t of all 32 and a query tile row is one (head, token)
of all 32, so the compact mask allows exactly the DIAGONAL of every score tile (each sample attends its own
tokens). Each unit -- a (group, kv head)'s query tile row -- runs its TT score tiles as the stock head-batched
`q @ k^T` matmul does (one 1 x TT subblock of matmul_block, transpose_b, HiFi4, fp32 DEST), reading q and k
tiles in place from the projection (no head split, no slices), and keeps their diagonals: unit c of a pack goes
to words c * 32 .. c * 32 + 31 (face 0) of packed tile t. Out comes `[1, 1, packs * 32, TT * 32]`, pack p
holding units p * PACK .. p * PACK + PACK - 1, for tt/cpp_softmax_diag (the rest of each tile is not written).

On unless VOXTRAL_CPP_ATTN_DIAG=0.
"""

from __future__ import annotations

import os
import pathlib

import ttnn

_DIR = pathlib.Path(__file__).resolve().parent / "cpp_scores_diag_kernels"
_READER = str(_DIR / "reader.cpp")
_COMPUTE = str(_DIR / "compute.cpp")
_WRITER = str(_DIR / "writer.cpp")

_TILE = 32
_FP32_TILE = 4096
PACK = int(os.environ.get("VOXTRAL_ATTN_DIAG_PACK", "8"))  # units a packed tile row; face 0 holds 8
# Each core reads its (group, kv head)'s 12 key tiles, so more cores re-read more: the 192-row scores took 11.2 us
# on 96 cores, 7.9 on 32 and 10.6 on 16; the 64-row ones 10.8 on 64, 5.3 on 32 and 5.7 on 16.
MAX_CORES = 32


def enabled() -> bool:
    return os.environ.get("VOXTRAL_CPP_ATTN_DIAG", "1") == "1"


def _accessor_args(tensor):
    acc = ttnn.TensorAccessorArgs(tensor)
    if list(acc.get_common_runtime_args()):
        raise RuntimeError("cpp_scores_diag: tensor needs common runtime accessor args")
    return list(acc.get_compile_time_args())


def supports(qkv, groups, n_heads, n_kv_heads, tokens, q_tiles) -> bool:
    """`qkv` `[1, 1, groups * tokens * 32, (H + 2 NKV) * D]` float32, every group 32 samples."""
    try:
        shape = [int(d) for d in qkv.shape]
        rows, width = shape[-2], shape[-1]
        d = width // (n_heads + 2 * n_kv_heads)
        mt = (n_heads // n_kv_heads) * q_tiles
        return (
            enabled()
            and shape[:-2] == [1, 1]
            and rows == groups * tokens * _TILE
            and d * (n_heads + 2 * n_kv_heads) == width
            and d % _TILE == 0
            and 2 <= tokens <= 4
            and q_tiles in (1, tokens)
            and n_heads % n_kv_heads == 0
            and 0 < PACK <= 8
            and qkv.dtype == ttnn.float32
            and qkv.layout == ttnn.TILE_LAYOUT
            and not qkv.is_sharded()
        )
    except (AttributeError, RuntimeError, TypeError, ValueError, ZeroDivisionError):
        return False


def _cb(cores, index, tiles):
    return ttnn.CBDescriptor(
        total_size=tiles * _FP32_TILE,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=_FP32_TILE)
        ],
    )


def apply(qkv, groups, n_heads, n_kv_heads, tokens, q_tiles, memory_config=None):
    """The packed raw score diagonals (see the module doc), float32 in L1 unless `memory_config`."""
    device = qkv.device()
    width = int(qkv.shape[-1])
    d = width // (n_heads + 2 * n_kv_heads)
    dt, wt, tt = d // _TILE, width // _TILE, tokens
    rep = n_heads // n_kv_heads
    mt = rep * q_tiles
    units = groups * n_kv_heads * mt
    packs = -(-units // PACK)
    grid = device.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    # The fewest units a core within MAX_CORES; a core's units share one (group, kv head)'s keys.
    k = next(c for c in range(1, mt + 1) if mt % c == 0 and units // c <= min(MAX_CORES, gx * gy))
    ncores = units // k
    cores = ttnn.num_cores_to_corerangeset(ncores, grid, row_wise=True)
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, packs * _TILE, tt * _TILE]),
        ttnn.float32,
        ttnn.TILE_LAYOUT,
        device,
        memory_config or ttnn.L1_MEMORY_CONFIG,
    )
    qa, ya = qkv.buffer_address(), y.buffer_address()
    rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c in range(ncores):
        cy, cx = divmod(c, gx)
        rr[cx][cy] = [qa, c * k, k]
        rc[cx][cy] = [k]
        rw[cx][cy] = [ya, c * k, k]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[dt, tt, q_tiles, mt, rep, n_heads, n_kv_heads, wt] + _accessor_args(qkv),
            runtime_args=rr,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[dt, tt],
            runtime_args=rc,
            config=ttnn.ComputeConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[tt, PACK] + _accessor_args(y),
            runtime_args=rw,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    cfg = kernels[1].config
    # The stock score matmul's compute config (the stubs' _COMPUTE): HiFi4, fp32 DEST.
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    cbs = [
        _cb(cores, 0, 2 * dt),  # a unit's query tiles
        _cb(cores, 1, tt * dt),  # the (group, kv head)'s keys
        _cb(cores, 2, 1),  # a unit's diagonals (writer scratch)
        _cb(cores, 16, 2 * tt),  # a unit's score tiles
    ]
    desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    ttnn.generic_op([qkv, y], desc)
    return y
