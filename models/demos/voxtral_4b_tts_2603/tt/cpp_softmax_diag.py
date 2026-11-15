# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The compact acoustic attention softmax on its diagonals only (kernels in tt/cpp_softmax_diag_kernels).

In the compact layout the mask allows exactly the DIAGONAL of every score tile (see tt/cpp_scores_diag), and
cpp_softmax, run on the whole tiles, makes every value off it from a masked (-1e9) entry: its exp is exactly 0,
so the row max is the max of the ST diagonal entries and the row sum their fold sum plus zeros. Here the
packed diagonals cpp_scores_diag writes -- unit c of a pack in words c * 32 .. c * 32 + 31 of each of the ST
packed tiles -- run the same float32 SFPU steps once, on face 0 only: every diagonal weight bit for bit
cpp_softmax's. Out comes the packed weights in the same layout, for cpp_pv_dec.apply_diag.
"""

from __future__ import annotations

import pathlib

import ttnn

_DIR = pathlib.Path(__file__).resolve().parent / "cpp_softmax_diag_kernels"
_READER = str(_DIR / "reader.cpp")
_COMPUTE = str(_DIR / "compute.cpp")
_WRITER = str(_DIR / "writer.cpp")

_TILE = 32
_FP32_TILE = 4096
_NUM_CBS = 64
# The CBs the compute kernel copy_tile()s from: packed raw, zero.
_UNPACK_TO_DEST = (0, 1)


def _accessor_args(tensor):
    acc = ttnn.TensorAccessorArgs(tensor)
    if list(acc.get_common_runtime_args()):
        raise RuntimeError("cpp_softmax_diag: tensor needs common runtime accessor args")
    return list(acc.get_compile_time_args())


def _cb(cores, index, tiles):
    return ttnn.CBDescriptor(
        total_size=tiles * _FP32_TILE,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=_FP32_TILE)
        ],
    )


def apply(raw, memory_config=None):
    """The packed weights of cpp_scores_diag's packed raw scores `[1, 1, packs * 32, ST * 32]`, one pack a core,
    float32 in L1 unless `memory_config`."""
    device = raw.device()
    packs, st = int(raw.shape[-2]) // _TILE, int(raw.shape[-1]) // _TILE
    grid = device.compute_with_storage_grid_size()
    gx = int(grid.x)
    cores = ttnn.num_cores_to_corerangeset(packs, grid, row_wise=True)
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, packs * _TILE, st * _TILE]),
        ttnn.float32,
        ttnn.TILE_LAYOUT,
        device,
        memory_config or ttnn.L1_MEMORY_CONFIG,
    )
    ra, ya = raw.buffer_address(), y.buffer_address()
    rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c in range(packs):
        cy, cx = divmod(c, gx)
        rr[cx][cy] = [ra, c]
        rc[cx][cy] = [c]
        rw[cx][cy] = [ya, c]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[st] + _accessor_args(raw),
            runtime_args=rr,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[st],
            runtime_args=rc,
            config=ttnn.ComputeConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[st] + _accessor_args(y),
            runtime_args=rw,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    cfg = kernels[1].config
    # cpp_softmax's config (HiFi4, fp32 DEST, exact SFPU functions, operands unpacked to DEST), but full-sync DEST:
    # every intermediate stays there.
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    cfg.dst_full_sync_en = True
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    for i in _UNPACK_TO_DEST:
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    cbs = [
        _cb(cores, 0, st),  # packed raw diagonals
        _cb(cores, 1, 1),  # zero (the mask's diagonal)
        _cb(cores, 16, st),  # packed weights
    ]
    desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    ttnn.generic_op([raw, y], desc)
    return y
