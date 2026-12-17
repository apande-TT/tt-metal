# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""float32 -> (hi, lo) bf16 limbs in one C++ Metalium kernel pass (ttnn.generic_op).

The precise paths carry float32 matmul inputs as hi = bf16(x), lo = bf16(x - hi); ttnn spells that as
typecast, typecast back, subtract, typecast (four memory-bound passes and three float32 intermediates).
kernels/split_bf16.cpp reads x once and writes both limbs (packer narrowing for hi, exact SFPU float32
x - hi, packer narrowing for lo). Same precision class, not bit-identical (e2e PCC 0.96017 -> 0.96055).
Plugged into the ports' split helpers (SPLIT_FN).
"""
from __future__ import annotations

import os

import ttnn

# the kernels live next to this module; the stock reader is found under TT_METAL_HOME
_KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
_TT_METAL = os.environ.get("TT_METAL_HOME", "")


def fused_split_bf16(x, mem=None):
    """x float32 TILE (interleaved) -> (hi, lo) bf16 TILE in x's memory config (or `mem`)."""
    return _split(x, "split_bf16.cpp", gelu=False, out_mem=mem)


def fused_split_merge_heads(o, mem=None, rows=None, hi_only=False):
    """The bf16 limbs (hi, lo) of the merged heads [B, 1, S, H * D] of a head-major float32 [B, H, S, D] attention
    output, read straight from it (kernels/reader_merge_heads.cpp) -- the same limbs as split_bf16 of the per-head
    slices + concat, without running them. rows=(r0, r1): only rows [r0, r1) ([B, 1, r1 - r0, H * D]; the slice of
    the merged rows). None when the shapes do not fit (D, S or the row range not tile aligned, padding)."""
    if len(o.shape) != 4 or o.dtype != ttnn.float32 or o.layout != ttnn.TILE_LAYOUT or o.is_sharded():
        return None
    B, H, S, D = (int(d) for d in o.shape)
    if D % 32 or S % 32 or list(o.padded_shape) != list(o.shape):
        return None
    r0, r1 = (0, S) if rows is None else (int(rows[0]), int(rows[1]))
    if r0 % 32 or r1 % 32 or not 0 <= r0 < r1 <= S:
        return None
    return _split(o, "split_bf16.cpp", gelu=False, out_mem=mem, heads=H, rows=(r0, r1), hi_only=hi_only)


def fused_gelu_split_bf16(x):
    """x float32 TILE (interleaved) -> (hi, lo) bf16 limbs of ttnn.gelu(x, variant=Tanh), the GELU computed
    in the split kernel (kernels/gelu_split_bf16.cpp) so its output never round-trips DRAM."""
    return _split(x, "gelu_split_bf16.cpp", gelu=True)


_ZERO_LO = {}  # (padded shape, memory config) -> the persistent known-zero lo limb handed with a gelu hi


def fused_gelu_hi_bf16(x, block=4):
    """x float32 TILE (interleaved) -> (hi, lo) with hi = bf16(ttnn.gelu(x, variant=Tanh)) (kernels/gelu_hi_bf16.cpp,
    the same hi as fused_gelu_split_bf16) and lo a persistent zero tensor registered in _precise.ZERO_LO: the down
    projection's limb linear then runs hi @ w only (lo neither written nor read, no second product)."""
    device = x.device()
    mem = x.memory_config()
    if mem.buffer_type == ttnn.BufferType.L1 or x.is_sharded():
        mem = ttnn.DRAM_MEMORY_CONFIG
    hi = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mem)
    vol = 1
    for d in hi.padded_shape:
        vol *= int(d)
    tiles = vol // 1024
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, group1, group2, per1, per2 = ttnn.split_work_to_cores(all_cores, tiles)

    def _cb(index, dtype, page, pages):
        return ttnn.CBDescriptor(
            total_size=pages * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )

    cbs = [_cb(0, ttnn.float32, 4096, 2 * block), _cb(16, ttnn.bfloat16, 2048, 2 * block)]
    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    start = 0
    for group, per in ((group1, per1), (group2, per2)):
        for r in group.ranges():
            for cx in range(r.start.x, r.end.x + 1):
                for cy in range(r.start.y, r.end.y + 1):
                    rd_rt[cx][cy] = [x.buffer_address(), per, start]
                    wr_rt[cx][cy] = [hi.buffer_address(), per, start]
                    cp_rt[cx][cy] = [per]
                    start += per
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * 32
    modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    unary = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_TT_METAL, unary + "reader_unary_interleaved_start_id.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=list(ttnn.TensorAccessorArgs(x).get_compile_time_args()),
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_TT_METAL, unary + "writer_unary_interleaved_start_id.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[16] + list(ttnn.TensorAccessorArgs(hi).get_compile_time_args()),
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "gelu_hi_bf16.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[block],
            runtime_args=cp_rt,
            config=cfg,
        ),
    ]
    ttnn.generic_op([x, hi], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return hi, zero_lo(hi)


def zero_lo(hi):
    """The persistent known-zero bf16 lo limb (registered in _precise.ZERO_LO) going with hi: a limb linear reading
    (hi, zero_lo(hi)) runs hi @ w only."""
    from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import _precise

    mem = hi.memory_config()
    if mem.buffer_type == ttnn.BufferType.L1 or hi.is_sharded():
        mem = ttnn.DRAM_MEMORY_CONFIG
    key = (tuple(int(d) for d in hi.padded_shape), str(mem))
    lo = _ZERO_LO.get(key)
    if lo is None:
        lo = ttnn.zeros(hi.shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=hi.device(), memory_config=mem)
        _ZERO_LO[key] = lo
        _precise.ZERO_LO.add(id(lo))
    return lo


def _split(x, compute_kernel, gelu, out_mem=None, heads=None, rows=None, hi_only=False):
    """hi_only (split_bf16.cpp): the hi limb only, returned as (hi, hi) -- no lo made, written or allocated; for a
    caller that replaces lo with a known zero (the hi-only out projections)."""
    hi_only = hi_only and compute_kernel == "split_bf16.cpp"
    device = x.device()
    mem = x.memory_config()
    if mem.buffer_type == ttnn.BufferType.L1:  # an L1 input still gets its limbs in DRAM (L1 limbs clash with matmuls)
        mem = ttnn.DRAM_MEMORY_CONFIG
    mem = mem if out_mem is None else out_mem
    shape = x.shape
    if heads is not None:  # the merged layout [B, 1, S, H * D] of a head-major [B, H, S, D] input
        B, H, S, D = (int(d) for d in x.shape)
        r0, r1 = rows
        shape = ttnn.Shape([B, 1, r1 - r0, H * D])
    hi = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mem)
    lo = hi if hi_only else ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mem)
    vol = 1
    for d in hi.padded_shape:  # output tiles (the merged-heads row range may cover only part of x)
        vol *= int(d)
    tiles = vol // 1024
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, group1, group2, per1, per2 = ttnn.split_work_to_cores(all_cores, tiles)

    def _cb(index, dtype, page):
        return ttnn.CBDescriptor(
            total_size=2 * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )

    cbs = [_cb(0, ttnn.float32, 4096), _cb(16, ttnn.bfloat16, 2048), _cb(17, ttnn.bfloat16, 2048), _cb(24, ttnn.bfloat16, 2048)]
    if gelu:  # float32 scratch of the GELU output, reloaded for x - hi
        cbs.append(_cb(25, ttnn.float32, 4096))
    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    start = 0
    for group, per in ((group1, per1), (group2, per2)):
        for r in group.ranges():
            for cx in range(r.start.x, r.end.x + 1):
                for cy in range(r.start.y, r.end.y + 1):
                    rd_rt[cx][cy] = [x.buffer_address(), per, start]
                    wr_rt[cx][cy] = [hi.buffer_address(), lo.buffer_address(), per, start, 0xFFFFFFFE if hi_only else 0]
                    cp_rt[cx][cy] = [per]
                    start += per
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * 32
    modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if gelu:
        modes[25] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    if heads is None:
        reader = os.path.join(
            _TT_METAL, "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_interleaved_start_id.cpp"
        )
        reader_ct = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    else:
        reader = os.path.join(_KERNELS, "reader_merge_heads.cpp")
        reader_ct = [H, (r1 - r0) // 32, D // 32, r0 // 32, S // 32]
        reader_ct += list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=reader,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=reader_ct,
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "writer_two_outputs.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=list(ttnn.TensorAccessorArgs(hi).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(lo).get_compile_time_args()),
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, compute_kernel),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[int(hi_only)] if compute_kernel == "split_bf16.cpp" else [],
            runtime_args=cp_rt,
            config=cfg,
        ),
    ]
    ttnn.generic_op([x, hi] if hi_only else [x, hi, lo], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return hi, lo
