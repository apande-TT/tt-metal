# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The float32 rotate_half RoPE x * cos + rotate_half(x) * sin as one C++ Metalium kernel (ttnn.generic_op).

Replaces the chain slice / slice / neg / concat / multiply / multiply / add (_stubs/attention.rotate_half and the
LM attention's _rope): kernels/reader_rope.cpp streams each output tile's x tile, its half-swapped x tile (D / 2 is
tile aligned) and the cos / sin tiles; kernels/rope_swap.cpp makes the same SFPU float32 multiplies, negation and
round-to-nearest-even add in DEST, so the result is bit-identical and none of the five float32 intermediates of
x's size is written.
"""
from __future__ import annotations

import os

import ttnn

# the kernels live next to this module; the stock writer is found under TT_METAL_HOME
_KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
_TT_METAL = os.environ.get("TT_METAL_HOME", "")
_WRITER = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp"


def fused_rope_heads(qkv, lo, n, D, cos, sin, mem=None):
    """fused_rope of heads [lo, lo + n) of a fused projection qkv [B, 1, S, W] float32 TILE (head h in columns
    [h * D, (h + 1) * D)) read straight from it -> [B, n, S, D], the same tiles and math as slicing those heads into
    a [B, n, S, D] tensor and running fused_rope on it; None when the shapes do not fit."""
    if len(qkv.shape) != 4 or int(qkv.shape[1]) != 1 or D % 64 or int(qkv.shape[-1]) < (lo + n) * D:
        return None
    if list(qkv.padded_shape) != list(qkv.shape) or int(qkv.shape[-1]) % 32:
        return None
    B, _, S, W = (int(d) for d in qkv.shape)
    return fused_rope(qkv, cos, sin, mem, heads=(B, n, S, D, W // 32, lo * D // 32))


def fused_rope_split(x, cos, sin, mem=None):
    """(hi, lo) bf16 limbs of fused_rope(x, cos, sin) in one program (kernels/rope_split_bf16.cpp: the RoPE's float32
    output split in DEST as split_bf16 splits it, never written) -- the same limbs as fused_rope + fused_split_bf16;
    None when the shapes do not fit."""
    return fused_rope(x, cos, sin, mem, split=True)


def fused_rope(x, cos, sin, mem=None, heads=None, split=False):
    """x [B, H, S, D] float32 TILE (interleaved), cos / sin [1 or B, 1, S, D] float32 TILE -> x * cos +
    rotate_half(x) * sin, bit-identical to the ttnn chain; None when the shapes do not fit (D / 2 not tile
    aligned, padding, other layouts) so the caller runs the chain. heads (fused_rope_heads): (B, H, S, D, Wt, col0),
    x then being the fused projection the heads are read from."""
    if len(x.shape) != 4 or any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT for t in (x, cos, sin)):
        return None
    if x.is_sharded() or cos.is_sharded() or sin.is_sharded():
        return None
    if heads is None:
        B, H, S, D = (int(d) for d in x.shape)
        wt, col0 = 0, 0
    else:
        B, H, S, D, wt, col0 = heads
    if D % 64 or S % 32 or list(x.padded_shape) != list(x.shape):
        return None
    cb = int(cos.shape[0])
    if list(cos.shape) != [cb, 1, S, D] or list(sin.shape) != [cb, 1, S, D] or cb not in (1, B):
        return None
    Dt, St = D // 32, S // 32
    device = x.device()
    mem = mem or ttnn.DRAM_MEMORY_CONFIG
    if split:  # split: the bf16 limbs (hi, lo) of the RoPE output instead of the float32 output
        outs = [ttnn.allocate_tensor_on_device(ttnn.Shape([B, H, S, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mem)
                for _ in range(2)]
    else:
        outs = [ttnn.allocate_tensor_on_device(ttnn.Shape([B, H, S, D]), ttnn.float32, ttnn.TILE_LAYOUT, device, mem)]
    out = outs[0]
    n_tiles = B * H * St * Dt
    reader_ct = [Dt, St, H, 1 if cb > 1 else 0, wt, col0]
    for t in (x, cos, sin):
        reader_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, group1, group2, per1, per2 = ttnn.split_work_to_cores(all_cores, n_tiles)
    page = 4096  # one float32 tile
    cbs = [
        ttnn.CBDescriptor(
            total_size=pages * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=page)],
        )
        for i, pages in ((0, 8), (16, 2))  # the four input tiles of an output tile double-buffered
        if not (split and i == 16)
    ]
    if split:  # the limbs (bf16 hi / lo, and hi's bf16 scratch) and the float32 RoPE output's scratch
        for i, dtype, pg in ((16, ttnn.bfloat16, 2048), (17, ttnn.bfloat16, 2048), (24, ttnn.bfloat16, 2048),
                             (25, ttnn.float32, 4096)):
            cbs.append(ttnn.CBDescriptor(
                total_size=2 * pg,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=pg)],
            ))
    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    addrs = [x.buffer_address(), cos.buffer_address(), sin.buffer_address()]
    start = 0
    for group, per in ((group1, per1), (group2, per2)):
        for r in group.ranges():
            for cx in range(r.start.x, r.end.x + 1):
                for cy in range(r.start.y, r.end.y + 1):
                    rd_rt[cx][cy] = addrs + [per, start]
                    if split:
                        wr_rt[cx][cy] = [outs[0].buffer_address(), outs[1].buffer_address(), per, start, 0]
                    else:
                        wr_rt[cx][cy] = [out.buffer_address(), per, start]
                    cp_rt[cx][cy] = [per, start]
                    start += per
    # as binary_ng / unary on float32: inputs unpacked to DEST as float32, float32 DEST, precise SFPU
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * 32
    modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if split:
        modes[25] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    if split:
        writer, writer_ct = os.path.join(_KERNELS, "writer_two_outputs.cpp"), []
        for t in outs:
            writer_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    else:
        writer = os.path.join(_TT_METAL, _WRITER)
        writer_ct = [16] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "reader_rope.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=reader_ct,
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=writer,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=writer_ct,
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "rope_split_bf16.cpp" if split else "rope_swap.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Dt, 1],
            runtime_args=cp_rt,
            config=cfg,
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    if split:
        ttnn.generic_op([x, cos, sin, *outs], program)
        return tuple(outs)
    return ttnn.generic_op([x, cos, sin, out], program)


_SIN_SIGNED = {}  # id(sin) -> (sin, [-sin | sin] over the head's two halves)


def _sin_signed(sin, half):
    """sin with rotate_half's sign folded in: -sin on the first `half` columns (exact), built once per table."""
    hit = _SIN_SIGNED.get(id(sin))
    if hit is None or hit[0] is not sin:
        if len(_SIN_SIGNED) >= 8:
            _SIN_SIGNED.clear()
        shape = [int(d) for d in sin.shape]
        a = ttnn.slice(sin, [0] * len(shape), shape[:-1] + [half])
        b = ttnn.slice(sin, [0] * (len(shape) - 1) + [half], shape)
        hit = (sin, ttnn.concat([ttnn.neg(a), b], dim=-1))
        _SIN_SIGNED[id(sin)] = hit
    return hit[1]


def fused_rope_rows(x, cos, sin, mem=None):
    """fused_rope for a head width D whose half is not tile aligned (D / 2 a multiple of 8, e.g. 80): x [B, H, S, D]
    float32 TILE (padded columns zero), cos / sin [1, 1, S, D] -> x * cos + rotate_half(x) * sin, bit-identical to the
    ttnn chain (-x2 * sin is x2 * -sin exactly; the padded columns stay zero). kernels/reader_rope_rows.cpp builds
    each head row's half-swapped tiles in L1; rope_swap.cpp makes the same SFPU multiplies and add. None when the
    shapes do not fit."""
    if len(x.shape) != 4 or any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT for t in (x, cos, sin)):
        return None
    if x.is_sharded() or cos.is_sharded() or sin.is_sharded():
        return None
    B, H, S, D = (int(d) for d in x.shape)
    Dt = -(-D // 32)
    if D % 16 or (D // 2) % 8 or S % 32 or int(x.padded_shape[-2]) != S or int(x.padded_shape[-1]) != Dt * 32:
        return None
    if list(cos.shape) != [1, 1, S, D] or list(sin.shape) != [1, 1, S, D]:
        return None
    sin = _sin_signed(sin, D // 2)
    St = S // 32
    device = x.device()
    out = ttnn.allocate_tensor_on_device(x.shape, ttnn.float32, ttnn.TILE_LAYOUT, device, mem or ttnn.DRAM_MEMORY_CONFIG)
    n_groups = B * H * St
    reader_ct = [Dt, St, D]
    for t in (x, cos, sin):
        reader_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, group1, group2, per1, per2 = ttnn.split_work_to_cores(all_cores, n_groups)
    page = 4096  # one float32 tile
    cbs = [
        ttnn.CBDescriptor(
            total_size=pages * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=page)],
        )
        for i, pages in ((0, 8 * Dt), (16, 2))  # a head row group's 4 * Dt tiles double-buffered
    ]
    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    addrs = [x.buffer_address(), cos.buffer_address(), sin.buffer_address()]
    start = 0
    for group, per in ((group1, per1), (group2, per2)):
        for r in group.ranges():
            for cx in range(r.start.x, r.end.x + 1):
                for cy in range(r.start.y, r.end.y + 1):
                    rd_rt[cx][cy] = addrs + [per, start]
                    wr_rt[cx][cy] = [out.buffer_address(), per * Dt, start * Dt]
                    cp_rt[cx][cy] = [per * Dt, start * Dt]
                    start += per
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * 32
    modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "reader_rope_rows.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=reader_ct,
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_TT_METAL, _WRITER),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[16] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "rope_swap.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Dt, 0],
            runtime_args=cp_rt,
            config=cfg,
        ),
    ]
    return ttnn.generic_op([x, cos, sin, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))


def fused_rms_rope_split(x, w, eps, cos, sin, mem=None):
    """(hi, lo) bf16 limbs of fused_rope_split(fused_rms_norm(x, w, eps), cos, sin) for x [B, H, S, D] float32 TILE,
    a per-row weight w [1, 1, S, D] and rotate_half tables cos / sin [1, 1, S, D]: one program
    (kernels/rms_rope_split_bf16.cpp) making each tile row's scale as rms_rows' rms_scale.cpp does, then the norm,
    the RoPE and the split in DEST -- bit-identical limbs from one read of x, without the row scale or normalised
    float32 tensors; None when the shapes do not fit."""
    return fused_rms_rope(x, w, eps, cos, sin, mem, split=True)


def fused_rms_rope(x, w, eps, cos, sin, mem=None, split=False):
    """fused_rope(fused_rms_norm(x, w, eps), cos, sin) (split: fused_rms_rope_split's limbs instead) for x [B, H, S, D]
    float32 TILE, w a [1, 1, 1, D] row or a per-row [1, 1, S, D] table and rotate_half tables cos / sin [1, 1, S, D]
    in one program (kernels/rms_rope_split_bf16.cpp), bit-identical; None when the shapes do not fit."""
    from models.demos.qwen_image_edit.tt import rms_rows

    ts = (x, w, cos, sin)
    if len(x.shape) != 4 or any(len(t.shape) != 4 for t in ts):
        return None
    if any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in ts):
        return None
    B, H, S, D = (int(d) for d in x.shape)
    if D % 64 or S % 32 or list(x.padded_shape) != list(x.shape):
        return None
    if any([int(d) for d in t.shape] != [1, 1, S, D] for t in (cos, sin)):
        return None
    row_w = [int(d) for d in w.shape] == [1, 1, 1, D]
    if not row_w and [int(d) for d in w.shape] != [1, 1, S, D]:
        return None
    Dt, St = D // 32, S // 32
    device = x.device()
    mem = mem or ttnn.DRAM_MEMORY_CONFIG
    if split:
        outs = [ttnn.allocate_tensor_on_device(ttnn.Shape([B, H, S, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mem)
                for _ in range(2)]
    else:
        outs = [ttnn.allocate_tensor_on_device(ttnn.Shape([B, H, S, D]), ttnn.float32, ttnn.TILE_LAYOUT, device, mem)]
    n_rows = B * H * St
    reader_ct = [Dt, St, int(row_w)]
    for t in (x, w, cos, sin):
        reader_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, group1, group2, per1, per2 = ttnn.split_work_to_cores(all_cores, n_rows)
    cbs = [
        ttnn.CBDescriptor(
            total_size=pages * pg,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=pg)],
        )
        # a row of x, the row scale, a column pair's six table tiles and a row of each limb, double-buffered
        for i, pages, dt, pg in ((0, 2 * Dt, ttnn.float32, 4096), (1, 2, ttnn.float32, 4096),
                                 (2, 12, ttnn.float32, 4096),
                                 *(((16, 2 * Dt, ttnn.bfloat16, 2048), (17, 2 * Dt, ttnn.bfloat16, 2048)) if split
                                   else ((16, 2 * Dt, ttnn.float32, 4096),)))
    ]
    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    addrs = [x.buffer_address(), w.buffer_address(), cos.buffer_address(), sin.buffer_address()]
    start = 0
    for group, per in ((group1, per1), (group2, per2)):
        for r in group.ranges():
            for cx in range(r.start.x, r.end.x + 1):
                for cy in range(r.start.y, r.end.y + 1):
                    rd_rt[cx][cy] = addrs + [per, start]
                    if split:
                        wr_rt[cx][cy] = [outs[0].buffer_address(), outs[1].buffer_address(), per * Dt, start * Dt, 0]
                    else:
                        wr_rt[cx][cy] = [outs[0].buffer_address(), per * Dt, start * Dt]
                    cp_rt[cx][cy] = [per]
                    start += per
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.dst_full_sync_en = True  # seven float32 DEST tiles per column pair
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * 32
    modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
    modes[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    if split:
        writer, writer_ct = os.path.join(_KERNELS, "writer_two_outputs.cpp"), []
        for t in outs:
            writer_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    else:
        writer = os.path.join(_TT_METAL, _WRITER)
        writer_ct = [16] + list(ttnn.TensorAccessorArgs(outs[0]).get_compile_time_args())
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "reader_rms_rope.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=reader_ct,
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=writer,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=writer_ct,
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "rms_rope_split_bf16.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Dt, rms_rows._f32_bits(1.0 / D), rms_rows._f32_bits(eps), int(row_w), int(split)],
            runtime_args=cp_rt,
            config=cfg,
        ),
    ]
    out = ttnn.generic_op([x, w, cos, sin, *outs], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return tuple(outs) if split else out
