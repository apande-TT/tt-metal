# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Sum of the n equal source blocks of a float32 tensor as one C++ Metalium kernel (ttnn.generic_op).

Used for the local part of the transformer's exact all_to_all TP reduce (_ccl.A2A_SUM_FN): one pass
over the blocks instead of n slices + n - 1 ttnn.add calls. The compute kernel unpacks the float32 tiles
to DEST (UnpackToDestFp32) and adds them with the SFPU float32 add (round to nearest even) in source
order, the same adds as the ttnn.add chain, so the result is bit-identical.
"""
from __future__ import annotations

import os

import ttnn

# the kernels live next to this module; the stock writer is found under TT_METAL_HOME
_KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
_TT_METAL = os.environ.get("TT_METAL_HOME", "")


def fused_block_sum(g, n, part, mem):
    """g [n * part[0], ...] float32 TILE -> sum of its n blocks of shape `part` (block i = source i)."""
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(part), ttnn.float32, ttnn.TILE_LAYOUT, g.device(), mem)
    block_tiles = _tiles(out)
    reader_ct = [block_tiles, n] + list(ttnn.TensorAccessorArgs(g).get_compile_time_args())
    return _sum_program([g], out, n, "reader_sum_blocks.cpp", reader_ct)


def fused_block_sum_bias(g, n, part, mem, bias_rows):
    """fused_block_sum + bias: the sum of g's n blocks, then + bias_rows [32, N] float32 (the bias row replicated
    over a tile's rows) -- the same SFPU float32 adds in the same order as ttnn.add(fused_block_sum(...), bias)."""
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(part), ttnn.float32, ttnn.TILE_LAYOUT, g.device(), mem)
    reader_ct = [_tiles(out), n, int(out.padded_shape[-1]) // 32]
    for t in (g, bias_rows):
        reader_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    return _sum_program([g, bias_rows], out, n + 1, "reader_sum_blocks_bias.cpp", reader_ct)


def fused_sum_bias(a, b, bias_rows, mem, split=None):
    """(a + b) + bias for float32 TILE a, b of one shape [..., N] and bias_rows [32, N] float32 (the bias row
    replicated over a tile's rows): the limb products' sum and the bias add of a precise linear in one pass,
    the same two SFPU float32 adds in the same order as ttnn.add(ttnn.add(a, b), bias). split: row counts of a's dim 0
    items [B, S, N]: item j's first split[j] rows written as its own tensor [1, split[j], N] (a tuple; each item's tiles
    on its own block of grid rows) -- the ttnn.slice of each item off the summed output folded into this pass; None
    where the shapes do not split."""
    reader_ct = [int(a.padded_shape[-1]) // 32]
    for t in (a, b, bias_rows):
        reader_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    if split:  # split: the items' row counts (each <= a.shape[1])
        if len(a.shape) != 3 or int(a.shape[0]) != len(split) or any(not 0 < n <= int(a.shape[1]) for n in split):
            return None
        shapes = [ttnn.Shape([1, n, int(a.shape[-1])]) for n in split]
        outs = [ttnn.allocate_tensor_on_device(sh, ttnn.float32, ttnn.TILE_LAYOUT, a.device(), mem) for sh in shapes]
        return tuple(_sum_program([a, b, bias_rows], outs, 3, "reader_sum_bias.cpp", reader_ct, src_block=_tiles(a) // len(split)))
    out = ttnn.allocate_tensor_on_device(a.shape, ttnn.float32, ttnn.TILE_LAYOUT, a.device(), mem)
    return _sum_program([a, b, bias_rows], out, 3, "reader_sum_bias.cpp", reader_ct)


def fused_face_sum_bias(y, rows, bias_rows, mem):
    """(a + b) + bias for a float32 TILE y [32, N] holding two limbs' products in one tile row: a its rows 0..15, b
    its rows 16..31 (the first `rows` <= 16 of each valid) -> float32 [rows, N], the same SFPU float32 adds in the
    same order as fused_sum_bias(a, b, bias_rows); None for any other shape."""
    if len(y.shape) != 2 or int(y.padded_shape[-2]) != 32 or rows > 16 or y.is_sharded():
        return None
    shape = [rows, int(y.shape[-1])]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.float32, ttnn.TILE_LAYOUT, y.device(), mem)
    reader_ct = [int(y.padded_shape[-1]) // 32]
    for t in (y, bias_rows):
        reader_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    return _sum_program([y, bias_rows], out, 3, "reader_face_sum_bias.cpp", reader_ct)


def _tiles(t):
    vol = 1
    for d in t.padded_shape:
        vol *= int(d)
    return vol // 1024


def _sum_program(srcs, out, n, reader, reader_ct, src_block=0):
    """kernels/sum_blocks.cpp over the n source tiles `reader` streams per output tile of `out`; the reader's
    runtime args are the source addresses, then (tile count, first tile). out a list of k equal tensors: the output
    tiles in k blocks, block j (source tiles from j * src_block, out[j]'s tile count of them) written to out[j] by its
    own grid rows (-> the list)."""
    outs = out if isinstance(out, list) else [out]
    device = outs[0].device()
    grid = device.compute_with_storage_grid_size()
    k = len(outs)
    rows_k = grid.y // k  # grid rows per output block
    # (cores, group1, group2, per1, per2, block) per output block
    blocks = []
    for j in range(k):
        cr = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, j * rows_k), ttnn.CoreCoord(grid.x - 1, (j + 1) * rows_k - 1))]
            if k > 1
            else [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]
        )
        _, cj, g1, g2, p1, p2 = ttnn.split_work_to_cores(cr, _tiles(outs[j]))
        blocks.append((cj, g1, g2, p1, p2, j))
    cores = blocks[0][0] if k == 1 else ttnn.CoreRangeSet([r for b in blocks for r in b[0].ranges()])
    page = 4096  # one float32 tile
    cbs = [
        ttnn.CBDescriptor(
            total_size=pages * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=page)],
        )
        for i, pages in ((0, 2 * n), (16, 2))  # the n source tiles of an output tile double-buffered
    ]
    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    addrs = [t.buffer_address() for t in srcs]
    for _, group1, group2, per1, per2, j in blocks:
        start = 0  # within output block j
        for group, per in ((group1, per1), (group2, per2)):
            for r in group.ranges():
                for x in range(r.start.x, r.end.x + 1):
                    for y in range(r.start.y, r.end.y + 1):
                        rd_rt[x][y] = addrs + [per, j * src_block + start]
                        wr_rt[x][y] = [outs[j].buffer_address(), per, start]
                        cp_rt[x][y] = [per]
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
            kernel_source=os.path.join(_KERNELS, reader),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=reader_ct,
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(
                _TT_METAL,
                "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp",
            ),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[16] + list(ttnn.TensorAccessorArgs(outs[0]).get_compile_time_args()),
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "sum_blocks.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[n],
            runtime_args=cp_rt,
            config=cfg,
        ),
    ]
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    y = ttnn.generic_op(srcs + outs, prog)
    return outs if isinstance(out, list) else y


def fused_block_sum_gated(g, n, part, mem, bias_rows, gate, residual, split_dim, cluster_axis):
    """The all_to_all reduce's local sum (+ bias_rows) with the gated residual update in one pass:
    r_slice + gate * sum(g's n blocks of shape `part`) [+ bias], where r_slice is this device's slice of `residual`
    along `split_dim` of the 4-D [1, B, S, W] layout (its batch items for split_dim 1, its tile rows for 2) -- the
    slice the all_to_all handed it -- so each device runs its own program (MeshProgramDescriptor). The same SFPU
    float32 adds and multiply as fused_block_sum(_bias) + ttnn.multiply(gate, .) + ttnn.add(r_slice, .).
    gate: [B or 1, 1, W] float32, or None for r_slice + sum; residual: [B, S, W] float32, or already this device's
    own slice ([B, S / n, W] tokens or [B / n, S, W] batch items). None when the shapes do not fit."""
    has_gate = gate is not None
    ts = [g, residual] + ([gate] if has_gate else []) + ([bias_rows] if bias_rows is not None else [])
    if any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in ts):
        return None
    if len(part) != 4 or int(part[0]) != 1 or split_dim not in (1, 2) or len(residual.shape) != 3:
        return None
    B, S, W = (int(v) for v in residual.shape)
    _, b_loc, s_loc, w = (int(v) for v in part)
    if w != W or S % 32 or s_loc % 32 or W % 32 or list(residual.padded_shape) != list(residual.shape):
        return None
    # gate [B or 1, 1, W] (item b in its own tile row) or [B or 1, W] (item b in row b of one tile row); B the whole
    # batch (also when the residual is this device's batch slice)
    gB = int(gate.shape[0]) if has_gate else 1
    gate_rows = has_gate and len(gate.shape) == 2
    full_b = b_loc * n if split_dim == 1 else B
    if has_gate and (
        len(gate.shape) not in (2, 3)
        or int(gate.shape[-1]) != W
        or (not gate_rows and int(gate.shape[1]) != 1)
        or gB not in (1, full_b)
        or (gate_rows and gB > 32)
    ):
        return None
    gate = gate if has_gate else residual  # the reader's (unused) gate accessor
    Wt, Rt, Rt_loc = W // 32, S // 32, s_loc // 32
    # the residual is the device's own slice: its tile rows (split_dim 2) or its batch items (split_dim 1)
    local = S == s_loc and B == b_loc  # (with n = 1 too: an already reduced slice)
    device = g.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(part), ttnn.float32, ttnn.TILE_LAYOUT, device, mem)
    n_tiles = _tiles(out)
    has_bias = bias_rows is not None
    reader_ct = [n_tiles, n, Wt, Rt_loc, Rt, 1 if has_bias else 0, 1 if gB > 1 else 0, int(has_gate)]
    for t in (g, bias_rows if has_bias else g, residual, gate):
        reader_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, group1, group2, per1, per2 = ttnn.split_work_to_cores(all_cores, n_tiles)
    page = 4096  # one float32 tile
    n_in = n  # source tiles; the bias row arrives on cb 3
    cbs = [
        ttnn.CBDescriptor(
            total_size=pages * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=page)],
        )
        for i, pages in ((0, 2 * n_in), (1, 2), (2, 2), (3, 2), (16, 2))
    ]
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * 32
    for i in (0, 1, 2, 3):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    addrs = [
        g.buffer_address(),
        (bias_rows if has_bias else g).buffer_address(),
        residual.buffer_address(),
        gate.buffer_address(),
    ]

    def program(k):  # device k of the split: batch items [k * b_loc, ...) or tile rows [k * Rt_loc, ...)
        b_off, r_off = (k * b_loc, 0) if split_dim == 1 else (0, 0 if local else k * Rt_loc)
        rb_off = 0 if local else b_off
        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        start = 0
        for group, per in ((group1, per1), (group2, per2)):
            for r in group.ranges():
                for cx in range(r.start.x, r.end.x + 1):
                    for cy in range(r.start.y, r.end.y + 1):
                        rd_rt[cx][cy] = addrs + [b_off, r_off, per, start, rb_off, int(gate_rows)]
                        wr_rt[cx][cy] = [out.buffer_address(), per, start]
                        cp_rt[cx][cy] = [per]
                        start += per
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(_KERNELS, "reader_sum_gated.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=reader_ct,
                runtime_args=rd_rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(
                    _TT_METAL,
                    "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp",
                ),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=[16] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
                runtime_args=wr_rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(_KERNELS, "sum_gated.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=[n_in, int(has_gate), int(has_bias)],
                runtime_args=cp_rt,
                config=cfg,
            ),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)

    rows, cols = (int(v) for v in tuple(device.shape))
    mesh_prog = ttnn.MeshProgramDescriptor()
    for k in range(rows if cluster_axis == 0 else cols):
        lo = ttnn.MeshCoordinate(k, 0) if cluster_axis == 0 else ttnn.MeshCoordinate(0, k)
        hi = ttnn.MeshCoordinate(k, cols - 1) if cluster_axis == 0 else ttnn.MeshCoordinate(rows - 1, k)
        mesh_prog[ttnn.MeshCoordinateRange(lo, hi)] = program(k)
    io = [g] + ([bias_rows] if has_bias else []) + [residual] + ([gate] if has_gate else []) + [out]
    return ttnn.generic_op(io, mesh_prog)


def mesh_row_block(x, n_blocks, cluster_axis=0):
    """Replicated TILE x [B, ...] -> on the devices at position k of `cluster_axis`, x's block k mod n_blocks along dim 0
    ([B / n_blocks, ...]): the same tensor as ttnn.mesh_partition(ttnn.concat([x] * (n / n_blocks), dim=0), dim=0,
    cluster_axis) for an axis of n devices, as one page copy per device (kernels/copy_pages.cpp) without building the
    concat. None when the shapes do not fit."""
    device = x.device()
    rows, cols = (int(v) for v in tuple(device.shape))
    n = rows if cluster_axis == 0 else cols
    shape = [int(d) for d in x.shape]
    if x.layout != ttnn.TILE_LAYOUT or x.is_sharded() or n % n_blocks or shape[0] % n_blocks:
        return None
    if [int(d) for d in x.padded_shape] != shape:
        return None
    b = shape[0] // n_blocks
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([b] + shape[1:]), x.dtype, ttnn.TILE_LAYOUT, device, x.memory_config())
    page = 4096 if x.dtype == ttnn.float32 else 2048
    n_pages = _tiles(out)
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, group1, group2, per1, per2 = ttnn.split_work_to_cores(all_cores, n_pages)
    fmt = ttnn.float32 if x.dtype == ttnn.float32 else ttnn.bfloat16
    cbs = [
        ttnn.CBDescriptor(
            total_size=page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=fmt, page_size=page)],
        )
    ]
    ct = list(ttnn.TensorAccessorArgs(x).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

    def program(k):
        rt = ttnn.RuntimeArgs()
        start = 0
        for group, per in ((group1, per1), (group2, per2)):
            for r in group.ranges():
                for cx in range(r.start.x, r.end.x + 1):
                    for cy in range(r.start.y, r.end.y + 1):
                        rt[cx][cy] = [x.buffer_address(), out.buffer_address(), (k % n_blocks) * n_pages, per, start]
                        start += per
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(_KERNELS, "copy_pages.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            )
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)

    mesh_prog = ttnn.MeshProgramDescriptor()
    for k in range(n):
        lo = ttnn.MeshCoordinate(k, 0) if cluster_axis == 0 else ttnn.MeshCoordinate(0, k)
        hi = ttnn.MeshCoordinate(k, cols - 1) if cluster_axis == 0 else ttnn.MeshCoordinate(rows - 1, k)
        mesh_prog[ttnn.MeshCoordinateRange(lo, hi)] = program(k)
    return ttnn.generic_op([x, out], mesh_prog)
