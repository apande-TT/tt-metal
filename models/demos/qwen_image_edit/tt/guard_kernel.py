# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The guarded exact-lane tail of the precise linears as ONE Metalium kernel (ttnn.generic_op).

The text-encoder ports' EXACT_MODE "guarded" (models/demos/qwen_image_edit_text_encoder/_stubs/attention.py,
_guarded) finishes every precise linear / matmul with

    y = where(|ex - dn| <= tol, ex, median(ex, dn, -nn)) + lo

spelled as ~9 float32 ttnn passes over the [rows, N] output (subtract, compare, 4x min/max, where, add),
each a full DRAM round trip. This kernel reads ex, dn, nn, tol, lo once and writes y once, with the same
SFPU calls those ttnn ops make on float32 operands unpacked straight to DST, so y is bit-identical.

Kernels: kernels/guard_tail_reader.cpp (five operands -> c_0..c_4), kernels/guard_tail_compute.cpp, and
ttnn's stock interleaved unary writer (c_16 -> y).
"""

from __future__ import annotations

import ttnn

TILE = 32
_DIR = "models/demos/qwen_image_edit/tt/kernels"
_READER = f"{_DIR}/guard_tail_reader.cpp"
_COMPUTE = f"{_DIR}/guard_tail_compute.cpp"
_VOTE_COMPUTE = f"{_DIR}/vote_tail_compute.cpp"
_SUM_COMPUTE = f"{_DIR}/sum_parts_compute.cpp"
_SPLIT_COMPUTE = f"{_DIR}/split_limbs_compute.cpp"
_TWO_OUT_WRITER = f"{_DIR}/two_out_writer.cpp"
_WRITER = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp"
_IN_CBS = (0, 1, 2, 3, 4, 5)
_OUT_CB = 16  # the outputs' CBs: c_16, then c_17, c_18
_FP32_TILE_BYTES = 4096


def _cores(grid, n_tiles):
    """Row-major split of n_tiles over the compute grid: [(core, start, count)], each core a contiguous run."""
    n_cores = min(n_tiles, grid.x * grid.y)
    per, extra = divmod(n_tiles, n_cores)
    out, start = [], 0
    for i in range(n_cores):
        count = per + (1 if i < extra else 0)
        out.append((ttnn.CoreCoord(i % grid.x, i // grid.x), start, count))
        start += count
    return out


def _program(ins, y, n_tiles, compute=_COMPUTE, mods=(), offs=(), compute_args=()):
    """Up to six float32 tile operands -> y (one tensor, or two / three written through c_16..c_18), tile by tile;
    operand k read at page (i % mods[k] when nonzero, else i) + offs[k] (missing mods / offs are 0)."""
    mods = list(mods) + [0] * (len(_IN_CBS) - len(mods))
    offs = list(offs) + [0] * (len(_IN_CBS) - len(offs))
    n_in = len(ins)
    ys = list(y) if isinstance(y, (list, tuple)) else [y]
    grid = ys[0].device().compute_with_storage_grid_size()
    work = _cores(grid, n_tiles)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb_desc(cb, dtype):
        page = _FP32_TILE_BYTES if dtype == ttnn.float32 else _FP32_TILE_BYTES // 2
        return ttnn.CBDescriptor(
            total_size=2 * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb, data_format=dtype, page_size=page)],
        )

    cbs = [cb_desc(cb, ttnn.float32) for cb in _IN_CBS[:n_in]]
    cbs += [cb_desc(_OUT_CB + k, t.dtype) for k, t in enumerate(ys)]

    pad = len(_IN_CBS) - n_in  # the reader's unused operand slots repeat operand 0 (never read)
    reader_cta = []
    for t in list(ins) + [ins[0]] * pad:
        reader_cta.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    reader_cta.append(n_in)
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    addrs = [t.buffer_address() for t in ins] + [0] * pad
    for c, start, count in work:
        # runtime layout: addr0..4, count, start, mod0..4, off0..4, then addr5, mod5, off5
        reader_rt[c.x][c.y] = addrs[:5] + [count, start] + mods[:5] + offs[:5] + [addrs[5], mods[5], offs[5]]
        compute_rt[c.x][c.y] = [count]
        if len(ys) == 1:
            writer_rt[c.x][c.y] = [ys[0].buffer_address(), count, start]
        else:  # the multi-output writer takes three address slots
            writer_rt[c.x][c.y] = [t.buffer_address() for t in ys] + [0] * (3 - len(ys)) + [count, start]

    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64  # covers Wormhole (32) and Blackhole (64) CB counts
    for cb in _IN_CBS:
        unpack[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32  # float32 operands exact in DST, not TF32
    compute_cfg.unpack_to_dest_mode = unpack

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=reader_cta,
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=compute,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=list(compute_args),
            runtime_args=compute_rt,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER if len(ys) == 1 else _TWO_OUT_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=(
                [_OUT_CB] + ttnn.TensorAccessorArgs(ys[0]).get_compile_time_args()
                if len(ys) == 1
                else [len(ys)]
                + [a for t in ys + ys[:1] * (3 - len(ys)) for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
            ),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def _plain(t, s):
    return list(t.shape) == s and t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT and not t.is_sharded()


def guard_tail(ex, dn, nn, tol, lo_fn, lo2_fn=None):
    """where(|ex - dn| <= tol, ex, median(ex, dn, -nn)) + lo_fn() [+ lo2_fn()] for same-shape interleaved float32
    tile tensors [..., M, N] (a ragged M or N -- the denoiser's 622 keys -- runs over the padded tiles: the same
    shape pads alike, and the padding's values are never read). Consumes (deallocates) ex, dn, nn, tol and the
    lo_fn() / lo2_fn() tensors. Returns None for a shape it does not take, before calling lo_fn."""
    s = list(ex.shape)
    if len(s) < 2 or not all(_plain(t, s) for t in (ex, dn, nn, tol)):
        return None
    lo = lo_fn()
    if not _plain(lo, s):  # not expected: the trailing product has the leading one's shape and dtype
        ttnn.deallocate(lo)
        return None
    ps = list(ex.padded_shape)
    n_tiles = 1
    for d in ps[:-2]:
        n_tiles *= d
    n_tiles *= (ps[-2] // TILE) * (ps[-1] // TILE)
    ins = [ex, dn, nn, tol, lo]
    if lo2_fn is not None:
        lo2 = lo2_fn()
        if not _plain(lo2, s):  # not expected, as for lo
            ttnn.deallocate(lo2)
            ttnn.deallocate(lo)
            return None
        ins.append(lo2)
    y = ttnn.empty_like(ex)
    ttnn.generic_op(ins + [y], _program(ins, y, n_tiles, compute_args=[int(lo2_fn is not None)]))
    # the inputs are dead after the tail: free them now, not at the caller's return (the text encoder and
    # the denoiser run at the edge of DRAM, where the later free fragments it)
    for t in ins:
        ttnn.deallocate(t)
    return y


_NORMS_READER = f"{_DIR}/guard_norms_reader.cpp"
_NORMS_COMPUTE = f"{_DIR}/guard_norms_compute.cpp"
_LO2_CB = 6  # guard_tail_norms' second trailing product


def _batch(t):
    v = 1
    for d in list(t.padded_shape)[:-2]:
        v *= d
    return v


# guard_tail_norms' output in L1 (interleaved) when it is at most this many bytes: the softmax reads the guarded
# scores straight back. 0 = always DRAM.
GUARD_OUT_L1_MAX = 16 * 2**20


def guard_tail_norms(ex, dn, nn, a_s, b_norm, lo_fn, lo2_fn=None):
    """guard_tail(ex, dn, nn, a_s * b_norm, lo_fn) with the tolerance's outer product formed tile by tile inside the
    kernel (a_s: the slack-scaled [.., M, 1] row norms, b_norm the [.., 1, N] column norms; each batch-matched to ex
    or a single batch broadcast over it): no output-sized tol tensor written and read back. Consumes ex, dn, nn and
    lo_fn()'s product, not a_s / b_norm. Returns None (lo_fn not called) for a shape it does not take.
    lo2_fn: a second trailing product added after lo (guard_tail's lo2: (y + lo) + lo2, the same order)."""
    s = list(ex.shape)
    # (nn None: no negated-input product -- where the guard trips the tail takes dn)
    if len(s) < 2 or not all(_plain(t, s) for t in ((ex, dn) if nn is None else (ex, dn, nn))):
        return None
    for t in (a_s, b_norm):
        if t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded():
            return None
    ps = list(ex.padded_shape)
    mt, nt = ps[-2] // TILE, ps[-1] // TILE
    pa, pb = list(a_s.padded_shape), list(b_norm.padded_shape)
    if list(a_s.shape)[-2:] != [s[-2], 1] or list(b_norm.shape)[-2:] != [1, s[-1]]:
        return None
    if pa[-2] // TILE != mt or pa[-1] != TILE or pb[-1] // TILE != nt or pb[-2] != TILE:
        return None
    nb = _batch(ex)
    if _batch(a_s) not in (1, nb) or _batch(b_norm) not in (1, nb):
        return None
    a_bstride = mt if _batch(a_s) == nb and nb > 1 else 0
    b_bstride = nt if _batch(b_norm) == nb and nb > 1 else 0
    lo = lo_fn()
    if not _plain(lo, s):
        ttnn.deallocate(lo)
        return None
    lo2 = None
    if lo2_fn is not None:
        lo2 = lo2_fn()
        if not _plain(lo2, s):  # not expected, as for lo
            ttnn.deallocate(lo2)
            ttnn.deallocate(lo)
            return None
    n_tiles = nb * mt * nt
    y = None
    if GUARD_OUT_L1_MAX and n_tiles * _FP32_TILE_BYTES <= GUARD_OUT_L1_MAX:
        # (the guarded scores stay in L1 for the softmax that reads them next; DRAM when L1 has no room)
        try:
            y = ttnn.empty(
                s, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=ex.device(), memory_config=ttnn.L1_MEMORY_CONFIG
            )
        except Exception:  # noqa: BLE001
            y = None
    y = ttnn.empty_like(ex) if y is None else y
    grid = y.device().compute_with_storage_grid_size()
    work = _cores(grid, n_tiles)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb_desc(cb):
        return ttnn.CBDescriptor(
            total_size=2 * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=cb, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )

    has_lo2 = int(lo2 is not None)
    cbs = [cb_desc(cb) for cb in (0, 1, 2, 3, 4, 5, _OUT_CB)] + ([cb_desc(_LO2_CB)] if has_lo2 else [])
    ins = [ex, dn, dn if nn is None else nn, lo, a_s, b_norm]
    reader_cta = []
    for t in ins + [lo2 if has_lo2 else lo]:  # (lo2's slot repeats lo's accessor when absent, never read)
        reader_cta.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    reader_cta += [int(nn is not None), has_lo2]
    if has_lo2:
        ins.append(lo2)
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    addrs = [t.buffer_address() for t in ins]
    for c, start, count in work:
        reader_rt[c.x][c.y] = addrs[:6] + [count, start, mt, nt, a_bstride, b_bstride] + [addrs[6] if has_lo2 else 0]
        compute_rt[c.x][c.y] = [count, start, nt]
        writer_rt[c.x][c.y] = [y.buffer_address(), count, start]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    for cb in _IN_CBS + (_LO2_CB,):
        unpack[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_NORMS_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=reader_cta,
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_NORMS_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[int(nn is not None), has_lo2],
            runtime_args=compute_rt,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op(ins + [y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    for t in [ex, dn, lo] + ([] if nn is None else [nn]) + ([lo2] if has_lo2 else []):
        ttnn.deallocate(t)
    return y


_ES_READER = f"{_DIR}/exp_split_reader.cpp"
_ES_COMPUTE = f"{_DIR}/exp_split_compute.cpp"
_ES_ROWSUM_WRITER = f"{_DIR}/es_rowsum_writer.cpp"


def exp_split(s, m, approx=True, rowsum=False):
    """(e, hi, lo) = (exp(s - m), bf16(e), bf16(e - hi)) in one pass for a float32 interleaved tile tensor s [.., M, N]
    and its row maxima m [.., M, 1] (batch-matched): the softmax's fused subtract + EXP post-activation and the P @ V
    limb split, without writing e and reading it back for the split. None for a shape it does not take."""
    sh = list(s.shape)
    if not _plain(s, sh) or len(sh) < 2:
        return None
    if m.dtype != ttnn.float32 or m.layout != ttnn.TILE_LAYOUT or m.is_sharded() or list(m.shape) != sh[:-1] + [1]:
        return None
    ps = list(s.padded_shape)
    nt = ps[-1] // TILE
    rows = 1
    for d in ps[:-1]:
        rows *= d
    n_tiles = (rows // TILE) * nt
    dev = s.device()
    grid = dev.compute_with_storage_grid_size()
    hi, lo = (ttnn.empty(sh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for _ in range(2))
    cw, n_chunks = 1, 1
    if rowsum:
        # (tile row, column chunk) items, enough of them for two per core; each item's tiles are contiguous in the
        # flat tile order, so a core's run of items is a run of tiles. e = the items' partial row sums [.., M, S*32]
        mt = rows // TILE
        want = max(1, min(nt, -(-2 * grid.x * grid.y // mt)))
        cw = -(-nt // want)
        n_chunks = -(-nt // cw)
        e = ttnn.empty(sh[:-1] + [n_chunks * TILE], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)

        def item_tile(k):
            return (k // n_chunks) * nt + min((k % n_chunks) * cw, nt)

        work = [(c, item_tile(st), item_tile(st + cnt) - item_tile(st)) for c, st, cnt in _cores(grid, mt * n_chunks)]
    else:
        e = ttnn.empty_like(s)
        work = _cores(grid, n_tiles)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb_desc(cb, dtype):
        page = _FP32_TILE_BYTES if dtype == ttnn.float32 else _FP32_TILE_BYTES // 2
        return ttnn.CBDescriptor(
            total_size=2 * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb, data_format=dtype, page_size=page)],
        )

    cbs = [cb_desc(0, ttnn.float32), cb_desc(1, ttnn.float32), cb_desc(16, ttnn.float32)]
    cbs += [cb_desc(17, ttnn.bfloat16), cb_desc(18, ttnn.bfloat16)]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        # (rowsum: the reader sets each row's padded key columns to -1e30, so they add 0 to the partial sums)
        reader_rt[c.x][c.y] = [s.buffer_address(), m.buffer_address(), count, start, nt, sh[-1] % TILE if rowsum else 0]
        compute_rt[c.x][c.y] = [count, start, nt]
        writer_rt[c.x][c.y] = (
            [hi.buffer_address(), lo.buffer_address(), e.buffer_address(), count, start, nt]
            if rowsum
            else [e.buffer_address(), hi.buffer_address(), lo.buffer_address(), count, start]
        )
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    for cb in (0, 1):
        unpack[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_ES_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[a for t in (s, m) for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()],
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_ES_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[int(bool(approx)), int(bool(rowsum)), cw],
            runtime_args=compute_rt,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_ES_ROWSUM_WRITER if rowsum else _TWO_OUT_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=(
                [cw, n_chunks] + [a for t in (hi, lo, e) for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
                if rowsum
                else [3] + [a for t in (e, hi, lo) for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
            ),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([s, m, e, hi, lo], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return e, hi, lo


def vote_tail(acc, bn, f0, e_neg, tol):
    """where(|e_x - e_neg| <= tol, e_x, median(e_x, f0, e_neg)), e_x = acc - bn: precise_affine's exact-mode
    vote tail (models/tt_dit/pipelines/qwen_image_edit_vae/_stubs/_resident.py, VOTE_TAIL), ~8 float32 ttnn
    passes over the conv output, here one, bit-identical. Same-shape interleaved float32 tile tensors [..., M, C]
    (M and C tile-aligned); bn that shape or a (1, 1, C) row broadcast over the rows. Consumes (deallocates)
    every operand. Returns None for a shape it does not take."""
    s = list(acc.shape)
    if len(s) < 2 or s[-2] % TILE or s[-1] % TILE or not all(_plain(t, s) for t in (acc, f0, e_neg, tol)):
        return None
    c = s[-1]
    if _plain(bn, s):
        row, mods = None, (0, 0, 0, 0, 0)
    elif list(bn.shape) == [1, 1, c] and bn.dtype == ttnn.float32 and bn.layout == ttnn.TILE_LAYOUT:
        # the bias row as a full (32, C) block: tile column j of every output row reads its page j
        row = ttnn.repeat(bn, (1, TILE, 1))
        mods = (0, c // TILE, 0, 0, 0)
    else:
        return None
    n_tiles = 1
    for d in s[:-2]:
        n_tiles *= d
    n_tiles *= (s[-2] // TILE) * (c // TILE)
    ins = [acc, bn if row is None else row, f0, e_neg, tol]
    y = ttnn.empty_like(acc)
    ttnn.generic_op(ins + [y], _program(ins, y, n_tiles, compute=_VOTE_COMPUTE, mods=mods))
    for t in ins + ([] if row is None else [bn]):
        ttnn.deallocate(t)
    return y


# sum_parts' result L1-interleaved when it is at most this many bytes per chip (0: g's memory config)
SUM_PARTS_L1_MAX_BYTES = 0


def sum_parts(g, n):
    """((g[0] + g[1]) + g[2]) + ... for an interleaved float32 tile tensor g = [n, ...] (the TP all-reduce's
    gathered partials), in one pass: each slab is read at its page offset, with no slice copies, and added
    in the order of the ttnn.add chain (bit-identical). Returns g[0]'s shape; None for an n or a g it does not
    take. g is left as it is."""
    s = list(g.shape)
    if not 2 <= n <= len(_IN_CBS) or s[0] != n or len(s) < 3:
        return None
    if g.dtype != ttnn.float32 or g.layout != ttnn.TILE_LAYOUT or g.is_sharded():
        return None
    ps = list(g.padded_shape)
    pages = 1
    for d in ps[1:-2]:
        pages *= d
    pages *= (ps[-2] // TILE) * (ps[-1] // TILE)
    mc = g.memory_config()
    if SUM_PARTS_L1_MAX_BYTES and pages * _FP32_TILE_BYTES <= SUM_PARTS_L1_MAX_BYTES:
        mc = ttnn.L1_MEMORY_CONFIG  # (the next op -- bias / residual add -- reads it straight back)
    y = ttnn.empty(s[1:], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=g.device(), memory_config=mc)
    return ttnn.generic_op([g, y], _sum_blk_program(g, y, n, pages))


_SUM_BLK_READER = f"{_DIR}/sum_blk_reader.cpp"
_SUM_BLK_COMPUTE = f"{_DIR}/sum_blk_compute.cpp"
_SUM_BLK = 4  # tiles per slab per barrier / per DST acquire (2 x 4 float32 tiles fill the 8-tile DST)


def _sum_blk_program(g, y, n, pages):
    """SUM_PARTS' program, blocked: the reader moves _SUM_BLK tiles of every slab per barrier and the compute sums
    them under one DST acquire (each init once per block), the same adds in the same order per tile."""
    grid = y.device().compute_with_storage_grid_size()
    work = _cores(grid, pages)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb_desc(cb):
        return ttnn.CBDescriptor(
            total_size=2 * _SUM_BLK * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=cb, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )

    cbs = [cb_desc(k) for k in range(n)] + [cb_desc(_OUT_CB)]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        reader_rt[c.x][c.y] = [g.buffer_address(), count, start, pages]
        compute_rt[c.x][c.y] = [count]
        writer_rt[c.x][c.y] = [y.buffer_address(), count, start]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    for k in range(n):
        unpack[k] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_SUM_BLK_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(g).get_compile_time_args() + [n, _SUM_BLK],
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_SUM_BLK_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[n, _SUM_BLK],
            runtime_args=compute_rt,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def sum_list(ts):
    """((ts[0] + ts[1]) + ts[2]) + ... for 2..6 same-shape interleaved float32 tile tensors (an exact-lane sum's
    products), in one pass, bit-identical to the ttnn.add chain. Consumes (deallocates) ts. None for a list it
    does not take (ts left as they are)."""
    if not 2 <= len(ts) <= len(_IN_CBS):
        return None
    s = list(ts[0].shape)
    if len(s) < 2 or not all(_plain(t, s) for t in ts):
        return None
    ps = list(ts[0].padded_shape)
    pages = 1
    for d in ps[:-2]:
        pages *= d
    pages *= (ps[-2] // TILE) * (ps[-1] // TILE)
    y = ttnn.empty_like(ts[0])
    ttnn.generic_op(list(ts) + [y], _program(ts, y, pages, compute=_SUM_COMPUTE, compute_args=[len(ts)]))
    for t in ts:
        ttnn.deallocate(t)
    return y


_BIAS_RB = {}


def bias_resid_add(part, b_s, r_s, key):
    """(part + bias) + r_s in one pass, bit-identical to ttnn.add(r_s, ttnn.add(part, b_s)): part, r_s same-shape
    float32 tiles [.., M, C], b_s the float32 [1, C] bias slice. The bias as a [32, C] row block (every row the bias),
    read at page i % (C / 32); built once per key and kept in L1 (no DRAM allocation after build). None if it does
    not take the shapes (inputs left as they are, nothing consumed)."""
    s = list(part.shape)
    if len(s) < 2 or not _plain(part, s) or not _plain(r_s, s) or s[-1] % TILE or s[-2] % TILE:
        return None
    ct = s[-1] // TILE
    rb = _BIAS_RB.get(key)
    if rb is None:
        b2 = ttnn.reshape(b_s, [1, s[-1]])
        if b2.dtype != ttnn.float32:
            b2 = ttnn.typecast(b2, ttnn.float32)
        rb = ttnn.to_memory_config(ttnn.repeat(b2, (TILE, 1)), ttnn.L1_MEMORY_CONFIG)
        _BIAS_RB[key] = rb
    ps = list(part.padded_shape)
    pages = 1
    for d in ps[:-2]:
        pages *= d
    pages *= (ps[-2] // TILE) * ct
    y = ttnn.empty(s, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=part.device())
    ttnn.generic_op(
        [part, rb, r_s, y], _program([part, rb, r_s], y, pages, compute=_SUM_COMPUTE, mods=[0, ct, 0], compute_args=[3])
    )
    return y


_LC_READER = f"{_DIR}/lane_cols_reader.cpp"
_LC_COMPUTE = f"{_DIR}/lane_cols_compute.cpp"


def lane_cols_sum(g, lanes):
    """sum_r g[..., r * n : (r + 1) * n] (left to right, the ttnn.add chain's float32 values) for an interleaved
    float32 tile tensor g [..., M, lanes * n] -- the N-stacked exact-lane product x @ [w_0 | ... | w_{L-1}] -- in one
    pass with no slice copies. Consumes (deallocates) g. None for a g it does not take (g left as it is)."""
    s, ps = list(g.shape), list(g.padded_shape)
    if len(s) < 2 or g.dtype != ttnn.float32 or g.layout != ttnn.TILE_LAYOUT or g.is_sharded():
        return None
    if not 2 <= lanes <= 8 or s[-1] % (lanes * TILE) or ps[-1] != s[-1]:
        return None
    n = s[-1] // lanes
    nt = n // TILE
    n_tiles = nt * (ps[-2] // TILE)
    for d in ps[:-2]:
        n_tiles *= d
    y = ttnn.empty(
        s[:-1] + [n], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=g.device(), memory_config=g.memory_config()
    )
    work = _cores(g.device().compute_with_storage_grid_size(), n_tiles)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb(index, pages):
        return ttnn.CBDescriptor(
            total_size=pages * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )

    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        reader_rt[c.x][c.y] = [g.buffer_address(), count, start]
        compute_rt[c.x][c.y] = [count]
        writer_rt[c.x][c.y] = [y.buffer_address(), count, start]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    unpack[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_LC_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(g).get_compile_time_args() + [lanes, nt],
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_LC_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[lanes],
            runtime_args=compute_rt,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb(0, 2 * lanes), cb(_OUT_CB, 2)])
    ttnn.generic_op([g, y], program)
    ttnn.deallocate(g)
    return y


_MM_READER = f"{_DIR}/masked_mm_reader.cpp"
_MM_COMPUTE = f"{_DIR}/masked_mm_compute.cpp"
_MM_WRITER = f"{_DIR}/masked_mm_writer.cpp"
_COL_MASKS = {}
_MM_L1_BYTES = 1000 * 1024


def _col_masks(device, lanes=8):
    """The column-lane mask tiles ([lanes x 32, 32] bf16; tile r keeps the columns j % lanes == r: lane r of an
    input's K)."""
    key = (id(device), lanes)
    if key not in _COL_MASKS:
        vals = [1.0 if j % lanes == r else 0.0 for r in range(lanes) for _ in range(TILE) for j in range(TILE)]
        m = ttnn.Tensor(vals, [lanes * TILE, TILE], ttnn.float32, ttnn.TILE_LAYOUT, device)
        _COL_MASKS[key] = ttnn.typecast(m, ttnn.bfloat16)
    return _COL_MASKS[key]


def _col_masks_ones(device, lanes):
    """_col_masks plus one all-ones tile (index lanes): the lane slot of masked_lane_linear's folded trailing limb."""
    key = (id(device), lanes, "ones")
    if key not in _COL_MASKS:
        vals = [1.0 if j % lanes == r else 0.0 for r in range(lanes) for _ in range(TILE) for j in range(TILE)]
        vals += [1.0] * (TILE * TILE)
        m = ttnn.Tensor(vals, [(lanes + 1) * TILE, TILE], ttnn.float32, ttnn.TILE_LAYOUT, device)
        _COL_MASKS[key] = ttnn.typecast(m, ttnn.bfloat16)
    return _COL_MASKS[key]


def masked_lane_linear(x, w, fidelity=ttnn.MathFidelity.HiFi3, lanes=8, x_lo=None, bias=None):
    """sum_r lane_r(x) @ w in float32 (lane r of x keeping its K columns k % 8 == r: the exact-lane sum of the
    weight-side lanes) for a bf16 interleaved tile input [..., M, K] and bf16 weight [K, N] (M, K, N tile-aligned),
    with no 8x copy of x: each core masks its own x tiles into their lanes in L1 and reads w once. None for a shape
    it does not take."""
    s, ws = list(x.shape), list(w.shape)
    if len(s) < 2 or len(ws) != 2 or s[-1] != ws[0] or s[-2] % TILE or s[-1] % TILE or ws[1] % TILE:
        return None
    if x.dtype != ttnn.bfloat16 or w.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or x.is_sharded():
        return None
    if w.layout != ttnn.TILE_LAYOUT or w.is_sharded() or list(x.padded_shape) != s:
        return None
    if x_lo is not None and (
        list(x_lo.padded_shape) != s
        or x_lo.dtype != ttnn.bfloat16
        or x_lo.layout != ttnn.TILE_LAYOUT
        or x_lo.is_sharded()
    ):
        return None
    extra = 0 if x_lo is None else 1
    rows = 1
    for d in s[:-1]:
        rows *= d
    mt, kt, nt = rows // TILE, s[-1] // TILE, ws[1] // TILE
    dev = x.device()
    work = _cores(dev.compute_with_storage_grid_size(), mt)
    rmax = max(c for _, _, c in work)
    page = _FP32_TILE_BYTES // 2
    ln = lanes + extra
    fixed = (2 * rmax * (1 + extra) + ln + ln * rmax) * page  # x (+ lo) (double), masks, lanes
    nc = next(
        (
            d
            for d in range(nt, 0, -1)
            if nt % d == 0 and fixed + d * (rmax * _FP32_TILE_BYTES + 2 * page) <= _MM_L1_BYTES
        ),
        0,
    )
    w_bufs = 2
    # a single-buffered weight row when it cuts the column chunks: each chunk re-masks every x tile into its lanes
    nc1 = next(
        (d for d in range(nt, 0, -1) if nt % d == 0 and fixed + d * (rmax * _FP32_TILE_BYTES + page) <= _MM_L1_BYTES),
        0,
    )
    if nc and nc1 and nt // nc1 < nt // nc:
        nc, w_bufs = nc1, 1
    if not nc:
        return None
    if bias is not None and nc != nt:  # (the bias pre-fill takes one output block per core)
        return None
    sbw = 2 if nc % 2 == 0 else 1  # (2-row subblocks: 2 x sbw <= the 4 float32 DST tiles)
    masks = _col_masks(dev, lanes) if not extra else _col_masks_ones(dev, lanes)
    b_rows = None
    if bias is not None:  # [32, N] float32, every row the bias: the output blocks' starting value
        b32 = bias if bias.dtype == ttnn.float32 else ttnn.typecast(bias, ttnn.float32)
        b_rows = ttnn.repeat(ttnn.reshape(b32, [1, ws[1]]), (TILE, 1))
    y = ttnn.empty(s[:-1] + [ws[1]], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb(index, pages, dtype):
        size = _FP32_TILE_BYTES if dtype == ttnn.float32 else page
        return ttnn.CBDescriptor(
            total_size=pages * size,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)],
        )

    cbs = [
        cb(0, 2 * rmax * (1 + extra), ttnn.bfloat16),
        cb(1, w_bufs * nc, ttnn.bfloat16),
        cb(2, ln, ttnn.bfloat16),
        cb(3, ln * rmax, ttnn.bfloat16),
        cb(_OUT_CB, rmax * nc, ttnn.float32),
    ] + ([cb(5, 1, ttnn.bfloat16)] if b_rows is not None else [])
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        reader_rt[c.x][c.y] = [x.buffer_address(), w.buffer_address(), masks.buffer_address(), start, count] + (
            [(x_lo if extra else x).buffer_address(), b_rows.buffer_address()]
            if b_rows is not None
            else ([x_lo.buffer_address()] if extra else [])
        )
        compute_rt[c.x][c.y] = [count]
        writer_rt[c.x][c.y] = [y.buffer_address(), start, count]
    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_MM_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(x).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w).get_compile_time_args()
            + ttnn.TensorAccessorArgs(masks).get_compile_time_args()
            + [kt, nt, nc, lanes, extra]
            + ttnn.TensorAccessorArgs(x_lo if extra else x).get_compile_time_args()
            + [int(b_rows is not None)]
            + ttnn.TensorAccessorArgs(b_rows if b_rows is not None else x).get_compile_time_args(),
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_MM_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[kt, nt, nc, sbw, rmax, lanes, extra, int(b_rows is not None)],
            runtime_args=compute_rt,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_MM_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(y).get_compile_time_args() + [nt, nc],
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op(
        [x, w, masks, y] + ([x_lo] if extra else []) + ([b_rows] if b_rows is not None else []),
        ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs),
    )
    if b_rows is not None:
        ttnn.deallocate(b_rows)
    return y


_P2_READER = f"{_DIR}/plain_mm2d_reader.cpp"
_P2_COMPUTE = f"{_DIR}/plain_mm2d_compute.cpp"
_P2_WRITER = f"{_DIR}/plain_mm2d_writer.cpp"


def plain_linear_2d(x, w, fidelity=ttnn.MathFidelity.HiFi4, out=None, row_base=0, rows=None, k_base=0, full_k=False):
    """float32 x @ w for a bf16 interleaved tile input [..., M, K] and bf16 weight [K, N]: masked_lane_linear's kernel
    with one all-ones lane, its work split over BOTH the row tiles and the column tiles so a short input (the traced
    denoiser's 16 row tiles) still fills the grid -- each core reads only its column range of the weight, not all of
    it. None for a shape it does not take. The one-lane mask (_col_masks(device, 1)) must exist before the call.
    out / row_base / rows / k_base: x's rows row_base .. + rows times w's rows k_base .. + K (tiles) into those rows of
    out -- one batch entry of a batched product."""
    s, ws = list(x.shape), list(w.shape)
    if k_base or rows is not None:  # (a batch entry: w is [B * K, N], x's K is the entry's; N padded to tiles)
        ws = [s[-1], list(w.padded_shape)[-1]]
    if len(s) < 2 or len(ws) != 2 or s[-1] != ws[0] or s[-2] % TILE or s[-1] % TILE or ws[1] % TILE:
        return None
    if x.dtype != ttnn.bfloat16 or w.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or x.is_sharded():
        return None
    if w.layout != ttnn.TILE_LAYOUT or w.is_sharded() or list(x.padded_shape) != s:
        return None
    if rows is None:
        rows = 1
        for d in s[:-1]:
            rows *= d
    mt, kt, nt = rows // TILE, s[-1] // TILE, ws[1] // TILE
    rb, kb0 = row_base // TILE, k_base // TILE
    dev = x.device()
    grid = dev.compute_with_storage_grid_size()
    n_cores = grid.x * grid.y
    xb, wb = rows * s[-1] * 2, ws[0] * ws[1] * 2
    page = _FP32_TILE_BYTES // 2
    kb = 2 if kt % 2 == 0 else 1  # K tiles per reader transfer / matmul block
    if full_k:  # one K block: the whole dot product summed in the float32 DST, no packer L1 accumulation (which
        kb = kt  # rounds the partial sums on WH -- the precise products' PCC floor)
    nbuf = 1 if full_k else 2  # (one K block per chunk: nothing for a second x / w buffer to overlap)
    l1 = 1100 * 1024  # (WH L1 1464 KB: room beside the kernels for these CBs)
    best = None
    for ng in range(1, min(nt, n_cores) + 1):
        ncols = -(-nt // ng)  # (column ranges of ncols tiles, the last one shorter)
        if (ng - 1) * ncols >= nt:
            continue
        rg = min(mt, n_cores // ng)
        rmax = -(-mt // rg)
        # the widest column chunk of this core's range whose x (double), mask, lane, weight (double) and float32 output
        # blocks fit L1 (each further chunk re-reads this core's x rows)
        nc = next(
            (
                d
                for d in range(ncols, 0, -1)
                if (nbuf * rmax * kb + 1 + rmax + nbuf * kb * d) * page + rmax * d * _FP32_TILE_BYTES <= l1
                # (every column group the same chunk count: the x multicast's handshake runs once per chunk)
                and -(-(nt - (ng - 1) * ncols) // d) == -(-ncols // d)
            ),
            0,
        )
        if not nc:
            continue
        # DRAM bytes (the weight once per row group, the input once per column chunk) at ~200 GB/s, against the
        # busiest core's HiFi4 tile products (~64 ns each)
        # (x multicast along a core row when the row group's column groups fit one: x then read once per row group)
        mcast = 1 < ng <= grid.x and rg <= (grid.x // ng) * grid.y
        cost = (rg * wb + (1 if mcast else ng) * -(-ncols // nc) * xb) / 200e9 + rmax * ncols * kt * 64e-9
        if best is None or cost < best[0]:
            best = (cost, rg, ng, nc)
    if best is None:
        return None
    _, rg, ng, nc = best
    ncols = -(-nt // ng)
    per, extra_rows = divmod(mt, rg)
    rmax = per + (1 if extra_rows else 0)
    sbw = 2 if nc % 2 == 0 else 1
    masks = _col_masks(dev, 1)
    y = out if out is not None else ttnn.empty(s[:-1] + [ws[1]], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    # a row group's column groups side by side in one core row, so its first core can multicast the shared x block to
    # the rest -- only where the receivers' physical NoC coordinates are contiguous (no other core in the rectangle)
    per_row = grid.x // ng if ng <= grid.x else 0
    xmc = int(ng > 1 and per_row > 0 and rg <= per_row * grid.y)

    def logical(r, g):
        if xmc:
            return ttnn.CoreCoord((r % per_row) * ng + g, r // per_row)
        i = r * ng + g
        return ttnn.CoreCoord(i % grid.x, i // grid.x)

    mc = {}
    if xmc:
        for r in range(rg):
            c0, c1, cn = logical(r, 0), logical(r, 1), logical(r, ng - 1)
            p0, p1, pn = (dev.worker_core_from_logical_core(c) for c in (c0, c1, cn))
            if p1.y != pn.y or pn.x - p1.x != ng - 2:
                xmc = 0
                break
            mc[r] = [p1.x, p1.y, pn.x, pn.y, ng - 1, p0.x, p0.y]
    work, start = [], rb
    for r in range(rg):
        count = per + (1 if r < extra_rows else 0)
        for g in range(ng):
            work.append((logical(r, g), start, count, g * ncols, min((g + 1) * ncols, nt), r, g))
        start += count
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, *_ in work])

    def cb(index, pages, dtype):
        size = _FP32_TILE_BYTES if dtype == ttnn.float32 else page
        return ttnn.CBDescriptor(
            total_size=pages * size,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)],
        )

    cbs = [
        cb(0, nbuf * rmax * kb, ttnn.bfloat16),
        cb(1, nbuf * kb * nc, ttnn.bfloat16),
        cb(2, 1, ttnn.bfloat16),
        cb(3, rmax, ttnn.bfloat16),
        cb(_OUT_CB, rmax * nc, ttnn.float32),
    ]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count, n0, n1, r, g in work:
        reader_rt[c.x][c.y] = [
            x.buffer_address(),
            w.buffer_address(),
            masks.buffer_address(),
            start,
            count,
            x.buffer_address(),
            x.buffer_address(),
            n0,
            n1,
        ] + ([int(g == 0)] + mc[r] if xmc else [0] * 8) + [kb0]
        compute_rt[c.x][c.y] = [count, n0, n1]
        writer_rt[c.x][c.y] = [y.buffer_address(), start, count, n0, n1]
    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_P2_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(x).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w).get_compile_time_args()
            + ttnn.TensorAccessorArgs(masks).get_compile_time_args()
            + [kt, nt, nc, 1, 0]
            + ttnn.TensorAccessorArgs(x).get_compile_time_args()
            + [0]
            + ttnn.TensorAccessorArgs(x).get_compile_time_args()
            + [kb, xmc],
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_P2_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[kt, nt, nc, sbw, rmax, 1, 0, 0, kb],
            runtime_args=compute_rt,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_P2_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(y).get_compile_time_args() + [nt, nc],
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in (0, 1)]
    ttnn.generic_op([x, w, masks, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
    return y


def kcat_qk_cpp(qcat, kcat_t):
    """float32 qcat [1, M, K] @ kcat_t [1, K, N] (the VAE's K-concatenated limb QK^T, HiFi4) by plain_linear_2d, or
    None for shapes it does not take."""
    sa, sb = list(qcat.shape), list(kcat_t.shape)
    if len(sa) != 3 or len(sb) != 3 or sa[0] != 1 or sb[0] != 1 or sa[2] != sb[1]:
        return None
    a2 = ttnn.view(qcat, (sa[1], sa[2]))
    b2 = ttnn.view(kcat_t, (sb[1], sb[2]))
    y = plain_linear_2d(a2, b2, ttnn.MathFidelity.HiFi4, full_k=True)
    return None if y is None else ttnn.view(y, (1, sa[1], sb[2]))


def qk_cpp(a, b, make_bt, min_n_tiles=64):
    """a @ b^T (float32) for a bf16 [B, M, K], b [B, N, K] with at least min_n_tiles key tiles (make_bt() -> b^T
    [B, K, N]) by plain_linear_2d, one call per batch entry into one output; or None (the caller keeps its path)."""
    sa, sb = list(a.shape), list(b.shape)
    if len(sb) < 2 or -(-sb[-2] // TILE) < min_n_tiles or sa[-1] != sb[-1] or sa[-2] % TILE or sa[-1] % TILE:
        return None
    bt = make_bt()
    lead = sa[:-2]
    st = list(bt.shape)
    if len(sa) == 4 and sa[0] == 1:
        sa, st = sa[1:], st[1:]
    if len(sa) != 3 or len(st) != 3 or sa[0] != st[0] or sa[2] != st[1]:
        return None
    B, M, K = sa
    N = st[2]
    a2 = ttnn.view(a, (B * M, K))
    b2 = ttnn.view(bt, (B * K, N))
    y = ttnn.empty((B * M, N), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=a.device())
    for bi in range(B):
        r = plain_linear_2d(a2, b2, ttnn.MathFidelity.HiFi3, out=y, row_base=bi * M, rows=M, k_base=bi * K)
        if r is None:
            ttnn.deallocate(y)
            return None
    return ttnn.view(y, tuple(lead) + (M, N))


_MM2_READER = f"{_DIR}/masked_mm2_reader.cpp"
_MM2_WRITER = f"{_DIR}/masked_mm2_writer.cpp"


def masked_lane_linear2(x, w, w2, fidelity=ttnn.MathFidelity.HiFi3, lanes=8):
    """(masked_lane_linear(x, w), masked_lane_linear(x, w2)) in ONE pass for two bf16 weights [K, N], [K, N2] sharing
    the input: x is read and masked into its lanes once per column chunk of both, not of each. None for shapes the
    single-weight kernel does not take."""
    s, ws, ws2 = list(x.shape), list(w.shape), list(w2.shape)
    if len(ws2) != 2 or ws2[0] != ws[0] or ws2[1] % TILE or w2.dtype != ttnn.bfloat16 or w2.is_sharded():
        return None
    if len(s) < 2 or len(ws) != 2 or s[-1] != ws[0] or s[-2] % TILE or s[-1] % TILE or ws[1] % TILE:
        return None
    if x.dtype != ttnn.bfloat16 or w.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or x.is_sharded():
        return None
    if w.layout != ttnn.TILE_LAYOUT or w.is_sharded() or list(x.padded_shape) != s:
        return None
    rows = 1
    for d in s[:-1]:
        rows *= d
    mt, kt, nt1 = rows // TILE, s[-1] // TILE, ws[1] // TILE
    nt = nt1 + ws2[1] // TILE
    dev = x.device()
    work = _cores(dev.compute_with_storage_grid_size(), mt)
    rmax = max(c for _, _, c in work)
    page = _FP32_TILE_BYTES // 2
    fixed = (2 * rmax + lanes + lanes * rmax) * page  # x (double), masks, lanes
    nc = next(
        (
            d
            for d in range(nt, 0, -1)
            if nt % d == 0 and fixed + d * (rmax * _FP32_TILE_BYTES + 2 * page) <= _MM_L1_BYTES
        ),
        0,
    )
    w_bufs = 2
    # a single-buffered weight row when it cuts the column chunks: each chunk re-masks every x tile into its lanes
    nc1 = next(
        (d for d in range(nt, 0, -1) if nt % d == 0 and fixed + d * (rmax * _FP32_TILE_BYTES + page) <= _MM_L1_BYTES),
        0,
    )
    if nc and nc1 and nt // nc1 < nt // nc:
        nc, w_bufs = nc1, 1
    if not nc:
        return None
    sbw = 2 if nc % 2 == 0 else 1  # (2-row subblocks: 2 x sbw <= the 4 float32 DST tiles)
    masks = _col_masks(dev, lanes)
    y = ttnn.empty(s[:-1] + [ws[1]], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    y2 = ttnn.empty(s[:-1] + [ws2[1]], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb(index, pages, dtype):
        size = _FP32_TILE_BYTES if dtype == ttnn.float32 else page
        return ttnn.CBDescriptor(
            total_size=pages * size,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)],
        )

    cbs = [
        cb(0, 2 * rmax, ttnn.bfloat16),
        cb(1, w_bufs * nc, ttnn.bfloat16),
        cb(2, lanes, ttnn.bfloat16),
        cb(3, lanes * rmax, ttnn.bfloat16),
        cb(_OUT_CB, rmax * nc, ttnn.float32),
    ]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        reader_rt[c.x][c.y] = [
            x.buffer_address(),
            w.buffer_address(),
            masks.buffer_address(),
            start,
            count,
            w2.buffer_address(),
        ]
        compute_rt[c.x][c.y] = [count]
        writer_rt[c.x][c.y] = [y.buffer_address(), start, count, y2.buffer_address()]
    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_MM2_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(x).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w).get_compile_time_args()
            + ttnn.TensorAccessorArgs(masks).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w2).get_compile_time_args()
            + [kt, nt, nc, nt1, lanes],
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_MM_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[kt, nt, nc, sbw, rmax, lanes, 0, 0],
            runtime_args=compute_rt,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_MM2_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(y).get_compile_time_args()
            + [nt, nc, nt1]
            + ttnn.TensorAccessorArgs(y2).get_compile_time_args(),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([x, w, masks, w2, y, y2], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return y, y2


_BMM_M_READER = f"{_DIR}/masked_bmm_reader.cpp"
_BMM_M_COMPUTE = f"{_DIR}/masked_bmm_compute.cpp"
_BMM_M_WRITER = f"{_DIR}/masked_bmm_writer.cpp"


def masked_lane_bmm(a, b, b_rep=1, fidelity=ttnn.MathFidelity.HiFi4, lanes=8):
    """sum_r lane_r(a) @ b in float32 for a batched bf16 a [E, 1, M, K] and b [E / b_rep, 1, K, N] (entry e of a
    against b's entry e // b_rep; M, K, N tile-aligned): the 8 exact a-side lane products and their sum in ONE pass,
    each core masking its a tiles into their lanes in L1 and reading each b entry once per a row. None for a shape it
    does not take."""
    sa, sb = list(a.shape), list(b.shape)
    if len(sa) != 4 or len(sb) != 4 or sa[1] != 1 or sb[1] != 1 or sa[0] != sb[0] * b_rep or sa[3] != sb[2]:
        return None
    if sa[2] % TILE or sa[3] % TILE or sb[3] % TILE or list(a.padded_shape) != sa or list(b.padded_shape) != sb:
        return None
    for t in (a, b):
        if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded():
            return None
    mte, kt, nt = sa[2] // TILE, sa[3] // TILE, sb[3] // TILE
    rows = sa[0] * mte
    dev = a.device()
    work = _cores(dev.compute_with_storage_grid_size(), rows)
    sbw = 4 if nt % 4 == 0 else (2 if nt % 2 == 0 else 1)
    masks = _col_masks(dev, lanes)
    y = ttnn.empty([sa[0], 1, sa[2], sb[3]], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    page = _FP32_TILE_BYTES // 2

    def cb(index, pages, dtype):
        size = _FP32_TILE_BYTES if dtype == ttnn.float32 else page
        return ttnn.CBDescriptor(
            total_size=pages * size,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)],
        )

    cbs = [
        cb(0, 2, ttnn.bfloat16),
        cb(1, 2 * nt, ttnn.bfloat16),
        cb(2, lanes, ttnn.bfloat16),
        cb(3, lanes, ttnn.bfloat16),
        cb(_OUT_CB, nt, ttnn.float32),
    ]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        reader_rt[c.x][c.y] = [a.buffer_address(), b.buffer_address(), masks.buffer_address(), start, count]
        compute_rt[c.x][c.y] = [count]
        writer_rt[c.x][c.y] = [y.buffer_address(), start, count]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_BMM_M_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(a).get_compile_time_args()
            + ttnn.TensorAccessorArgs(b).get_compile_time_args()
            + ttnn.TensorAccessorArgs(masks).get_compile_time_args()
            + [kt, nt, mte, b_rep, lanes],
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_BMM_M_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[kt, nt, sbw, lanes],
            runtime_args=compute_rt,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_BMM_M_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(y).get_compile_time_args() + [nt],
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([a, b, masks, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return y


_WL_READER = f"{_DIR}/weight_lanes_reader.cpp"
_WL_COMPUTE = f"{_DIR}/weight_lanes_compute.cpp"
_EIGHT_OUT_WRITER = f"{_DIR}/eight_out_writer.cpp"
_ROW_MASKS = {}


def _row_masks(device):
    """The 8 row-lane mask tiles ([8 x 32, 32] bf16; tile r keeps the rows i % 8 == r), built once per device
    with ttnn.Tensor (no host op inside an observed forward)."""
    if id(device) not in _ROW_MASKS:
        vals = [1.0 if i % 8 == r else 0.0 for r in range(8) for i in range(TILE) for _ in range(TILE)]
        m = ttnn.Tensor(vals, [8 * TILE, TILE], ttnn.float32, ttnn.TILE_LAYOUT, device)
        _ROW_MASKS[id(device)] = ttnn.typecast(m, ttnn.bfloat16)
    return _ROW_MASKS[id(device)]


def weight_lanes(w):
    """The 8 exact-lane copies of a bf16 weight [K, N] (copy r keeps the K rows k % 8 == r, the strided lanes of
    models/demos/qwen_image_edit_text_encoder/_stubs/attention.py) in one pass that reads w once; or None for a
    weight it does not take."""
    s = list(w.shape)
    if len(s) != 2 or s[0] % TILE or s[1] % TILE:
        return None
    if w.dtype != ttnn.bfloat16 or w.layout != ttnn.TILE_LAYOUT or w.is_sharded():
        return None
    masks = _row_masks(w.device())
    n_tiles = (s[0] // TILE) * (s[1] // TILE)
    outs = [ttnn.empty_like(w) for _ in range(8)]
    grid = w.device().compute_with_storage_grid_size()
    work = _cores(grid, n_tiles)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    page = _FP32_TILE_BYTES // 2

    def cb(index, pages):
        return ttnn.CBDescriptor(
            total_size=pages * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.bfloat16, page_size=page)],
        )

    cbs = [cb(0, 2), cb(1, 8)] + [cb(_OUT_CB + r, 2) for r in range(8)]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        reader_rt[c.x][c.y] = [w.buffer_address(), masks.buffer_address(), count, start]
        compute_rt[c.x][c.y] = [count]
        writer_rt[c.x][c.y] = [t.buffer_address() for t in outs] + [count, start]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True
    )
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_WL_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(w).get_compile_time_args()
            + ttnn.TensorAccessorArgs(masks).get_compile_time_args(),
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WL_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[],
            runtime_args=compute_rt,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_EIGHT_OUT_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[a for t in outs for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()],
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([w, masks] + outs, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return outs


def split_limbs(x, limbs=2, memory_config=None):
    """split_bf16's `limbs` (2 or 3) bf16 limbs of an interleaved float32 tile tensor in one pass -- hi = bf16(x),
    then the bf16 of each remainder -- with the same SFPU typecast / subtract; or None for a tensor it does
    not take."""
    if limbs not in (2, 3):
        return None
    if x.dtype != ttnn.float32 or x.layout != ttnn.TILE_LAYOUT or x.is_sharded() or len(x.shape) < 2:
        return None
    ps = list(x.padded_shape)
    pages = 1
    for d in ps[:-2]:
        pages *= d
    pages *= (ps[-2] // TILE) * (ps[-1] // TILE)
    outs = [
        ttnn.empty(
            list(x.shape),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=x.device(),
            memory_config=x.memory_config() if memory_config is None else memory_config,
        )
        for _ in range(limbs)
    ]
    ttnn.generic_op([x] + outs, _program([x], outs, pages, compute=_SPLIT_COMPUTE, compute_args=[limbs]))
    return tuple(outs)


_KCAT_WRITER = f"{_DIR}/kcat_writer.cpp"


def kcat_split(x, mode):
    """ttnn.concat([hi, hi], -1) (mode "hh") or ttnn.concat([hi, lo], -1) (mode "hl") of split_limbs(x, 2) in one pass:
    the same SFPU split, its two limbs written side by side into one bf16 [.., M, 2D] tensor (x's memory config, as
    the concat puts it). x float32 interleaved tiles, D tile-aligned. None for a tensor it does not take."""
    if mode not in ("hh", "hl"):
        return None
    if x.dtype != ttnn.float32 or x.layout != ttnn.TILE_LAYOUT or x.is_sharded() or len(x.shape) < 2:
        return None
    ps, sx = list(x.padded_shape), list(x.shape)
    if sx[-1] % TILE or ps[-1] != sx[-1]:
        return None
    ct = ps[-1] // TILE
    pages = 1
    for d in ps[:-2]:
        pages *= d
    pages *= (ps[-2] // TILE) * ct
    out = ttnn.empty(
        sx[:-1] + [2 * sx[-1]],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=x.device(),
        memory_config=x.memory_config(),
    )
    grid = x.device().compute_with_storage_grid_size()
    work = _cores(grid, pages)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    page_bf16 = _FP32_TILE_BYTES // 2
    cbs = [
        ttnn.CBDescriptor(
            total_size=2 * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )
    ] + [
        ttnn.CBDescriptor(
            total_size=2 * page_bf16,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=k, data_format=ttnn.bfloat16, page_size=page_bf16)],
        )
        for k in (_OUT_CB, _OUT_CB + 1)
    ]
    reader_cta = []
    for t in [x] * len(_IN_CBS):
        reader_cta.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    reader_cta.append(1)
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    addr = x.buffer_address()
    for c, start, count in work:
        rd[c.x][c.y] = [addr, 0, 0, 0, 0] + [count, start] + [0] * 10 + [0, 0, 0]
        cp[c.x][c.y] = [count]
        wr[c.x][c.y] = [out.buffer_address(), count, start]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    for cb in _IN_CBS:
        unpack[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=reader_cta,
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_SPLIT_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[2],
            runtime_args=cp,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_KCAT_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[ct, 0 if mode == "hh" else 1] + ttnn.TensorAccessorArgs(out).get_compile_time_args(),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([x, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


_ROUND_COMPUTE = f"{_DIR}/round_bf16_compute.cpp"


def round_bf16(x):
    """typecast(typecast(x, bf16), float32) of an interleaved float32 tile tensor in one pass (the same SFPU
    rounding, the rounded value packed straight back as float32), over its padded tiles -- so a row count off a tile
    boundary (the VAE convs' halo-padded rows) is taken too; or None for a tensor it does not take."""
    if x.dtype != ttnn.float32 or x.layout != ttnn.TILE_LAYOUT or x.is_sharded() or len(x.shape) < 2:
        return None
    ps = list(x.padded_shape)
    pages = 1
    for d in ps[:-2]:
        pages *= d
    pages *= (ps[-2] // TILE) * (ps[-1] // TILE)
    y = ttnn.empty(list(x.shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=x.device(),
                   memory_config=x.memory_config())
    if list(y.padded_shape) != ps:
        ttnn.deallocate(y)
        return None
    ttnn.generic_op([x, y], _program([x], y, pages, compute=_ROUND_COMPUTE))
    return y


_RM_READER = f"{_DIR}/rm_rows_reader.cpp"
_RM_WRITER = f"{_DIR}/rm_rows_writer.cpp"


def round_bf16_rm(x):
    """round_bf16 for an interleaved ROW-MAJOR float32 tensor [..., C], as row-major: blocks of rows packed into
    whole tiles' worth of values for the same SFPU rounding (elementwise: the values' order within a tile is
    irrelevant) and written back as rows -- no tilize / untilize around it. None for a tensor it does not take."""
    import math

    if x.dtype != ttnn.float32 or x.layout != ttnn.ROW_MAJOR_LAYOUT or x.is_sharded() or len(x.shape) < 2:
        return None
    s = list(x.shape)
    if list(x.padded_shape) != s:
        return None
    c = s[-1]
    rows = 1
    for d in s[:-1]:
        rows *= d
    row_bytes = 4 * c
    if row_bytes % 32:
        return None
    rpb = 1024 // math.gcd(c, 1024)  # rows per block: a whole number of 1024-value tiles
    tpb = rpb * c // 1024
    if tpb > 8:
        return None
    y = ttnn.empty(s, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=x.device(),
                   memory_config=x.memory_config())
    blocks = -(-rows // rpb)
    grid = x.device().compute_with_storage_grid_size()
    work = _cores(grid, blocks)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(cc, cc) for cc, _, _ in work])

    def cb(index):
        return ttnn.CBDescriptor(
            total_size=2 * tpb * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for cc, start, count in work:
        rd[cc.x][cc.y] = [x.buffer_address(), start, count, rows]
        cp[cc.x][cc.y] = [count * tpb]
        wr[cc.x][cc.y] = [y.buffer_address(), start, count, rows]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    unpack[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_RM_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(x).get_compile_time_args() + [row_bytes, rpb, tpb],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_ROUND_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[],
            runtime_args=cp,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_RM_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(y).get_compile_time_args() + [row_bytes, rpb, tpb],
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([x, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb(0), cb(16)]))
    return y


_NT_READER = f"{_DIR}/norm_tail_reader.cpp"
_NT_COMPUTE = f"{_DIR}/norm_tail_compute.cpp"


def norm_tail(x, r, s, silu):
    """silu((x * r) * s) (silu optional) in one pass for float32 interleaved tile tensors x [.., M, C], r [.., M, 1]
    (one row factor per row of x, the same leading dims) and s [1, C] (one scale per channel): the same SFPU
    multiplies and silu as the three ttnn passes, so bit-identical. None for operands it does not take."""
    ts = (x, r, s)
    if any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in ts):
        return None
    px, pr, pss = list(x.padded_shape), list(r.padded_shape), list(s.padded_shape)
    if len(px) < 2 or len(pr) != len(px) or pr[:-1] != px[:-1] or pr[-1] != TILE or r.shape[-1] != 1:
        return None
    if pss[-1] != px[-1] or s.shape[-1] != x.shape[-1] or pss[-2] != TILE or s.shape[-2] != 1:
        return None
    for d in pss[:-2]:
        if d != 1:
            return None
    ct = px[-1] // TILE
    rows = 1
    for d in px[:-2]:
        rows *= d
    rows *= px[-2] // TILE
    n_tiles = rows * ct
    y = ttnn.empty(list(x.shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=x.device(),
                   memory_config=x.memory_config())
    grid = x.device().compute_with_storage_grid_size()
    work = _cores(grid, n_tiles)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb(index):
        return ttnn.CBDescriptor(
            total_size=2 * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        rd[c.x][c.y] = [x.buffer_address(), r.buffer_address(), s.buffer_address(), count, start, 0, ct]
        cp[c.x][c.y] = [count, start, ct]
        wr[c.x][c.y] = [y.buffer_address(), count, start]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    for k in (0, 1, 2):
        unpack[k] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_NT_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_NT_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[int(bool(silu))],
            runtime_args=cp,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([x, r, s, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb(0), cb(1), cb(2), cb(16)]))
    return y


def _f32_bits(v):
    import struct

    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


_NM_READER = f"{_DIR}/norm_ms_reader.cpp"
_NM_COMPUTE = f"{_DIR}/norm_ms_compute.cpp"


def norm_ms(x, ms, s, eps):
    """(x * rsqrt(ms + eps)) * s -- the precise RMS norm after its mean square ms [.., M, 1] -- in one pass (the row
    factor formed once per tile row with the SFPU add / rsqrt of ttnn.add / ttnn.rsqrt, then the two multiplies):
    bit-identical, output in DRAM. None for operands it does not take."""
    r = ms
    ts = (x, r, s)
    if any(len(t.shape) < 2 for t in ts):
        return None
    if any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in ts):
        return None
    px, pr, pss = list(x.padded_shape), list(r.padded_shape), list(s.padded_shape)
    if len(px) < 2 or len(pr) != len(px) or pr[:-1] != px[:-1] or pr[-1] != TILE or r.shape[-1] != 1:
        return None
    if pss[-1] != px[-1] or s.shape[-1] != x.shape[-1] or pss[-2] != TILE or s.shape[-2] != 1:
        return None
    for d in pss[:-2]:
        if d != 1:
            return None
    ct = px[-1] // TILE
    rows = 1
    for d in px[:-2]:
        rows *= d
    rows *= px[-2] // TILE
    n_tiles = rows * ct
    y = ttnn.empty(list(x.shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=x.device(),
                   memory_config=ttnn.DRAM_MEMORY_CONFIG)
    grid = x.device().compute_with_storage_grid_size()
    work = _cores(grid, n_tiles)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb(index):
        return ttnn.CBDescriptor(
            total_size=2 * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        rd[c.x][c.y] = [x.buffer_address(), r.buffer_address(), s.buffer_address(), count, start, 0, ct, _f32_bits(eps)]
        cp[c.x][c.y] = [count, start, ct]
        wr[c.x][c.y] = [y.buffer_address(), count, start]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    for k in (0, 1, 2, 3, 4):
        unpack[k] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_NM_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_NM_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[0],
            runtime_args=cp,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([x, r, s, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb(0), cb(1), cb(2), cb(3), cb(4), cb(16)]))
    return y


_RR_READER = f"{_DIR}/rms_rope_reader.cpp"
_RR_COMPUTE = f"{_DIR}/rms_rope_compute.cpp"


def rms_rope(x, r, w, f, eps=None):
    """The denoiser attention's q / k norm tail + rotary embedding in one pass: o = rope((x * r) * w, f) for float32
    interleaved tile tensors x [B, H, S, D], r [B, H, S, 1] (the rsqrt row factor), w [1, 1, 1, D] (the norm weight)
    and f [S, D] (the [cos | sin] half-split table): the same SFPU products, subtract and add as the ttnn spelling,
    so bit-identical. None for operands it does not take. eps given: r is the row's MEAN SQUARE and the kernel forms
    rsqrt(r + eps) once per tile row (the SFPU add / rsqrt of ttnn.add / ttnn.rsqrt) -- two passes fewer."""
    ts = (x, r, w, f)
    if any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in ts):
        return None
    px, pr, pw, pf = (list(t.padded_shape) for t in ts)
    if len(px) != 4 or len(pr) != 4 or pr[:-1] != px[:-1] or pr[-1] != TILE or r.shape[-1] != 1:
        return None
    d = px[-1]
    if d % (2 * TILE) or x.shape[-1] != d:
        return None
    if pw[-1] != d or w.shape[-1] != d or w.shape[-2] != 1 or any(v != 1 for v in pw[:-2]):
        return None
    if pf[-1] != d or pf[-2] != px[-2] or any(v != 1 for v in pf[:-2]) or f.shape[-2] != x.shape[-2]:
        return None
    dt = d // TILE
    st = px[-2] // TILE
    from_ms = eps is not None
    eps_bits = _f32_bits(eps) if from_ms else 0
    rows = px[0] * px[1] * st
    y = ttnn.empty(list(x.shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=x.device(),
                   memory_config=x.memory_config())
    grid = x.device().compute_with_storage_grid_size()
    work = _cores(grid, rows)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb(index, pages):
        return ttnn.CBDescriptor(
            total_size=pages * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        rd[c.x][c.y] = [t.buffer_address() for t in ts] + [start, count, st, dt, int(from_ms), eps_bits]
        cp[c.x][c.y] = [count, dt]
        wr[c.x][c.y] = [y.buffer_address(), count * dt, start * dt]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    for k in (0, 1, 2, 3, 5, 6):
        unpack[k] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_RR_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_RR_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[int(from_ms)],
            runtime_args=cp,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    cbs = [cb(0, 2 * dt), cb(1, 2), cb(2, dt), cb(3, 2 * dt), cb(16, 2 * dt)]
    if from_ms:
        cbs += [cb(5, 1), cb(6, 2)]
    ttnn.generic_op([x, r, w, f, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return y


_MOD2_READER = f"{_DIR}/modulate2_reader.cpp"
_MOD2_COMPUTE = f"{_DIR}/modulate2_compute.cpp"


def modulate_raw(xc, r, scale, shift, scale_col=None, shift_col=None, inv_d=None, eps=None):
    """modulate_tail(xc, r * ones, (scale + 1) * ones, shift * ones) from the RAW operands -- r [B, S, 1] (each row's
    1/std), scale / shift [B, 1, D] -- with the broadcasts formed by the reader (binary_ng's fills) and 1 + scale
    added in the kernel: no ones multiplies, no add, no L1 staging copies; bit-identical. None for shapes it does not
    take. inv_d / eps given: r is the row's sum of squared deviations ss and the kernel forms rsqrt(ss * inv_d + eps)
    once per tile row (the SFPU ops of multiply / add / rsqrt) -- three passes fewer."""
    if len(xc.shape) != 3 or not _plain(xc, list(xc.shape)):
        return None
    ts = (xc, r, scale, shift)
    if any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in ts):
        return None
    ps = list(xc.padded_shape)
    b, st, ct = ps[0], ps[1] // TILE, ps[2] // TILE
    if list(r.padded_shape) != [b, ps[1], TILE] or r.shape[-1] != 1:
        return None
    # scale_col / shift_col: scale / shift are the 2-D [B, W] modulation vector itself, read from column scale_col /
    # shift_col (elements; tile-aligned) -- no slice ops
    mode2d = scale_col is not None
    offs, strides = [], []
    for t, col in ((scale, scale_col), (shift, shift_col)):
        if mode2d:
            pt = list(t.padded_shape)
            if col is None or len(t.shape) != 2 or t.shape[0] != b or col % TILE or col + ps[2] > t.shape[1]:
                return None
            if pt[-1] % TILE or t.shape[1] % TILE:
                return None
            offs.append(col // TILE)
            strides.append(pt[-1] // TILE)
        else:
            if list(t.padded_shape) != [b, TILE, ps[2]] or t.shape[-2] != 1:
                return None
            offs.append(0)
            strides.append(ct)
    from_ss = inv_d is not None and eps is not None
    inv_bits, eps_bits = (_f32_bits(inv_d), _f32_bits(eps)) if from_ss else (0, 0)
    n_tiles = b * st * ct
    y = ttnn.empty_like(xc)
    grid = xc.device().compute_with_storage_grid_size()
    work = _cores(grid, n_tiles)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb(index, pages=2):
        return ttnn.CBDescriptor(
            total_size=pages * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )

    cbs = [cb(0), cb(1), cb(2), cb(3), cb(4, 1), cb(_OUT_CB)]
    if from_ss:
        cbs += [cb(5, 1), cb(6, 1), cb(7)]
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    addrs = [t.buffer_address() for t in ts]
    for c, start, count in work:
        rd[c.x][c.y] = addrs + [count, start] + offs + strides + [int(mode2d), int(from_ss), inv_bits, eps_bits]
        cp[c.x][c.y] = [count, start, ct]
        wr[c.x][c.y] = [y.buffer_address(), count, start]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    for k in range(8):
        unpack[k] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    reader_cta = []
    for t in ts:
        reader_cta.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_MOD2_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=reader_cta + [ct, st],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_MOD2_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[int(from_ss)],
            runtime_args=cp,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    io = [xc, r, scale] + ([] if shift is scale else [shift])  # (each tensor once)
    ttnn.generic_op(io + [y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return y


_GR_READER = f"{_DIR}/gated_resid_reader.cpp"
_GR_COMPUTE = f"{_DIR}/gated_resid_compute.cpp"


_GR_INDEX = {}


def _chip_index(dev, order):
    """[1, 32] float32 tile tensor per chip whose element 0 is this chip's slice index under the mesh_partition chain
    over `order`: a replicated [1, n * 32] row (column j = j // 32, built from a Python list -- no torch on the
    forward path) cut by that same chain. Built once per (device, order)."""
    key = (id(dev), tuple(order))
    if key not in _GR_INDEX:
        mshape = tuple(dev.shape)
        n = 1
        for ax in order:
            n *= mshape[ax]
        t = ttnn.Tensor([float(j // TILE) for j in range(n * TILE)], [1, n * TILE], ttnn.float32, ttnn.TILE_LAYOUT, dev)
        for ax in order:
            nxt = ttnn.mesh_partition(t, 1, ax)
            ttnn.deallocate(t)
            t = nxt
        _GR_INDEX[key] = t
    return _GR_INDEX[key]


def gated_resid(y, b_s, mod, g_col, resid, order):
    """ttnn.addcmul(r_s, g_s, ttnn.add(y, b_s)) -- the denoiser's gated residual update on this chip's column slice --
    with r_s / g_s NOT formed: the residual resid [B, S, D] (replicated) and the gate (columns [g_col, g_col + D) of
    the 2-D modulation vector mod [B, W]) are read in place at this chip's column offset, the one the mesh_partition
    chain over the mesh axes `order` takes. One program on every chip (SPMD): the reader takes the chip's slice index
    from a per-chip index tensor. y [B, S, C] float32, b_s the [1, C] float32 bias slice. Bit-identical; None for
    shapes it does not take (nothing consumed)."""
    if len(y.shape) != 3 or not _plain(y, list(y.shape)) or not _plain(resid, list(resid.shape)):
        return None
    if any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in (b_s, mod)):
        return None
    ps, pr = list(y.padded_shape), list(resid.padded_shape)
    B, C, D = ps[0], ps[2], pr[2]
    if pr[:2] != ps[:2] or list(resid.shape)[:2] != list(y.shape)[:2] or C % TILE or D % TILE or ps[1] % TILE:
        return None
    bsh = list(b_s.shape)
    if list(y.shape)[2] != C or bsh[-1] != C or any(d != 1 for d in bsh[:-1]):
        return None
    if len(mod.shape) != 2 or mod.shape[0] != list(y.shape)[0] or g_col % TILE or g_col + D > mod.shape[1]:
        return None
    if list(mod.padded_shape)[-1] % TILE:
        return None
    dev = y.device()
    mshape = tuple(dev.shape)
    n = 1
    for ax in order:
        n *= mshape[ax]
    if n * C != D:
        return None
    ct, st = C // TILE, ps[1] // TILE
    if ct > 48:  # (two Ct-page broadcast CBs must fit L1 next to the streams)
        return None
    idx_t = _chip_index(dev, order)
    n_tiles = B * st * ct
    # (in the residual's buffer type, as addcmul(r_s, ..) puts it: the gather after it inherits it -- the residual
    # stream stays where the gathers' L1 levers keep it)
    out = ttnn.empty(
        list(y.shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=resid.memory_config()
    )
    grid = dev.compute_with_storage_grid_size()
    work = _cores(grid, n_tiles)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    cbs = [
        ttnn.CBDescriptor(
            total_size=(ct if k in (1, 2) else 2) * _FP32_TILE_BYTES,  # (bias / gate: Ct row tiles each)
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=k, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )
        for k in (0, 1, 2, 3, _OUT_CB)
    ]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    for k in range(4):
        unpack[k] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    ins = (y, b_s, mod, resid, idx_t)
    reader_cta = []
    for t in ins:
        reader_cta.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    reader_cta.append(ct)
    addrs = [t.buffer_address() for t in ins]
    g_bstride = list(mod.padded_shape)[-1] // TILE
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        rd[c.x][c.y] = addrs + [count, start, g_col // TILE, g_bstride, D // TILE, st]
        cp[c.x][c.y] = [count, start, st]
        wr[c.x][c.y] = [out.buffer_address(), count, start]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_GR_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=reader_cta,
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_GR_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[ct],
            runtime_args=cp,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(out).get_compile_time_args(),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([y, b_s, mod, resid, idx_t, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


_PT_READER = f"{_DIR}/pv_tail_reader.cpp"
_PT_COMPUTE = f"{_DIR}/pv_tail_compute.cpp"


def pv_tail(hl, lo, sm):
    """ttnn.divide(ttnn.add(ttnn.add(hl[.., :D], hl[.., D:]), lo), sm) in one pass with hl's halves read in place (no
    slices): hl [.., M, 2D], lo [.., M, D], sm [.., M, 1] float32 interleaved tiles. binary_ng's SFPU add / div in
    ttnn's order, sm's column broadcast filled as binary_ng's reader does: bit-identical. The output in hl's memory
    config (where the slices -- and the adds / divide after them -- put it). None for shapes it does not take."""
    ts = (hl, lo, sm)
    if any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in ts):
        return None
    ph, pl, ps = list(hl.padded_shape), list(lo.padded_shape), list(sm.padded_shape)
    sh, sl, ss = list(hl.shape), list(lo.shape), list(sm.shape)
    if len(ph) < 2 or not (len(ph) == len(pl) == len(ps)) or ph[:-1] != pl[:-1] or ph[:-1] != ps[:-1]:
        return None
    if sh[:-1] != sl[:-1] or sh[:-1] != ss[:-1] or ss[-1] != 1 or ps[-1] != TILE:
        return None
    d = sl[-1]
    if d % TILE or sh[-1] != 2 * d or pl[-1] != d or ph[-1] != 2 * d or ph[-2] % TILE:
        return None
    ct = d // TILE
    rows = 1
    for v in ph[:-1]:
        rows *= v
    n_tiles = rows // TILE * ct
    dev = hl.device()
    out = ttnn.empty(sl, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=hl.memory_config())
    grid = dev.compute_with_storage_grid_size()
    work = _cores(grid, n_tiles)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    cbs = [
        ttnn.CBDescriptor(
            total_size=2 * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=k, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )
        for k in (0, 1, 2, 3, _OUT_CB)
    ]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    for k in range(4):
        unpack[k] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    reader_cta = []
    for t in ts:
        reader_cta.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    reader_cta.append(ct)
    addrs = [t.buffer_address() for t in ts]
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        rd[c.x][c.y] = addrs + [count, start]
        cp[c.x][c.y] = [count]
        wr[c.x][c.y] = [out.buffer_address(), count, start]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_PT_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=reader_cta,
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_PT_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[],
            runtime_args=cp,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(out).get_compile_time_args(),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([hl, lo, sm, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


_MSQ_READER = f"{_DIR}/mean_sq_reader.cpp"
_MSQ_COMPUTE = f"{_DIR}/mean_sq_compute.cpp"


def mean_sq(x):
    """ttnn.mean(ttnn.multiply(x, x), dim=-1, keepdim=True) of a float32 interleaved tile tensor x [.., M, D] in one
    pass, bit-identical to ttnn's accurate fp32 SFPU mean (fp32 DEST): the same SFPU multiply, column-order add fold,
    row sfpu_reduce and 1/D post-multiply; logical pad rows zeroed as ttnn.mean's FillPad does. Output [.., M, 1] in
    x's memory config. None for a tensor it does not take."""
    if x.dtype != ttnn.float32 or x.layout != ttnn.TILE_LAYOUT or x.is_sharded() or len(x.shape) < 2:
        return None
    ps, sx = list(x.padded_shape), list(x.shape)
    if sx[-1] % TILE or ps[-1] != sx[-1] or ps[-2] % TILE:
        return None
    ct, mt = ps[-1] // TILE, ps[-2] // TILE
    rows = mt
    for d in ps[:-2]:
        rows *= d
    inv_d_bits = _f32_bits(1.0 / sx[-1])
    dev = x.device()
    out = ttnn.empty(sx[:-1] + [1], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=x.memory_config())
    grid = dev.compute_with_storage_grid_size()
    work = _cores(grid, rows)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    cbs = [
        ttnn.CBDescriptor(
            total_size=2 * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=k, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )
        for k in (0, _OUT_CB)
    ]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    unpack[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        rd[c.x][c.y] = [x.buffer_address(), count, start]
        cp[c.x][c.y] = [count]
        wr[c.x][c.y] = [out.buffer_address(), count, start]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_MSQ_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(x).get_compile_time_args() + [ct, mt, sx[-2] % TILE],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_MSQ_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[ct, inv_d_bits],
            runtime_args=cp,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(out).get_compile_time_args(),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([x, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


_RMAX_READER = f"{_DIR}/row_max_reader.cpp"
_RMAX_COMPUTE = f"{_DIR}/row_max_compute.cpp"
_RMAX_WRITER = f"{_DIR}/row_max_writer.cpp"


def row_max(s):
    """ttnn.max(s, dim=-1, keepdim=True) of a float32 interleaved tile tensor s [.., M, N] in one pass: the implicit
    padding read as -inf (ttnn.max's FillPad, not a separate op), binary_max fold + sfpu row max (ttnn's accurate
    fp32 SFPU max; exact). Output [.., M, 1] in s's memory config. None for a tensor it does not take."""
    if s.dtype != ttnn.float32 or s.layout != ttnn.TILE_LAYOUT or s.is_sharded() or len(s.shape) < 2:
        return None
    ps, ss = list(s.padded_shape), list(s.shape)
    if ps[-1] % TILE or ps[-2] % TILE or ps[-1] // TILE > 48:
        return None
    ct, mt = ps[-1] // TILE, ps[-2] // TILE
    rows = mt
    for d in ps[:-2]:
        rows *= d
    dev = s.device()
    out = ttnn.empty(ss[:-1] + [1], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=s.memory_config())
    grid = dev.compute_with_storage_grid_size()
    work = _cores(grid, rows)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    cbs = [
        ttnn.CBDescriptor(
            total_size=(2 * ct if k == 0 else 2) * _FP32_TILE_BYTES,  # (two whole tile rows of s in flight)
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=k, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )
        for k in (0, _OUT_CB)
    ]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    unpack[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        rd[c.x][c.y] = [s.buffer_address(), count, start]
        cp[c.x][c.y] = [count]
        wr[c.x][c.y] = [out.buffer_address(), count, start]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_RMAX_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(s).get_compile_time_args() + [ct, mt, ss[-2] % TILE, ss[-1] % TILE],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_RMAX_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[ct],
            runtime_args=cp,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_RMAX_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[mt, ss[-2] % TILE] + ttnn.TensorAccessorArgs(out).get_compile_time_args(),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([s, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


_ROW_CONCAT = f"{_DIR}/row_concat2.cpp"  # (the NoC-assembled splice; row_concat.cpp: the L1 word-copy one)


def row_concat(a, b):
    """ttnn.concat([a, b], dim=-2) for float32 interleaved tile tensors a [.., La, D], b [.., Lb, D] (same leading
    dims) whose join La is off a tile boundary -- where ttnn untilizes, concatenates and re-tilizes -- as one
    data-movement pass that splices the rows tile by tile (padding rows 0.0, as ttnn's re-tilize writes). Exact.
    None for operands it does not take (an aligned join: ttnn concatenates tiles directly)."""
    ts = (a, b)
    if any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in ts):
        return None
    sa, sb = list(a.shape), list(b.shape)
    pa, pb = list(a.padded_shape), list(b.padded_shape)
    if len(sa) < 2 or len(sa) != len(sb) or sa[:-2] != sb[:-2] or sa[-1] != sb[-1] or sa[-1] % TILE:
        return None
    if pa[:-2] != sa[:-2] or pb[:-2] != sb[:-2] or pa[-1] != sa[-1] or pb[-1] != sb[-1]:
        return None
    la, lb, d = sa[-2], sb[-2], sa[-1]
    if la % TILE == 0:
        return None
    e = 1
    for x in sa[:-2]:
        e *= x
    y = ttnn.empty(sa[:-2] + [la + lb, d], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=a.device(),
                   memory_config=a.memory_config())
    lyt = list(y.padded_shape)[-2] // TILE
    dt = d // TILE
    n_tiles = e * lyt * dt
    grid = a.device().compute_with_storage_grid_size()
    work = _cores(grid, n_tiles)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    cbs = [
        ttnn.CBDescriptor(
            total_size=4 * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )
    ]
    rd = ttnn.RuntimeArgs()
    for c, start, count in work:
        rd[c.x][c.y] = [a.buffer_address(), b.buffer_address(), y.buffer_address(), start, count, la, lb,
                        pa[-2] // TILE, pb[-2] // TILE, lyt, dt]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_ROW_CONCAT,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[x for t in (a, b, y) for x in ttnn.TensorAccessorArgs(t).get_compile_time_args()],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        )
    ]
    ttnn.generic_op([a, b, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return y


_RT_READER = f"{_DIR}/rope_rot_reader.cpp"
_RT_COMPUTE = f"{_DIR}/rope_rot_compute.cpp"


def rope_rot(x, cos, sin):
    """add(multiply(x, cos), multiply(rotate_half(x), sin)) (rotate_half = cat(-x2, x1)) in one pass for float32
    interleaved tile tensors x [B, H, S, D] and cos / sin [1, 1, S, D] (D a multiple of 64): the same SFPU ops in
    the same order, so bit-identical. None for operands it does not take."""
    ts = (x, cos, sin)
    if any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in ts):
        return None
    px, pc, pn = (list(t.padded_shape) for t in ts)
    if len(px) != 4 or pc != pn or len(pc) != 4 or pc[:2] != [1, 1] or pc[2:] != px[2:]:
        return None
    if list(cos.shape) != list(sin.shape) or list(cos.shape)[2:] != list(x.shape)[2:]:
        return None
    d = px[-1]
    if d % (2 * TILE) or x.shape[-1] != d:
        return None
    dt, st = d // TILE, px[-2] // TILE
    rows = px[0] * px[1] * st
    y = ttnn.empty(list(x.shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=x.device(),
                   memory_config=ttnn.DRAM_MEMORY_CONFIG)
    grid = x.device().compute_with_storage_grid_size()
    work = _cores(grid, rows)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb(index, pages):
        return ttnn.CBDescriptor(
            total_size=pages * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        rd[c.x][c.y] = [t.buffer_address() for t in ts] + [start, count, st, dt]
        cp[c.x][c.y] = [count, dt]
        wr[c.x][c.y] = [y.buffer_address(), count * dt, start * dt]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    for k in (0, 1, 2):
        unpack[k] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_RT_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_RT_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[],
            runtime_args=cp,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    cbs = [cb(0, 2 * dt), cb(1, 2 * dt), cb(2, 2 * dt), cb(16, 2 * dt)]
    ttnn.generic_op([x, cos, sin, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return y


_RP_READER = f"{_DIR}/rope_pad_reader.cpp"
_RP_COMPUTE = f"{_DIR}/rope_pad_compute.cpp"


def rope_pad(x, cos, sin, d):
    """add(multiply(x, cos), multiply(rotate_half_padded(x, d), sin)) in one pass for float32 interleaved tile tensors
    x [B, H, S, Dp] (each head's d columns zero-padded to Dp) and cos / sin [1, 1, S, Dp]: the rotation built in L1
    by the reader (8-column runs, the negation a sign flip), then the same SFPU products and add -- bit-identical.
    None for operands it does not take (d / 2 must be a multiple of 8)."""
    ts = (x, cos, sin)
    if any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in ts):
        return None
    px, pc, pn = (list(t.padded_shape) for t in ts)
    if len(px) != 4 or pc != pn or len(pc) != 4 or pc[:2] != [1, 1] or pc[2:] != px[2:]:
        return None
    if list(cos.shape) != list(sin.shape) or list(cos.shape)[2:] != list(x.shape)[2:]:
        return None
    dp = px[-1]
    if dp % TILE or x.shape[-1] != dp or d > dp or d % 16:
        return None
    dt, st = dp // TILE, px[-2] // TILE
    rows = px[0] * px[1] * st
    y = ttnn.empty(list(x.shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=x.device(),
                   memory_config=ttnn.DRAM_MEMORY_CONFIG)
    grid = x.device().compute_with_storage_grid_size()
    work = _cores(grid, rows)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb(index, pages):
        return ttnn.CBDescriptor(
            total_size=pages * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        rd[c.x][c.y] = [t.buffer_address() for t in ts] + [start, count, st, dt, d]
        cp[c.x][c.y] = [count, dt]
        wr[c.x][c.y] = [y.buffer_address(), count * dt, start * dt]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    for k in (0, 1, 2, 3):
        unpack[k] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_RP_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_RP_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[],
            runtime_args=cp,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    cbs = [cb(0, 2 * dt), cb(1, 2 * dt), cb(2, 2 * dt), cb(3, 2 * dt), cb(16, 2)]
    ttnn.generic_op([x, cos, sin, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return y


_SW_READER = f"{_DIR}/small_w_mm_reader.cpp"
_SW_COMPUTE = f"{_DIR}/small_w_mm_compute.cpp"
_SW_MAX_W_TILES = 96  # the whole weight in each core's L1: 96 bf16 tiles (192 KB) beside the row and output blocks


def _rows_mm(a, w, rows, kt, nt, rows_per_entry, w_entry_pages, transpose_b, fidelity, w_rep=1):
    """y [rows * 32, nt * 32] float32 = each tile row of a (kt tiles, bf16) @ its entry's weight block (bf16) in w:
    the tile rows split over the whole grid, each entry's block read into L1 once per core."""
    chunk = max(d for d in range(1, 9) if nt % d == 0)  # output tiles per DST pass (8 float32 tiles, full sync)
    y = ttnn.empty((rows * TILE, nt * TILE), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=a.device())
    grid = a.device().compute_with_storage_grid_size()
    work = _cores(grid, rows)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    bf_page = _FP32_TILE_BYTES // 2
    w_blocks = 2 if 2 * kt * nt <= _SW_MAX_W_TILES else 1  # the next entry's block loads during this one's rows

    def cb(index, pages, dtype, page):
        return ttnn.CBDescriptor(
            total_size=pages * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )

    cbs = [
        cb(0, 2 * kt, ttnn.bfloat16, bf_page),
        cb(1, w_blocks * kt * nt, ttnn.bfloat16, bf_page),
        cb(_OUT_CB, 2 * chunk, ttnn.float32, _FP32_TILE_BYTES),
    ]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        reader_rt[c.x][c.y] = [a.buffer_address(), w.buffer_address(), start, count]
        compute_rt[c.x][c.y] = [start, count]
        writer_rt[c.x][c.y] = [y.buffer_address(), count * nt, start * nt]
    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True, dst_full_sync_en=True)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_SW_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(a).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w).get_compile_time_args()
            + [kt, nt, rows_per_entry, w_entry_pages, w_rep],
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_SW_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[kt, nt, chunk, rows_per_entry, int(transpose_b)],
            runtime_args=compute_rt,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([a, w, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return y


def _plain_bf16(*ts):
    return all(t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT and not t.is_sharded() for t in ts)


def small_weight_linear(p, w, fidelity=ttnn.MathFidelity.HiFi4):
    """p [..., M, K] bf16 @ w [K, N] bf16 -> float32 [..., M, N] for a SMALL weight (the VAE's 1x1 conv shortcuts,
    192 -> 384): every core reads the whole weight into L1 once and streams its own tile rows of p, each row's K
    reduction in the float32 DST (k ascending) -- the M tile rows split over the whole grid, where the stock 2D
    config spreads the narrow N over 6 of the 8 grid columns. None for a product it does not take."""
    s, ws = list(p.shape), list(w.shape)
    if len(ws) != 2 or len(s) < 2 or s[-1] != ws[0] or s[-1] % TILE or ws[1] % TILE or s[-2] % TILE:
        return None
    kt, nt = ws[0] // TILE, ws[1] // TILE
    if kt * nt > _SW_MAX_W_TILES or not _plain_bf16(p, w):
        return None
    rows = 1
    for d in s[:-1]:
        rows *= d
    rt = rows // TILE
    y = _rows_mm(p, w, rt, kt, nt, rt, 0, False, fidelity)
    return ttnn.view(y, s[:-1] + [ws[1]])


def batched_matmul(a, b, transpose_b=False, b_rep=1):
    """a [..., M, K] @ b [..., K, N] (b [..., N, K] when transpose_b), bf16 -> float32, one weight block per batch
    entry (the LM's per-head attention products: 112 entries of 96 x 128 @ 128 x 192 / 96 x 192 @ 192 x 128). The
    tile rows of all entries split over the whole grid; each core reads an entry's block into L1 once. None for a
    product it does not take."""
    sa, sb = list(a.shape), list(b.shape)
    kb, n = (sb[-1], sb[-2]) if transpose_b else (sb[-2], sb[-1])
    if len(sa) < 3 or len(sb) != len(sa) or sa[-1] != kb or any(d % TILE for d in (sa[-2], sa[-1], n)):
        return None
    ea, eb = 1, 1
    for d in sa[:-2]:
        ea *= d
    for d in sb[:-2]:
        eb *= d
    if ea != eb * b_rep or (b_rep == 1 and sa[:-2] != sb[:-2]):  # b_rep: each b entry serves b_rep a entries
        return None
    if list(a.padded_shape)[-2] != sa[-2] or list(b.padded_shape)[-2] != sb[-2] or not _plain_bf16(a, b):
        return None
    kt, nt, mt = sa[-1] // TILE, n // TILE, sa[-2] // TILE
    if kt * nt > _SW_MAX_W_TILES:
        return None
    entries = 1
    for d in sa[:-2]:
        entries *= d
    y = _rows_mm(a, b, entries * mt, kt, nt, mt, kt * nt, transpose_b, ttnn.MathFidelity.HiFi4, w_rep=b_rep)
    return ttnn.view(y, sa[:-1] + [n])


_HS_READER = f"{_DIR}/head_split_reader.cpp"


def head_split(qkv, heads, memory_config=None, parts=3, merge=False):
    """nlp_create_qkv_heads(qkv, num_heads=heads, num_kv_heads=heads, transpose_k_heads=False) for a float32 tile
    tensor qkv [N, 1, S, 3 * heads * D] -> (q, k, v) [N, heads, S, D], as tile copies (each output tile read from
    its qkv page, the three written by the three-output writer). parts=1: one projection x [N, S, heads * D] (or
    [N, 1, S, heads * D]) -> [N, heads, S, D], the reshape + permute of a head split (a ragged S runs over the padded
    tiles: the padding rows' values are never read). merge=True (parts=1): the inverse, x [N, heads, S, D] ->
    [N, S, heads * D]. None for a tensor it does not take."""
    s = list(qkv.padded_shape)
    logical = list(qkv.shape)
    if parts == 1 and not merge and len(s) == 3:
        s, logical = [s[0], 1, s[1], s[2]], [logical[0], 1, logical[1], logical[2]]
    if qkv.dtype != ttnn.float32 or qkv.layout != ttnn.TILE_LAYOUT or qkv.is_sharded() or len(s) != 4:
        return None
    if merge:
        if parts != 1 or logical[-1] != s[-1] or s[-1] % TILE:
            return None
        n, heads_in, sq, d = s
        if heads_in != heads:
            return None
        out_shape = [n, logical[2], heads * d]
    else:
        if s[1] != 1 or logical[-1] != s[-1] or s[3] % (parts * heads * TILE):
            return None
        n, sq, d = s[0], s[2], s[3] // (parts * heads)
        out_shape = [n, heads, logical[2], d]
    dt, st = d // TILE, sq // TILE
    mc = memory_config or qkv.memory_config()
    ys = [
        ttnn.empty(out_shape, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=qkv.device(), memory_config=mc)
        for _ in range(parts)
    ]
    pages = n * heads * st * dt
    grid = qkv.device().compute_with_storage_grid_size()
    work = _cores(grid, pages)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    cbs = [
        ttnn.CBDescriptor(
            total_size=2 * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=_OUT_CB + k, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )
        for k in range(parts)
    ]
    rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        rd[c.x][c.y] = [qkv.buffer_address(), start, count]
        wr[c.x][c.y] = (
            [ys[0].buffer_address(), count, start] if parts == 1 else [t.buffer_address() for t in ys] + [count, start]
        )
    writer_cta = (
        [_OUT_CB] + ttnn.TensorAccessorArgs(ys[0]).get_compile_time_args()
        if parts == 1
        else [3] + [a for t in ys for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    )
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_HS_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(qkv).get_compile_time_args() + [heads, dt, st, parts, int(merge)],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER if parts == 1 else _TWO_OUT_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=writer_cta,
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([qkv] + ys, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return tuple(ys) if parts == 3 else ys[0]


_RG_READER = f"{_DIR}/row_gather_reader.cpp"
_RG_WRITER = f"{_DIR}/row_gather_writer.cpp"


def row_gather(x, perm):
    """y [..., j, :] = x [..., perm[j], :] for j < len(perm) within every leading entry of a float32 tile tensor
    (the rows past len(perm) are left unset: the caller drops them) -- an exact row permutation, each row moved as
    its two 64-byte face rows straight between tiles. None for a tensor it does not take."""
    s = list(x.padded_shape)
    if x.dtype != ttnn.float32 or x.layout != ttnn.TILE_LAYOUT or x.is_sharded() or len(s) < 2:
        return None
    if s[-2] % TILE or s[-1] % TILE or len(perm) > s[-2]:
        return None
    entries = 1
    for d in s[:-2]:
        entries *= d
    mt, nt = s[-2] // TILE, s[-1] // TILE
    y = ttnn.empty_like(x)
    grid = x.device().compute_with_storage_grid_size()
    work = _cores(grid, entries * nt)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    cbs = [
        ttnn.CBDescriptor(
            total_size=2 * mt * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )
    ]
    rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    perm = [int(p) for p in perm]
    for c, start, count in work:
        rd[c.x][c.y] = [x.buffer_address(), start, count] + perm
        wr[c.x][c.y] = [y.buffer_address(), start, count]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_RG_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(x).get_compile_time_args() + [mt, nt, len(perm)],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_RG_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(y).get_compile_time_args() + [mt, nt],
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([x, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return y


_KR_READER = f"{_DIR}/chunk_copy_reader.cpp"
_KR_WRITER = f"{_DIR}/k_repeat_writer.cpp"
_KR_CHUNK = 8


def repeat_k(x, reps):
    """y [..., M, reps * K] = [x | x | ... | x] (reps copies side by side) for an interleaved bf16 tile tensor
    [..., M, K] (K tile-aligned), from one read of x; None for a tensor it does not take."""
    s = list(x.shape)
    ps = list(x.padded_shape)
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or x.is_sharded() or len(s) < 2 or s[-1] % TILE:
        return None
    kt = ps[-1] // TILE
    pages = 1
    for d in ps[:-2]:
        pages *= d
    pages *= (ps[-2] // TILE) * kt
    y = ttnn.empty(
        s[:-1] + [reps * s[-1]],
        dtype=x.dtype,
        layout=ttnn.TILE_LAYOUT,
        device=x.device(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    grid = x.device().compute_with_storage_grid_size()
    work = _cores(grid, pages)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    page = _FP32_TILE_BYTES // 2
    cbs = [
        ttnn.CBDescriptor(
            total_size=2 * _KR_CHUNK * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=x.dtype, page_size=page)],
        )
    ]
    rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        rd[c.x][c.y] = [x.buffer_address(), start, count]
        wr[c.x][c.y] = [y.buffer_address(), start, count]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_KR_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(x).get_compile_time_args() + [_KR_CHUNK],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_KR_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(y).get_compile_time_args() + [_KR_CHUNK, kt, reps],
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([x, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return y


_RS_READER = f"{_DIR}/row_sumsq_reader.cpp"
_RS_COMPUTE = f"{_DIR}/row_sumsq_compute.cpp"


def row_sumsq(t):
    """sum(t * t, dim=-1, keepdim=True) in float32 for an interleaved bf16 or float32 tile tensor [..., M, K] (K
    tile-aligned), from one read of t (each square in t's dtype, row-reduced into a float32 running sum); None for a
    tensor it does not take."""
    s = list(t.shape)
    ps = list(t.padded_shape)
    if t.dtype not in (ttnn.bfloat16, ttnn.float32) or t.layout != ttnn.TILE_LAYOUT or t.is_sharded():
        return None
    if len(s) < 2 or s[-1] % TILE:
        return None
    kt = ps[-1] // TILE
    rows = 1
    for d in ps[:-2]:
        rows *= d
    rows *= ps[-2] // TILE
    y = ttnn.empty(
        s[:-1] + [1],
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=t.device(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    grid = t.device().compute_with_storage_grid_size()
    work = _cores(grid, rows)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb(index, dtype, pages):
        page = _FP32_TILE_BYTES if dtype == ttnn.float32 else _FP32_TILE_BYTES // 2
        return ttnn.CBDescriptor(
            total_size=pages * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )

    cbs = [
        cb(0, t.dtype, 2),
        cb(1, ttnn.bfloat16, 1),
        cb(2, t.dtype, 2),
        cb(3, ttnn.float32, 2),
        cb(_OUT_CB, ttnn.float32, 2),
    ]
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, start, count in work:
        rd[c.x][c.y] = [t.buffer_address(), start, count]
        cp[c.x][c.y] = [count]
        wr[c.x][c.y] = [y.buffer_address(), count, start]
    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    unpack[3] = ttnn.UnpackToDestMode.UnpackToDestFp32  # the running sum reloads exactly
    if t.dtype == ttnn.float32:
        unpack[0] = ttnn.UnpackToDestMode.UnpackToDestFp32  # a float32 input squared from its exact value
    compute_cfg.unpack_to_dest_mode = unpack
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_RS_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(t).get_compile_time_args() + [kt],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_RS_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[kt],
            runtime_args=cp,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([t, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return y


_MOD_READER = f"{_DIR}/modulate_reader.cpp"
_MOD_COMPUTE = f"{_DIR}/modulate_compute.cpp"


def modulate_tail(xc, r, s, h):
    """((xc * r) * s) + h for a centred float32 tile tensor xc [B, S, D], with r [B, S, 32] (each row's 1/std across a
    tile), s and h [B, 32, D] (each sample's (1 + scale) / shift down a tile): the modulated LayerNorm's three
    broadcast passes in one, bit-identical. Consumes nothing (the caller frees). None for shapes it does not take."""
    if len(xc.shape) != 3 or not _plain(xc, list(xc.shape)):
        return None
    ps = list(xc.padded_shape)
    b, st, ct = ps[0], ps[1] // TILE, ps[2] // TILE
    if list(r.padded_shape) != [b, ps[1], TILE] or list(s.padded_shape) != [b, TILE, ps[2]]:
        return None
    if list(h.padded_shape) != [b, TILE, ps[2]] or any(t.dtype != ttnn.float32 for t in (r, s, h)):
        return None
    n_tiles = b * st * ct
    # r, s and h are re-read for every output tile (r once per tile column, s and h once per tile row): staged in L1
    # (< 1 MB together), three of the four reads per tile leave DRAM
    staged = [
        ttnn.to_memory_config(t, ttnn.L1_MEMORY_CONFIG)
        for t in (r, s, h)
        if t.memory_config().buffer_type == ttnn.BufferType.DRAM
    ]
    if len(staged) == 3:
        r, s, h = staged
    else:  # not expected (the caller's operands are DRAM): leave them as they are
        for t in staged:
            ttnn.deallocate(t)
        staged = []
    y = ttnn.empty_like(xc)
    grid = xc.device().compute_with_storage_grid_size()
    work = _cores(grid, n_tiles)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])

    def cb(index):
        return ttnn.CBDescriptor(
            total_size=2 * _FP32_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=_FP32_TILE_BYTES)
            ],
        )

    cbs = [cb(0), cb(1), cb(2), cb(3), cb(_OUT_CB)]
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    addrs = [t.buffer_address() for t in (xc, r, s, h)]
    for c, start, count in work:
        rd[c.x][c.y] = addrs + [count, start]
        cp[c.x][c.y] = [count]
        wr[c.x][c.y] = [y.buffer_address(), count, start]
    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    for k in range(4):
        unpack[k] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack
    reader_cta = []
    for t in (xc, r, s, h):
        reader_cta.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_MOD_READER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=reader_cta + [ct, st],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=_MOD_COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[],
            runtime_args=cp,
            config=compute_cfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[_OUT_CB] + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    ttnn.generic_op([xc, r, s, h, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    for t in staged:
        ttnn.deallocate(t)
    return y
