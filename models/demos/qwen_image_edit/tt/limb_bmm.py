# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The precise batched matmul of bf16 limbs, y = (ah @ bh + ah @ bl) + al @ bh in float32, as one C++ Metalium
kernel (ttnn.generic_op) on the full core grid (_precise.MATMUL_FN; the attention's P @ V).

_precise.matmul spells it as three ttnn.matmul + two ttnn.add. With A in L1, the products' auto config is
create_simple_matmul_program_config: for these shapes (Mt ~19 above the per-core factor, one N block) the 1-D
in1-multicast config (in0_block_w = 1 for odd Kt), or MatmulMultiCoreProgramConfig (bmm.cpp) when the blocks do
not map onto the grid. Both form each output tile over the full K in the float32 DEST: bmm.cpp directly, the 1-D
factory by reloading its K-block partials through an UnpackToDestFp32 view (exact). kernels/limb_bmm.cpp does
the same full-K matmul_tiles accumulation (HiFi4, float32 DEST) of the three products side by side in DEST and
the two float32 adds with the SFPU add (round to nearest even) binary_ng uses, so y is bit-identical.
RELOAD_TF32 instead mirrors the reuse factory (MatmulMultiCoreReuseProgramConfig, in0_block_w = 1), whose float32
partials reload through SrcA (TF32) after every K tile, for the case the products run on that config.

Work unit = (batch, block of R output tile rows): a's R rows (both limbs) are read once per unit, b's columns
(both limbs) stream past them, double-buffered when L1 allows.
"""
from __future__ import annotations

import math
import os

import ttnn

_KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
_TILE = 32
# True: the three partials are packed (float32) and reloaded through SrcA after every K tile, as the
# MatmulMultiCoreReuseOptimized factory does with in0_block_w = 1 (False: full-K float32 DEST accumulation)
RELOAD_TF32 = False
# output tile rows per work unit (None: the fewest rows per core that fit the CB budget)
ROWS = None
# cb bytes per core
_CB_BUDGET = 300 * 1024
# a long K whose single row block overflows _CB_BUDGET runs with up to this many cb bytes per core instead of
# declining (0: decline; e.g. the LM P @ V at K = 49 tiles, 401 KB, which otherwise falls back to concatenating
# [ah | ah | al] and [bh ; bl ; bh] for one stock matmul)
LONG_K_CB_BUDGET = 0


def _cb_bytes(k_t, rows, b_cols):
    """a's rows (2 limbs), b_cols buffered b columns (2 limbs), [the 3 + 3 reload partials], 2 output tiles."""
    return (2 * k_t * rows + 2 * k_t * b_cols) * 2048 + ((6 if RELOAD_TF32 else 0) + 2) * 4096


def _pick_rows(total_rows, m_t, k_t, cores):
    """(rows per unit, buffered b columns): rows up to the balanced share (the busiest core's row count
    unchanged), as many as fit with double-buffered b columns, else single-buffered; None if nothing fits."""
    share = -(-total_rows // cores)
    cands = [ROWS] if ROWS is not None else range(min(share, m_t), 0, -1)
    for b_cols in (2, 1):
        for rows in cands:
            if _cb_bytes(k_t, rows, b_cols) <= _CB_BUDGET:
                return rows, b_cols
    for b_cols in (2, 1):
        for rows in cands:
            if _cb_bytes(k_t, rows, b_cols) <= LONG_K_CB_BUDGET:
                return rows, b_cols
    return None


def fused_limb_bmm(ah, al, bh, bl, mem, k_tiles=None):
    """ah, al [..., M, K], bh, bl [..., K, N]: bf16 TILE interleaved limbs, same batch dims -> float32
    (ah @ bh + ah @ bl) + al @ bh [..., M, N] in `mem`, or None when the operands do not fit the kernel.
    k_tiles: optional int array [batch, M / 32]: the K tiles output tile row r of batch item bt accumulates, a's K tiles
    past it being exactly zero (e.g. causal-masked probabilities): those products are skipped and not read, the same
    bits (a zero product leaves the float32 DEST accumulator unchanged)."""
    ts = (ah, al, bh, bl)
    if any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in ts):
        return None
    a_s, b_s = [int(v) for v in ah.padded_shape], [int(v) for v in bh.padded_shape]
    if [int(v) for v in al.padded_shape] != a_s or [int(v) for v in bl.padded_shape] != b_s:
        return None
    if len(a_s) < 3 or a_s[:-2] != b_s[:-2] or a_s[-1] != b_s[-2]:
        return None
    m_t, k_t, n_t = a_s[-2] // _TILE, a_s[-1] // _TILE, b_s[-1] // _TILE
    batch = math.prod(a_s[:-2])
    device = ah.device()
    grid = device.compute_with_storage_grid_size()
    pick = _pick_rows(batch * m_t, m_t, k_t, grid.x * grid.y)
    if pick is None:
        return None
    rows, b_cols = pick
    blocks = -(-m_t // rows)
    if k_tiles is not None and (RELOAD_TF32 or tuple(k_tiles.shape) != (batch, m_t)):
        k_tiles = None
    out_shape = list(ah.shape)[:-1] + [int(bh.shape[-1])]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), ttnn.float32, ttnn.TILE_LAYOUT, device, mem)

    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, group1, group2, per1, per2 = ttnn.split_work_to_cores(all_cores, batch * blocks)

    def _cb(index, dtype, page, n):
        return ttnn.CBDescriptor(
            total_size=n * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )

    cbs = [
        _cb(0, ttnn.bfloat16, 2048, 2 * k_t * rows),
        _cb(1, ttnn.bfloat16, 2048, 2 * k_t * b_cols),
        _cb(16, ttnn.float32, 4096, 2),
    ]
    if RELOAD_TF32:
        cbs.append(_cb(2, ttnn.float32, 4096, 6))
    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    addrs = [t.buffer_address() for t in ts]
    start = 0
    for group, per in ((group1, per1), (group2, per2)):
        for r in group.ranges():
            for cx in range(r.start.x, r.end.x + 1):
                for cy in range(r.start.y, r.end.y + 1):
                    kt_args = [0]
                    if k_tiles is not None:  # per unit of this core, its R rows' K tiles (0 past the last row)
                        kt_args = [1]
                        for u in range(start, start + per):
                            bt, r0 = u // blocks, (u % blocks) * rows
                            kt_args += [int(k_tiles[bt, r]) if r < m_t else 0 for r in range(r0, r0 + rows)]
                    rd_rt[cx][cy] = addrs + [start, per] + kt_args
                    wr_rt[cx][cy] = [out.buffer_address(), start, per]
                    cp_rt[cx][cy] = [start, per] + kt_args
                    start += per
    ct = [m_t, k_t, n_t, blocks, rows, int(RELOAD_TF32)]
    # as precise_config: HiFi4, float32 DEST, no packer L1 accumulation; every buffer at its default unpack (the
    # bf16 limbs; the RELOAD_TF32 partials through SrcA like the reuse factory's intermed buffer)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    cfg.unpack_to_dest_mode = [ttnn.UnpackToDestMode.Default] * 32
    acc = []
    for t in ts:
        acc += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "reader_limb_bmm.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct + acc,
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "writer_limb_bmm.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[m_t, n_t, blocks, rows] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "limb_bmm.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=cp_rt,
            config=cfg,
        ),
    ]
    ttnn.generic_op(list(ts) + [out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


# fused_limb_bmm_mcast: b tiles per multicast chunk (both limbs) at most this many
MCAST_CHUNK_TILES = 40
# the compute forms each round's R x Nt output block with matmul_block per K tile (srcA / srcB reused) instead of one
# matmul_tiles per output tile per K tile (False)
MCAST_BLOCK = True
# at most this many rounds per core (the group sender's own outputs wait in cb 16 until its multicasts are done)
_MCAST_MAX_ROUNDS = 4
# fused_limb_bmm_mcast's b sender cores per group (2: chunk i streamed from DRAM and multicast by the group's first core
# for even i, its last core for odd i -- the two senders' DRAM reads and multicasts in parallel)
MCAST_SENDERS = 1
# fused_limb_bmm_mcast's math fidelity (the 1024 attention P @ V: bf16 P x bf16 V)
MCAST_FIDELITY = ttnn.MathFidelity.HiFi4


def _mcast_plan(batch, m_t, n_t, grid):
    """(R, gw, gh, groups, rounds per group) for fused_limb_bmm_mcast, or None. A round = one batch item's b streamed
    once to a gw x gh group, each of its C = gw * gh cores forming R output rows x all n_t columns (R * n_t <= 8, the
    full-sync float32 DEST). Fewest rounds per group first (the compute), then the largest groups (fewest b reads)."""
    R = 8 // n_t if n_t <= 8 else 0
    while R > 1 and m_t % R:
        R -= 1
    if R < 1:
        return None
    units = m_t // R  # row blocks per batch item
    best = None
    for gw in range(1, grid.x + 1):
        for gh in range(1, grid.y + 1):
            c = gw * gh
            if c < 2 or units % c:
                continue
            total = batch * (units // c)
            max_groups = (grid.x // gw) * (grid.y // gh)
            groups = max(g for g in range(1, min(max_groups, total) + 1) if total % g == 0)
            rpg = total // groups
            if rpg > _MCAST_MAX_ROUNDS:
                continue
            key = (rpg, -c)
            if best is None or key < best[0]:
                best = (key, (R, gw, gh, groups, rpg))
    return None if best is None else best[1]


def fused_limb_bmm_mcast(ah, al, bh, bl, mem, a_lo=True, b_lo=True, scale=None, out_rows=None):
    """(ah @ bh + ah @ bl) + al @ bh in float32 [..., M, N] for operands whose K is too long for fused_limb_bmm: one
    C++ program in which every core forms R output rows x all N columns, all three products in one float32 DEST
    accumulator per output tile over the whole K (the sum order of a single accumulator, as fused_limb_bmm's KC
    variant), a's rows streamed from DRAM once in K chunks, and b streamed from DRAM ONCE per group of cores
    sharing a batch item and multicast to all of them (the group's first core sends, loopback), instead of every
    core re-reading all of b. a_lo False: al @ bh is dropped and al never read (ah @ bh + ah @ bl), for an a whose lo
    limb sits under the products' rounding; b_lo False: ah @ bl dropped too, bl never read or multicast. scale: float32
    [..., M, 1] TILE (a row's factor in column 0 of its tile, e.g. a softmax's deferred 1 / den): the output is
    y * scale (the float32 SFPU multiply of ttnn.multiply(y, scale), on y as packed) instead of y. None when the
    operands do not fit it. out_rows: (o, row0) -- the output written in place into rows row0.. of o ([..., Mo, N]
    float32 TILE interleaved, the same leading dims) instead of a tensor of its own; o is returned."""
    ts = (ah, al, bh, bl)
    if any(t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in ts):
        return None
    # a may be bfloat8_b when its lo limb is not read (hi-only a, e.g. a softmax's e written as bfloat8_b)
    a_bf8 = ah.dtype == ttnn.bfloat8_b and al is ah and not a_lo
    if any(t.dtype != ttnn.bfloat16 for t in ((bh, bl) if a_bf8 else ts)):
        return None
    a_page = 1088 if a_bf8 else 2048
    a_s, b_s = [int(v) for v in ah.padded_shape], [int(v) for v in bh.padded_shape]
    if [int(v) for v in al.padded_shape] != a_s or [int(v) for v in bl.padded_shape] != b_s:
        return None
    if len(a_s) < 3 or a_s[:-2] != b_s[:-2] or a_s[-1] != b_s[-2]:
        return None
    m_t, k_t, n_t = a_s[-2] // _TILE, a_s[-1] // _TILE, b_s[-1] // _TILE
    batch = math.prod(a_s[:-2])
    device = ah.device()
    grid = device.compute_with_storage_grid_size()
    plan = _mcast_plan(batch, m_t, n_t, grid)
    if plan is None:
        return None
    R, gw, gh, groups, rpg = plan
    C = gw * gh
    rpb = (m_t // R) // C  # rounds per batch item
    kc = max(d for d in range(1, k_t + 1) if k_t % d == 0 and 2 * d * n_t <= MCAST_CHUNK_TILES) if n_t <= MCAST_CHUNK_TILES // 2 else 0
    if kc == 0:
        return None
    chunk = (2 if b_lo else 1) * kc * n_t  # b tiles per multicast chunk slot (the lo half only with b_lo)
    ns = 2 if MCAST_SENDERS > 1 else 1
    slots = 3 if ns == 1 else 4
    if scale is not None:
        ss = [int(v) for v in scale.padded_shape]
        if scale.dtype != ttnn.float32 or scale.layout != ttnn.TILE_LAYOUT or scale.is_sharded():
            return None
        if ss[:-1] != a_s[:-1] or ss[-1] != _TILE:
            return None
    scale_bytes = 0 if scale is None else (R * n_t + 2 * R) * 4096  # the unscaled round (cb 24), its factors (cb 3)
    if 2 * 2 * R * kc * a_page + 2 * slots * chunk * 2048 + rpg * R * n_t * 4096 + scale_bytes > 900 * 1024:
        return None

    out_shape = list(ah.shape)[:-1] + [int(bh.shape[-1])]
    out_mt, out_row0 = m_t, 0
    if out_rows is not None:
        out, row0 = out_rows
        os_ = [int(v) for v in out.padded_shape]
        if out.dtype != ttnn.float32 or out.layout != ttnn.TILE_LAYOUT or out.is_sharded() or row0 % _TILE:
            return None
        if os_[:-2] != a_s[:-2] or os_[-1] != b_s[-1] or row0 + a_s[-2] > os_[-2]:
            return None
        out_mt, out_row0 = os_[-2] // _TILE, row0 // _TILE
    else:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), ttnn.float32, ttnn.TILE_LAYOUT, device, mem)

    nx = grid.x // gw
    rects = []  # (rect CoreRange, sender CoreCoord) per group
    for g in range(groups):
        x0, y0 = (g % nx) * gw, (g // nx) * gh
        rects.append(ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x0 + gw - 1, y0 + gh - 1)))
    all_cores = ttnn.CoreRangeSet(rects)
    sender_cores = ttnn.CoreRangeSet([ttnn.CoreRange(r.start, r.start) for r in rects])
    others = []  # every core of a group but its sender(s): one range per grid row
    for r in rects:
        for y in range(r.start.y, r.end.y + 1):
            x0 = r.start.x + (1 if y == r.start.y else 0)
            x1 = r.end.x - (1 if ns > 1 and y == r.end.y else 0)
            if x0 <= x1:
                others.append(ttnn.CoreRange(ttnn.CoreCoord(x0, y), ttnn.CoreCoord(x1, y)))
    other_cores = ttnn.CoreRangeSet(others)

    def _cb(index, dtype, page, n):
        return ttnn.CBDescriptor(
            total_size=n * page,
            core_ranges=all_cores,  # one layout on every core: the multicast lands at the sender's cb 1 address
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )

    cbs = [
        _cb(0, ah.dtype, a_page, 2 * 2 * R * kc),  # a chunks, double-buffered
        _cb(1, ttnn.bfloat16, 2048, slots * chunk),  # b chunk slots (multicast destination)
        _cb(2, ttnn.bfloat16, 2048, slots * chunk),  # the senders' staging slots
        _cb(16, ttnn.float32, 4096, rpg * R * n_t),
    ]
    if scale is not None:
        cbs += [_cb(3, ttnn.float32, 4096, 2 * R), _cb(24, ttnn.float32, 4096, R * n_t)]
    # 0..2: per-slot b credits (receivers -> sender); 3: delivered-chunk count; 4: the sender's count staging
    # two senders: 5: slot 3's credits, 6: sender 1's delivered-chunk count
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in range(5 if ns == 1 else 7)]
    s1_ids = [0, 3] if ns == 1 else [5, 6]  # (credit3, receiver1): unused duplicates with one sender
    rd_rt, wr_s, wr_o, wr_s1 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    sender1_cores = []
    for g, rect in enumerate(rects):
        sender_phys = device.worker_core_from_logical_core(rect.start)
        sender1_phys = device.worker_core_from_logical_core(rect.end) if ns > 1 else sender_phys
        if ns > 1:
            sender1_cores.append(ttnn.CoreRange(rect.end, rect.end))
        start = device.worker_core_from_logical_core(rect.start)
        end = device.worker_core_from_logical_core(rect.end)
        for y in range(rect.start.y, rect.end.y + 1):
            for x in range(rect.start.x, rect.end.x + 1):
                ci = (y - rect.start.y) * gw + (x - rect.start.x)
                rd_rt[x][y] = [ah.buffer_address(), al.buffer_address(), g * rpg, ci, sender_phys.x, sender_phys.y] + [
                    1 if a_lo else 0,
                    0 if scale is None else scale.buffer_address(),
                    sender1_phys.x,
                    sender1_phys.y,
                ]
                # NOC 1 (the writer's): the multicast runs from the rectangle's far corner to its near one
                wr = wr_s if ci == 0 else (wr_s1 if ns > 1 and ci == C - 1 else wr_o)
                wr[x][y] = [out.buffer_address(), g * rpg, ci, bh.buffer_address(), bl.buffer_address()] + [
                    end.x,
                    end.y,
                    start.x,
                    start.y,
                    1 if b_lo else 0,
                    out_mt,
                    out_row0,
                ]

    ct = [m_t, k_t, n_t, R, kc, rpg, rpb, C]
    sem_ids = [0, 1, 2, 3, 4]
    rd_ct = ct + list(ttnn.TensorAccessorArgs(ah).get_compile_time_args())
    rd_ct += list(ttnn.TensorAccessorArgs(al).get_compile_time_args()) + sem_ids
    rd_ct += [int(scale is not None)] + list(ttnn.TensorAccessorArgs(ah if scale is None else scale).get_compile_time_args())
    rd_ct += [ns, int(b_lo)] + s1_ids
    acc_w = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    acc_w += list(ttnn.TensorAccessorArgs(bh).get_compile_time_args())
    acc_w += list(ttnn.TensorAccessorArgs(bl).get_compile_time_args())

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = MCAST_FIDELITY
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    cfg.dst_full_sync_en = True
    cfg.unpack_to_dest_mode = [ttnn.UnpackToDestMode.Default] * 32
    if scale is not None:  # the scale pass's float32 operands unpacked to DEST (as binary_ng's float32 multiply)
        modes = list(cfg.unpack_to_dest_mode)
        modes[3] = modes[24] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes

    def _writer(cores, is_sender, wr_rt, sidx=0):
        return ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "writer_limb_bmm_mc.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct + [int(is_sender)] + acc_w + sem_ids + [ns, sidx, int(b_lo)] + s1_ids,
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        )

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "reader_limb_bmm_mc.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_cores,
            compile_time_args=rd_ct,
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        _writer(sender_cores, True, wr_s),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "limb_bmm_mc.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_cores,
            compile_time_args=[k_t, n_t, R, kc, rpg, 1 if a_lo else 0, 1 if b_lo else 0, int(MCAST_BLOCK), int(scale is not None)],
            runtime_args=ttnn.RuntimeArgs(),
            config=cfg,
        ),
    ]
    if others:
        kernels.insert(2, _writer(other_cores, False, wr_o))
    if ns > 1:
        kernels.insert(2, _writer(ttnn.CoreRangeSet(sender1_cores), True, wr_s1, sidx=1))
    ins = list(ts) + ([] if scale is None else [scale])
    ttnn.generic_op(ins + [out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
    return out
