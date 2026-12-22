# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A precise linear's two limb products hi @ w + lo @ w as one C++ Metalium program (ttnn.generic_op).

The transformer's limb linears run one stock matmul per limb (each streaming the weight, each writing a float32
product) and then add the products. kernels/limb_linear.cpp keeps each work unit's rows of BOTH limbs (full K)
resident in L1 and multiplies every K chunk of the weight by both limbs, each into its own float32 DEST tiles, then
adds the two with the SFPU float32 add: the weight is streamed once for both limbs, the products' K reductions are
the stock matmul's fp32 sums, and one float32 result is written. The weight reaches the compute cores by multicast from a sender core outside the
compute rectangle (kernels/sender_limb_linear.cpp), read from DRAM once per round of work units; a wide output
(K < N) splits its columns over the grid columns, one sender per grid column streaming that column's slice.
Plugged into the transformer's _precise.linear as its LIMB_LINEAR_FN.
"""
from __future__ import annotations

import math
import os

import ttnn

_KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
_TILE = 32
# float32 DEST tiles per output block (fp32 accumulation, half-sync DEST)
_DEST_TILES = 4
# L1 bytes per core for the resident rows of both limbs (460 KB: K up to 3680, the text encoder's 3584)
_ROWS_L1_BYTES = 460 * 1024
# a row count whose work units split evenly over only part of the grid (e.g. 256 row tiles: 4 of 7 grid rows) runs on
# every compute row instead, the last round's surplus cores computing a padding unit that is not written (False: the
# largest evenly dividing rectangle)
PAD_UNITS = False
# weight sender cores per column group (each multicasts every SENDERS-th chunk from its own core, so the weight
# stream's DRAM reads and multicasts run on SENDERS cores in parallel); 1 where a group is one grid column wide
SENDERS = 1
# hi_only without a bias: only the hi product lives in DEST, so an output block takes all the DEST tiles (twice
# the columns: half the DEST sync / pack rounds and weight chunk handshakes; each output tile's products unchanged)
HI_ONLY_WIDE = False
# hi_only: the product as one matmul_block per K tile over the output block (srcA / srcB reuse; kernels/limb_linear.cpp)
HI_ONLY_BLOCK = False
# weight-stationary hi-only calls (HI_ONLY_BLOCK, no bias / heads / GELU, the whole K in one weight chunk, every
# unit's hi rows fit _ROWS_L1_BYTES): the weight streamed once per core instead of once per work unit
WEIGHT_STATIONARY = False
# a bfloat8_b weight is taken (cb 1 holding bf8 tiles) by hi-only calls at this math fidelity -- the
# fidelity the stock bf8 matmul it replaces runs (None: bf8 weights fall back to the stock matmuls)
BF8_W_FIDELITY = None
# a bfloat8_b-weight hi-only call with K < N (the text FF down) splits its columns into this many groups of grid columns,
# each streaming its 1 / BF8_GROUPS of the weight from its own senders (0: one group, the whole weight to every core)
BF8_GROUPS = 0
# those grouped calls weight-stationary when an output block's whole-K weight chunk (three slots) fits this many bytes
BF8_GROUPS_WSTAT_BYTES = 0


def _largest_divisor(n, cap):
    return max(d for d in range(1, min(n, cap) + 1) if n % d == 0)


def fused_limb_linear(
    hi,
    lo,
    w,
    mem,
    wide_groups=True,
    bias_rows=None,
    fidelity=ttnn.MathFidelity.HiFi4,
    long_groups=False,
    chunk_tiles=32,
    heads_out=None,
    full_dest=False,
    senders=None,
    gelu_out=False,
):
    """hi, lo: bf16 TILE [..., M, K] limbs; w: bf16 TILE [K, N]. -> float32 [..., M, N] = hi @ w + lo @ w in `mem`,
    or None when the shapes do not fit the kernel (the caller then runs the stock matmuls). wide_groups=False: a
    wide output (K < N) also runs as one group of whole output rows per core, like a long-K one. bias_rows: float32
    [32, N] (the bias row replicated over a tile's rows), added to the product in the same pass:
    (hi @ w + lo @ w) + b, the separate float32 bias add's order. fidelity: both limbs' products' math fidelity.
    long_groups: a long-K one (or wide_groups=False) whose rows fill only part of the grid splits its columns over
    the column groups that occupy the most cores (one sender each, streaming its slice in parallel); same
    products and sums per output tile. lo None: hi holds both limbs, stacked bf16 [2, ..., M, K] (hi, then lo) or
    paired (typed float32 [..., M, K], each 4 KB page bf16 tile t of hi then of lo, as ln_rows packed writes them).
    chunk_tiles: weight tiles per multicast chunk (each chunk is one sender / receivers handshake).
    heads_out: (q, k, v, row_off) -- head-major float32 [B, H, J, D] tensors and this projection's first joint row: the
    output's [q | k | v] column blocks (N = 3 H D) are written there (rows from row_off) and q is returned. full_dest:
    DEST in full-sync mode (8 float32 tiles): output blocks twice as wide, fewer weight chunks per K pass. senders:
    weight sender cores per column group (None: SENDERS). gelu_out: the output is bf16(gelu_tanh(y)) (the GELU applied
    to the float32 sum in DEST, packed to bf16) instead of float32 y."""
    from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import _precise

    packed = lo is None
    paired = packed and hi.dtype == ttnn.float32
    hi_only = not packed and id(lo) in _precise.ZERO_LO  # lo known zero: hi @ w only (not read, no product)
    if packed:
        lo = hi
    bf8_w = w.dtype == ttnn.bfloat8_b and BF8_W_FIDELITY is not None and hi_only
    if bf8_w:
        fidelity = BF8_W_FIDELITY
    if (w.dtype != ttnn.bfloat16 and not bf8_w) or (not paired and (hi.dtype != ttnn.bfloat16 or lo.dtype != ttnn.bfloat16)):
        return None
    hs, ws = [int(d) for d in hi.padded_shape], [int(d) for d in w.padded_shape]
    if packed and not paired:
        if hs[0] != 2:
            return None
        hs = hs[1:]
    if math.prod(ws[:-2]) != 1 or hs[-1] != ws[-2] or (not packed and [int(d) for d in lo.padded_shape] != hs):
        return None
    if bias_rows is not None and (
        bias_rows.dtype != ttnn.float32 or [int(d) for d in bias_rows.padded_shape] != [_TILE, ws[-1]]
    ):
        return None
    rows, k_t, n_t = math.prod(hs[:-1]) // _TILE, hs[-1] // _TILE, ws[-1] // _TILE
    mb = 1
    if 2 * mb * k_t * 2048 > _ROWS_L1_BYTES:
        return None
    device = hi.device()
    grid = device.compute_with_storage_grid_size()
    cols = grid.x

    # column groups: a wide output (K < N) splits its columns over the grid columns, each grid column taking its
    # own slice of the weight from its own sender, so a core's work (and the weight it is sent) shrinks with N;
    # a long-K one (K >= N) is one group, every core taking whole output rows
    def _rect_rows(gw):
        # compute rectangle: whole grid rows (leaving one row for the senders), each group's units dealt
        # round-robin over its gw x rect_rows cores
        return max((r for r in range(1, grid.y) if (rows // mb) % (r * gw) == 0), default=0)

    dest_tiles = 2 * _DEST_TILES if full_dest else _DEST_TILES
    groups = cols if wide_groups and k_t < n_t and n_t % cols == 0 else 1
    if groups == 1 and bf8_w and BF8_GROUPS and k_t < n_t and cols % BF8_GROUPS == 0 and n_t % BF8_GROUPS == 0:
        groups = BF8_GROUPS
    if long_groups and groups == 1:
        # most compute cores, then groups whose columns are a whole number of full DEST blocks, then most senders
        # (a group of an odd column count runs one-tile blocks: worth it only when it occupies more cores)
        full = dest_tiles // (2 * mb)
        groups = max(
            (g for g in range(1, cols + 1) if cols % g == 0 and n_t % g == 0),
            key=lambda g: (g * _rect_rows(cols // g) * (cols // g), (n_t // g) % full == 0, g),
        )
    gw, n_g = cols // groups, n_t // groups  # grid columns and output column tiles per group
    wide = HI_ONLY_WIDE and hi_only and bias_rows is None
    nb = _largest_divisor(n_g, dest_tiles // ((1 if wide else 2) * mb))  # hi and lo accumulate in their own DEST tiles
    kc = _largest_divisor(k_t, max(1, chunk_tiles // nb))  # chunk_tiles x 2 KB weight chunks (3 slots in cb 1)
    rect_rows = _rect_rows(gw)
    if rect_rows == 0 and PAD_UNITS and bf8_w:  # a row count no rectangle divides (e.g. 47 tiles): padded rounds
        rect_rows = grid.y - 1
    if rect_rows == 0:
        return None
    total_units = rows // mb  # work units (mb row tiles each) of every group
    if PAD_UNITS and -(-total_units // ((grid.y - 1) * gw)) < total_units // (rect_rows * gw):  # fewer rounds
        rect_rows = grid.y - 1
    n_cores = rect_rows * gw  # per group
    units = -(-(rows // mb) // n_cores)  # rounds (the last may be part padding)
    if (
        BF8_GROUPS_WSTAT_BYTES
        and bf8_w
        and groups == BF8_GROUPS
        and WEIGHT_STATIONARY
        and HI_ONLY_BLOCK
        and bias_rows is None
        and heads_out is None
        and not gelu_out
        and units * mb * k_t * 2048 <= _ROWS_L1_BYTES
    ):
        # weight-stationary: the whole K of an output block in one weight chunk (nb narrowed until its three slots fit
        # BF8_GROUPS_WSTAT_BYTES), so the group's weight slice is streamed once, not once per round
        fit = [d for d in range(1, nb + 1) if n_g % d == 0 and 3 * k_t * d * 1088 <= BF8_GROUPS_WSTAT_BYTES]
        if fit:
            nb, kc = max(fit), k_t

    out_shape = list(hi.shape)[1 if packed and not paired else 0 : -1] + [int(w.shape[-1])]
    heads_rt = [0] * 8
    if gelu_out and heads_out is not None:
        return None
    if heads_out is not None:
        q, k, v, row_off = heads_out
        Bq, H, J, D = (int(d) for d in q.padded_shape)
        if len(out_shape) != 3 or int(out_shape[0]) != Bq or 3 * H * D != ws[-1] or D % 32 or J % 32 or row_off % 32:
            return None
        if any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in (q, k, v)):
            return None
        heads_rt = [q.buffer_address(), k.buffer_address(), v.buffer_address(), int(out_shape[1]) // 32, J // 32]
        heads_rt += [row_off // 32, H, D // 32]
        out = q
    else:
        out_dtype = ttnn.bfloat16 if gelu_out else ttnn.float32
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, ttnn.TILE_LAYOUT, device, mem)
    lo_off = rows * k_t if packed and not paired else 0  # lo's first page in the stacked tensor
    lo_byte = 2048 if paired else 0  # lo's byte offset in a paired page
    rect = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cols - 1, rect_rows - 1))
    n_send = senders or SENDERS
    n_send = n_send if gw >= n_send else 1
    # senders[g][s]: group g's sender s, on the row below the compute rectangle
    senders = [[ttnn.CoreCoord(g * gw + s * (gw // n_send), rect_rows) for s in range(n_send)] for g in range(groups)]
    compute_cores = ttnn.CoreRangeSet([rect])
    sender_cores_s = [ttnn.CoreRangeSet([ttnn.CoreRange(sg[s], sg[s]) for sg in senders]) for s in range(n_send)]
    all_cores = ttnn.CoreRangeSet([rect] + [ttnn.CoreRange(c, c) for sg in senders for c in sg])

    def _cb(index, dtype, page, n):
        return ttnn.CBDescriptor(
            total_size=n * page,
            core_ranges=all_cores,  # one layout on every core: the multicast lands at the sender's cb 1 address
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )

    wstat = (
        WEIGHT_STATIONARY
        and HI_ONLY_BLOCK
        and hi_only
        and bias_rows is None
        and heads_out is None
        and not gelu_out
        and kc == k_t
        and units * mb * k_t * 2048 <= _ROWS_L1_BYTES
    )
    cbs = [
        _cb(0, ttnn.bfloat16, 2048, units * mb * k_t if wstat else 2 * mb * k_t),
        _cb(1, ttnn.bfloat8_b, 1088, 3 * kc * nb) if bf8_w else _cb(1, ttnn.bfloat16, 2048, 3 * kc * nb),  # three weight chunk slots (the sender's staging ring)
        _cb(16, ttnn.bfloat16, 2048, 2 * mb * nb) if gelu_out else _cb(16, ttnn.float32, 4096, 2 * mb * nb),
    ]
    if bias_rows is not None:
        cbs.append(_cb(2, ttnn.float32, 4096, 2 * nb))
    # sender 0: 0, 2, 3 per-slot weight credits (receivers -> sender), 1 its delivered-chunk count (sender ->
    # receivers); sender 1: 4, 5, 6 credits, 7 its count
    sem_ids = [(0, 1, 2, 3), (4, 7, 5, 6)][:n_send]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for ids in sem_ids for i in ids]
    rd_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    sd_rt = [ttnn.RuntimeArgs() for _ in range(n_send)]
    for g, sg in enumerate(senders):
        x0 = g * gw
        sender_phys = device.worker_core_from_logical_core(sg[0])
        s1_phys = device.worker_core_from_logical_core(sg[-1])
        for y in range(rect_rows):
            for x in range(x0, x0 + gw):
                first = y * gw + x - x0
                rd_rt[x][y] = [
                    hi.buffer_address(),
                    lo.buffer_address(),
                    first,
                    sender_phys.x,
                    sender_phys.y,
                    lo_off,
                    lo_byte,
                    s1_phys.x,
                    s1_phys.y,
                ]
                wr_rt[x][y] = [
                    out.buffer_address(),
                    first,
                    g * n_g,
                    0 if bias_rows is None else bias_rows.buffer_address(),
                ] + heads_rt
        start = device.worker_core_from_logical_core(ttnn.CoreCoord(x0, 0))
        end = device.worker_core_from_logical_core(ttnn.CoreCoord(x0 + gw - 1, rect_rows - 1))
        for si, sender in enumerate(sg):
            # odd senders multicast on NOC 1, whose rectangle runs from the other corner
            a_, b_ = (end, start) if si % 2 else (start, end)
            sd_rt[si][sender.x][sender.y] = [w.buffer_address(), a_.x, a_.y, b_.x, b_.y, g * n_g]

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = fidelity
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    cfg.dst_full_sync_en = full_dest
    if bias_rows is not None:
        modes = [ttnn.UnpackToDestMode.Default] * 32
        modes[2] = ttnn.UnpackToDestMode.UnpackToDestFp32  # the bias tiles unpacked to DEST as float32
        cfg.unpack_to_dest_mode = modes
    rd_ct = [k_t, n_g, mb, nb, kc, units, n_cores]
    rd_ct += list(ttnn.TensorAccessorArgs(hi).get_compile_time_args())
    rd_ct += list(ttnn.TensorAccessorArgs(lo).get_compile_time_args())
    sd_ct = [k_t, n_t, n_g, nb, kc, 1 if wstat else units, n_cores] + list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    sender_kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "sender_limb_linear.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=sender_cores_s[si],
            compile_time_args=sd_ct + list(sem_ids[si]) + [si, n_send],
            runtime_args=sd_rt[si],
            # even senders on NOC 0, odd ones on NOC 1 (the two weight streams' DRAM reads and multicasts on both NOCs)
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1 if si % 2 else ttnn.NOC.NOC_0
            ),
        )
        for si in range(n_send)
    ]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "reader_limb_linear.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=compute_cores,
            compile_time_args=rd_ct + [0, 1, 2, 3, int(hi_only), total_units, n_send, 4, 7, 5, 6, int(wstat)],
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "writer_limb_linear.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=compute_cores,
            compile_time_args=[n_t, n_g, mb, nb, units, n_cores]
            + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
            + [int(bias_rows is not None)]
            + list(ttnn.TensorAccessorArgs(out if bias_rows is None else bias_rows).get_compile_time_args())
            + [int(heads_out is not None)]
            + [
                a
                for t in (heads_out[:3] if heads_out is not None else (out,) * 3)
                for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()
            ]
            + [total_units, int(wstat)],
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(_KERNELS, "limb_linear.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=compute_cores,
            compile_time_args=[k_t, n_g, mb, nb, kc, units, int(bias_rows is not None), int(hi_only), int(gelu_out), int(HI_ONLY_BLOCK), int(wstat)],
            runtime_args=ttnn.RuntimeArgs(),
            config=cfg,
        ),
    ] + sender_kernels
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    outs = list(heads_out[:3]) if heads_out is not None else [out]
    io = [hi] + ([] if packed else [lo]) + [w] + ([] if bias_rows is None else [bias_rows]) + outs
    y = ttnn.generic_op(io, prog)
    return out if heads_out is not None else y
