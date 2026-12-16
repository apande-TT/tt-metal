# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The transformer's all_to_all (the TP reduce's exchange, _ccl.A2A_FN) as a C++ fabric kernel (ttnn.generic_op).

y [1, B, R, W] TILE on each device of a linear cluster axis of n devices -> [n, B, R / n, W]: block d of
device e is source device d's rows e * R / n .. (e + 1) * R / n of every item. Per item that row block is T
contiguous pages, so block-local page u = b * T + t of source device d (its page b * n * T + e * T + t) lands at
output page d * B * T + u of device e.

On a ring fabric (FABRIC_1D_RING) each block goes the shorter way round the axis, which halves the busiest link's
load against a line. Per device: one core per fabric link (kernels/sender_a2a_fabric.cpp + reader_a2a_fabric.cpp) holds that link's
forward and backward connections and unicasts its share (u = link mod L) of block e to every other device e; the
rest of the grid copies the device's own block (kernels/copy_a2a_local.cpp); a ready / done handshake through two
global semaphores on that same core of every device keeps the writes inside the destination's run of this op.
"""
from __future__ import annotations

import os

import ttnn

_KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
LINKS = 4  # fabric links per direction along the cluster axis
N_HDR = 8  # pages in flight per sender before a flush
RING_PAGES = 64  # L1 page ring between a link core's DRAM reader and its fabric sender
READ_BATCH = 8  # pages the reader issues per barrier
COPY_BATCH = 8  # pages per read / write round of the own-block copy
_SEMS = {}


def _sems(device, cores):
    key = id(device)
    if key not in _SEMS:
        _SEMS[key] = [ttnn.create_global_semaphore(device, cores, 0, ttnn.BufferType.L1_SMALL) for _ in range(2)]
    return [ttnn.get_global_semaphore_address(s) for s in _SEMS[key]]


def _dests(me, n, f, ring):
    """The chips device `me` sends to over its forward (f = 1) or backward (f = 0) connection, nearest first: on a ring
    the ones that way round is shorter (the antipode by parity: forward from even chips), on a line all that way."""
    if not ring:
        return list(range(me + 1, n)) if f else list(range(me - 1, -1, -1))
    out = []
    for k in range(1, n // 2 + 1):
        if k < n - k or me % 2 == (0 if f else 1):
            out.append((me + k) % n if f else (me - k) % n)
    return out


def _hops(a, b, n, f):
    """Hops from chip a to chip b going forward (f = 1) or backward."""
    return (b - a) % n if f else (a - b) % n


def fabric_all_to_all(y4, n, cluster_axis):
    """y4 [1, B, R, W] TILE interleaved -> [n, B, R / n, W] (see module doc); None when the shape does not fit."""
    shape = [int(v) for v in y4.shape]
    if (
        len(shape) != 4
        or shape[0] != 1
        or shape[2] % (32 * n)
        or shape[3] % 32
        or y4.layout != ttnn.TILE_LAYOUT
        or y4.is_sharded()
        or [int(v) for v in y4.padded_shape] != shape
    ):
        return None
    device = y4.device()
    rows, cols = (int(v) for v in tuple(device.shape))
    if (rows if cluster_axis == 0 else cols) != n:
        return None
    page = 4096 if y4.dtype == ttnn.float32 else 2048
    if y4.dtype not in (ttnn.float32, ttnn.bfloat16) or page > ttnn.get_tt_fabric_max_payload_size_bytes():
        return None
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([n, shape[1], shape[2] // n, shape[3]]), y4.dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    T = (shape[2] // n // 32) * (shape[3] // 32)  # pages of one item's row block
    B = shape[1]
    L = LINKS
    # core (link, f) per fabric link and direction: f = 1 the forward connection (toward higher axis index), row 0;
    # f = 0 the backward one, row 1
    link_cores = {(l, f): ttnn.CoreCoord(l, 1 - f) for l in range(L) for f in (1, 0)}
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(L - 1, 1))])
    partner = {k: device.worker_core_from_logical_core(link_cores[(k[0], 1 - k[1])]) for k in link_cores}
    ready_sem, done_sem = _sems(device, cores)
    hdr_size = 128
    cb_pages = RING_PAGES
    src_ct = list(ttnn.TensorAccessorArgs(y4).get_compile_time_args())
    dst_ct = [N_HDR, cb_pages, hdr_size] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

    # the device's own block (B * T pages) split over every other core of the grid
    grid = device.compute_with_storage_grid_size()
    full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    copy_cores = full.subtract(cores)
    copy_list = ttnn.corerange_to_cores(copy_cores, row_wise=True)
    per, extra = divmod(B * T, len(copy_list))
    copy_split, u = [], 0
    for i, c in enumerate(copy_list):
        k = per + (1 if i < extra else 0)
        copy_split.append((c, u, u + k))
        u += k
    cp_ct = [COPY_BATCH] + src_ct + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

    ring = n > 2 and ttnn.get_fabric_config() == ttnn.FabricConfig.FABRIC_1D_RING

    def coord(k, other):
        return ttnn.MeshCoordinate(k, other) if cluster_axis == 0 else ttnn.MeshCoordinate(other, k)

    mesh_prog = ttnn.MeshProgramDescriptor()
    for other in range(cols if cluster_axis == 0 else rows):
        for me in range(n):
            rd_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for (l, f), c in link_cores.items():
                # this core's destinations nearest first (e, hops, f) and the chips that send to this one over its
                # partner, (hops, f) on this core's own route back to them
                dests = [v for e in _dests(me, n, f, ring) for v in (e, _hops(me, e, n, f), f)]
                inbound = [v for s_ in range(n) if me in _dests(s_, n, 1 - f, ring) for v in (_hops(me, s_, n, f), f)]
                common = [page, T, me, l, L, B * T, n * T, len(dests) // 3] + dests
                rd_rt[c.x][c.y] = [y4.buffer_address()] + common
                p_ = partner[(l, f)]
                wr_rt[c.x][c.y] = (
                    [out.buffer_address()] + common + [len(inbound) // 2] + inbound + [ready_sem, done_sem, p_.x, p_.y]
                )
            cp_rt = ttnn.RuntimeArgs()
            for c, u0, u1 in copy_split:
                cp_rt[c.x][c.y] = [y4.buffer_address(), out.buffer_address(), page, T, n * T, B * T, me, u0, u1]
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KERNELS, "copy_a2a_local.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=copy_cores,
                    compile_time_args=cp_ct,
                    runtime_args=cp_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KERNELS, "reader_a2a_fabric.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=cores,
                    compile_time_args=[READ_BATCH, cb_pages] + src_ct,
                    runtime_args=rd_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KERNELS, "sender_a2a_fabric.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=cores,
                    compile_time_args=dst_ct,
                    runtime_args=wr_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ]
            cbs = [
                ttnn.CBDescriptor(
                    total_size=cb_pages * page,
                    core_ranges=cores,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=y4.dtype, page_size=page)],
                ),
                ttnn.CBDescriptor(
                    total_size=COPY_BATCH * page,
                    core_ranges=copy_cores,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=y4.dtype, page_size=page)],
                ),
                ttnn.CBDescriptor(
                    total_size=(N_HDR + 1) * hdr_size,
                    core_ranges=cores,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(
                            buffer_index=1, data_format=ttnn.uint32, page_size=(N_HDR + 1) * hdr_size
                        )
                    ],
                ),
            ]
            prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
            src_id = device.get_fabric_node_id(coord(me, other))
            for (l, f), c in link_cores.items():
                # FabricConnectionManager layout: has_forward, [forward args], has_backward, [backward args]
                nb = (me + 1 if f else me - 1) % n if ring else (me + 1 if f else me - 1)
                conn = [0]
                if 0 <= nb < n and _dests(me, n, f, ring) + [s_ for s_ in range(n) if me in _dests(s_, n, 1 - f, ring)]:
                    nb_id = device.get_fabric_node_id(coord(nb, other))
                    conn = [1] + list(ttnn.setup_fabric_connection(src_id, nb_id, l, prog, c))
                prog.kernels[2].runtime_args[c.x][c.y].extend(conn + [0] if f else [0] + conn)
            mesh_prog[ttnn.MeshCoordinateRange(coord(me, other), coord(me, other))] = prog
    return ttnn.generic_op([y4, out], mesh_prog)


def ring_reduce_scatter(y4, n, cluster_axis, dim=2, mem=None):
    """y4 [1, B, R, W] float32 TILE partials -> this device's float32 sum of rows k * R / n .. (k + 1) * R / n
    ([1, B, R / n, W]) as one ring reduce_scatter (each link carries (n - 1) / 2n of the tensor instead of the
    all_to_all's multi-hop blocks); None when the shape or fabric does not fit. The partials are summed in ring
    order rather than source order, so the result is not bit-identical to the all_to_all + block sum.
    dim: the dim scattered over the devices (2: rows, 3: features); mem: the output's memory config (None: DRAM)."""
    shape = [int(v) for v in y4.shape]
    if len(shape) != 4 or shape[0] != 1 or dim not in (2, 3) or y4.dtype != ttnn.float32 or y4.is_sharded():
        return None
    if shape[dim] % (32 * n):
        return None
    if ttnn.get_fabric_config() != ttnn.FabricConfig.FABRIC_1D_RING:
        return None
    cfg = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    return ttnn.reduce_scatter(
        y4,
        dim=dim,
        cluster_axis=cluster_axis,
        num_links=LINKS,
        topology=ttnn.Topology.Ring,
        memory_config=mem if mem is not None else ttnn.DRAM_MEMORY_CONFIG,
        compute_kernel_config=cfg,
    )
