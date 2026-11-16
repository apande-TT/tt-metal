# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The denoiser's K-stacked QK^T (bf16 [B, M, K] @ bf16 [B, N, K]^T -> float32 [B, M, N]) as ONE tt-lang pass.

ttnn runs this product with per_core_N 38 -> out_block_w 19 (prime) -> 1x1 output subblocks and a K split into two
in0 blocks with float32 partials spilled and reloaded. Here each node owns whole (7 x 3)-tile output blocks over the
FULL K (8 tiles): one A row block (7 x 8) held while the node's B^T column blocks (8 x 3) stream past it, every block
product stored once (float32 DST, no partial spill). B^T is the key side transposed once per attention (the query
chunks share it).

`qk_bt(a, bt)` returns a @ bt (bt = b^T, [B, K, N]) or None for a shape it does not take (caller keeps ttnn).
"""

from __future__ import annotations

import re

import ttl
import ttl.ttl_api as _ttl_api

import ttnn

TILE = 32
MB_MAX = 7  # output block rows (tiles): the largest divisor of the per-batch row tiles up to this
NB_MAX = 3  # output block cols (tiles): the largest divisor of the column tiles up to this (one DST acquire each row)
_OPS = {}
_COMPILED = set()


def _current_api(src):
    """ttl 1.1.1 emits the retired mm_block_init(in0, in1, out, transpose, ct, rt, kt) / mm_block_init_short(in0, in1,
    transpose, ct, rt, kt); this tt-metal has matmul_block_init(in0, in1, transpose, ct, rt, kt) (which reconfigures
    nothing). The retired init also re-ran the unpack / math hw configure for its operands; matmul_block_init's own
    state_configure is a no-op without the kernel sentinel, so the float32 operand CBs would be unpacked with the
    formats the preceding bf16 copy left (PCC 0.26): reconfigure the formats explicitly (srcA = in1, srcB = in0)."""
    if "mm_block_init(" in src and '#include "api/compute/reconfig_data_format.h"' not in src:
        src = src.replace('#include "api/compute/matmul.h"', '#include "api/compute/matmul.h"\n#include "api/compute/reconfig_data_format.h"')
    src = re.sub(
        r"\bmm_block_init\(([^,]+),([^,]+),[^,]+,",
        r"reconfig_data_format(\2,\1); matmul_block_init(\1,\2,",
        src,
    )
    src = re.sub(r"\bmm_block_init_short\(", "matmul_block_init(", src)
    # (and the row-max kernel's: unary_bcast_init<T>(icb, ocb) -> unary_bcast_init<T>(icb); reduce_uninit is no template)
    src = re.sub(r"\bunary_bcast_init<([^>]+)>\(([^,()]+(?:\([^()]*\))?),[^;]*\);", r"unary_bcast_init<\1>(\2);", src)
    src = re.sub(r"\breduce_uninit<[^>]*>\(\)", "reduce_uninit()", src)
    # pack_tile_block(dst, cb, n) is retired: n sequential pack_tile calls
    return re.sub(
        r"\bpack_tile_block\((\w+),\s*((?:get_compile_time_arg_val\(\d+\))|\w+),\s*(\w+)\);",
        r"for (uint32_t ptb_ = 0; ptb_ < (uint32_t)(\3); ++ptb_) { pack_tile((\1) + ptb_, \2); }",
        src,
    )


if not getattr(_ttl_api, "_qie_mm_shim", False):
    _orig_to_cpp = _ttl_api.ttkernel_to_cpp_by_name
    _ttl_api.ttkernel_to_cpp_by_name = lambda module, name: _current_api(_orig_to_cpp(module, name))
    _ttl_api._qie_mm_shim = True


class _FidelityTtnn:
    """ttnn as ttl's compile step sees it, with its compute descriptors at FIDELITY (ttl has no fidelity knob and builds
    them at HiFi4): the product at the fidelity of the ttnn op it replaces (QK_STACK_FIDELITY)."""

    def __getattr__(self, name):
        return getattr(ttnn, name)

    @staticmethod
    def ComputeConfigDescriptor(*args, **kwargs):
        d = ttnn.ComputeConfigDescriptor(*args, **kwargs)
        d.math_fidelity = FIDELITY
        return d


FIDELITY = ttnn.MathFidelity.HiFi3


def _call_at_fidelity(op, *args):
    _ttl_api._ensure_ttnn()
    prev = _ttl_api.ttnn
    _ttl_api.ttnn = _FidelityTtnn()
    try:
        return op(*args)
    finally:
        _ttl_api.ttnn = prev


def _make_op(kt, m_per_batch, MB, NB):
    @ttl.operation(grid=(8, 8), fp32_dest_acc_en=True)
    def _qk(a: ttnn.Tensor, bt: ttnn.Tensor, y: ttnn.Tensor):
        grid_n, grid_m = ttl.grid_size(dims=2)
        m_blocks = a.shape[0] // TILE // MB
        n_blocks = -(-(bt.shape[1] // TILE) // NB)
        mb_per_node = -(-m_blocks // grid_m)
        nb_per_node = -(-n_blocks // grid_n)

        a_dfb = ttl.make_dataflow_buffer_like(a, shape=(MB, kt), block_count=2)
        b_dfb = ttl.make_dataflow_buffer_like(bt, shape=(kt, NB), block_count=2)
        y_dfb = ttl.make_dataflow_buffer_like(y, shape=(MB, NB), block_count=2)
        a32_dfb = ttl.make_dataflow_buffer_like(y, shape=(MB, kt), block_count=1)  # the A block as float32, cast once

        @ttl.datamovement()
        def read():
            node_n, node_m = ttl.node(dims=2)
            for lm in range(mb_per_node):
                mb = node_m * mb_per_node + lm
                if mb < m_blocks:
                    m0 = mb * MB
                    k0 = (m0 // m_per_batch) * kt
                    with a_dfb.reserve() as a_blk:
                        tx = ttl.copy(a[m0 : m0 + MB, 0:kt], a_blk)
                        tx.wait()
                    for ln in range(nb_per_node):
                        nb = node_n * nb_per_node + ln
                        if nb < n_blocks:
                            n0 = nb * NB
                            with b_dfb.reserve() as b_blk:
                                tx = ttl.copy(bt[k0 : k0 + kt, n0 : n0 + NB], b_blk)
                                tx.wait()

        @ttl.compute()
        def compute():
            node_n, node_m = ttl.node(dims=2)
            for lm in range(mb_per_node):
                mb = node_m * mb_per_node + lm
                if mb < m_blocks:
                    with a_dfb.wait() as a_blk, a32_dfb.reserve() as a32:
                        a32.store(ttl.math.typecast(a_blk, ttnn.float32))
                    with a32_dfb.wait() as a32:
                        for ln in range(nb_per_node):
                            nb = node_n * nb_per_node + ln
                            if nb < n_blocks:
                                with b_dfb.wait() as b_blk, y_dfb.reserve() as y_blk:
                                    y_blk.store(a32 @ ttl.math.typecast(b_blk, ttnn.float32))

        @ttl.datamovement()
        def write():
            node_n, node_m = ttl.node(dims=2)
            for lm in range(mb_per_node):
                mb = node_m * mb_per_node + lm
                if mb < m_blocks:
                    m0 = mb * MB
                    for ln in range(nb_per_node):
                        nb = node_n * nb_per_node + ln
                        if nb < n_blocks:
                            n0 = nb * NB
                            with y_dfb.wait() as y_blk:
                                tx = ttl.copy(y_blk, y[m0 : m0 + MB, n0 : n0 + NB])
                                tx.wait()

    return _qk


def _make_op_max(kt, m_per_batch, MB, NB):
    """_make_op's product plus each node's running row max of its score blocks (all but the last column block, which
    holds the key padding): pm[m rows, node_n tile column] = max over the node's columns, broadcast over the tile."""

    @ttl.operation(grid=(8, 8), fp32_dest_acc_en=True)
    def _qkm(a: ttnn.Tensor, bt: ttnn.Tensor, ones: ttnn.Tensor, y: ttnn.Tensor, pm: ttnn.Tensor):
        grid_n, grid_m = ttl.grid_size(dims=2)
        m_blocks = a.shape[0] // TILE // MB
        n_blocks = -(-(bt.shape[1] // TILE) // NB)
        mb_per_node = -(-m_blocks // grid_m)
        nb_per_node = -(-n_blocks // grid_n)

        a_dfb = ttl.make_dataflow_buffer_like(a, shape=(MB, kt), block_count=2)
        b_dfb = ttl.make_dataflow_buffer_like(bt, shape=(kt, NB), block_count=2)
        y_dfb = ttl.make_dataflow_buffer_like(y, shape=(MB, NB), block_count=2)
        a32_dfb = ttl.make_dataflow_buffer_like(y, shape=(MB, kt), block_count=1)
        p_dfb = ttl.make_dataflow_buffer_like(y, shape=(MB, NB), block_count=1)  # the block product, once
        sc_dfb = ttl.make_dataflow_buffer_like(ones, shape=(1, 1), block_count=1)  # the reduce scaler (ones)
        r_dfb = ttl.make_dataflow_buffer_like(pm, shape=(MB, 1), block_count=1)  # this block's row max
        m_dfb = ttl.make_dataflow_buffer_like(pm, shape=(MB, 1), block_count=2)  # the running row max (ping-pong)
        mo_dfb = ttl.make_dataflow_buffer_like(pm, shape=(MB, 1), block_count=2)  # the final one, to the writer

        @ttl.datamovement()
        def read():
            node_n, node_m = ttl.node(dims=2)
            with sc_dfb.reserve() as sc:
                tx = ttl.copy(ones[0:1, 0:1], sc)
                tx.wait()
            for lm in range(mb_per_node):
                mb = node_m * mb_per_node + lm
                if mb < m_blocks:
                    m0 = mb * MB
                    k0 = (m0 // m_per_batch) * kt
                    with a_dfb.reserve() as a_blk:
                        tx = ttl.copy(a[m0 : m0 + MB, 0:kt], a_blk)
                        tx.wait()
                    for ln in range(nb_per_node):
                        nb = node_n * nb_per_node + ln
                        if nb < n_blocks:
                            n0 = nb * NB
                            with b_dfb.reserve() as b_blk:
                                tx = ttl.copy(bt[k0 : k0 + kt, n0 : n0 + NB], b_blk)
                                tx.wait()

        @ttl.compute()
        def compute():
            node_n, node_m = ttl.node(dims=2)
            with sc_dfb.wait() as sc:
                for lm in range(mb_per_node):
                    mb = node_m * mb_per_node + lm
                    if mb < m_blocks:
                        with a_dfb.wait() as a_blk, a32_dfb.reserve() as a32:
                            a32.store(ttl.math.typecast(a_blk, ttnn.float32))
                        with m_dfb.reserve() as m_init:
                            m_init.store(ttl.math.fill(m_init, -3.0e38))
                        with a32_dfb.wait() as a32:
                            for ln in range(nb_per_node):
                                nb = node_n * nb_per_node + ln
                                if nb < n_blocks:
                                    with b_dfb.wait() as b_blk, p_dfb.reserve() as pb:
                                        pb.store(a32 @ ttl.math.typecast(b_blk, ttnn.float32))
                                    with p_dfb.wait() as pb:
                                        with y_dfb.reserve() as y_blk:
                                            y_blk.store(pb)
                                        if nb < n_blocks - 1:
                                            with r_dfb.reserve() as rb:
                                                rb.store(ttl.math.reduce_max(pb, sc, dims=[1]))
                                    if nb < n_blocks - 1:
                                        with r_dfb.wait() as rb, m_dfb.wait() as prev, m_dfb.reserve() as cur:
                                            cur.store(ttl.math.max(prev, rb))
                        with m_dfb.wait() as fin, mo_dfb.reserve() as mo:
                            mo.store(ttl.math.broadcast(fin, mo, dims=[-1]))

        @ttl.datamovement()
        def write():
            node_n, node_m = ttl.node(dims=2)
            for lm in range(mb_per_node):
                mb = node_m * mb_per_node + lm
                if mb < m_blocks:
                    m0 = mb * MB
                    for ln in range(nb_per_node):
                        nb = node_n * nb_per_node + ln
                        if nb < n_blocks:
                            n0 = nb * NB
                            with y_dfb.wait() as y_blk:
                                tx = ttl.copy(y_blk, y[m0 : m0 + MB, n0 : n0 + NB])
                                tx.wait()
                    with mo_dfb.wait() as mo:
                        tx = ttl.copy(mo, pm[m0 : m0 + MB, node_n : node_n + 1])
                        tx.wait()

    return _qkm


# The softmax's row max from the kernel (ROW_MAX): qk() keeps (scores, partial maxima, first column of the last column
# block) for the next take_row_max(s) call, which returns max over them or None (the caller then runs ttnn.max)
ROW_MAX = False
_PENDING = []
_ONES = {}
_OPS_MAX = {}


def take_row_max(s):
    """The row max of scores s ([.., M, N] float32) when s came from the last qk() with ROW_MAX, else None."""
    if not _PENDING:
        return None
    y2, pm, c0, shape = _PENDING.pop()
    if list(s.shape) != shape:
        ttnn.deallocate(pm)
        return None
    rows = y2.shape[0]
    pmax = ttnn.max(pm, dim=-1, keepdim=True)  # [rows, 1]
    ttnn.deallocate(pm)
    tail = ttnn.slice(y2, [0, c0], [rows, y2.shape[1]])
    tmax = ttnn.max(tail, dim=-1, keepdim=True)
    ttnn.deallocate(tail)
    mx = ttnn.maximum(pmax, tmax)
    ttnn.deallocate(pmax)
    ttnn.deallocate(tmax)
    return ttnn.reshape(mx, shape[:-1] + [1])


# Smallest key count (tiles) the kernel takes: at the 256-area trace's 622 keys (20 tiles) the ttnn product is as fast
# and the per-attention transpose is extra (+1.4 ms/step); at 9696 keys (303 tiles) the kernel is 3.35 -> 2.26 ms/call
MIN_N_TILES = 64


def qk(a, b, make_bt):
    """a @ b^T (float32) through qk_bt for b [.., N, K] with at least MIN_N_TILES key tiles (make_bt() -> b^T), or None."""
    sa, sb = list(a.shape), list(b.shape)
    if len(sb) < 2 or -(-sb[-2] // TILE) < MIN_N_TILES or sa[-1] != sb[-1] or sa[-2] % TILE or sa[-1] % TILE:
        return None
    return qk_bt(a, make_bt(), row_max=ROW_MAX)


def qk_bt(a, bt, row_max=False):
    """a @ bt as float32: a bf16 [B, M, K] (M, K tile-aligned), bt bf16 [B, K, N]; or None. Output blocks are the largest
    divisors of the row / column tile counts up to MB_MAX x NB_MAX."""
    sa, sb = list(a.shape), list(bt.shape)
    lead = sa[:-2]
    if len(sa) == 4 and len(sb) == 4 and sa[0] == sb[0] == 1:  # [1, B, ...]: the batch is the second dim
        sa, sb = sa[1:], sb[1:]
    if len(sa) != 3 or len(sb) != 3 or sa[0] != sb[0] or sa[2] != sb[1]:
        return None
    if a.dtype != ttnn.bfloat16 or bt.dtype != ttnn.bfloat16:
        return None
    if a.layout != ttnn.TILE_LAYOUT or bt.layout != ttnn.TILE_LAYOUT or a.is_sharded() or bt.is_sharded():
        return None
    B, M, K = sa
    N = sb[2]
    nt = -(-N // TILE)
    if M % TILE or K % TILE:
        return None
    mt = M // TILE
    MB = max(d for d in range(1, MB_MAX + 1) if mt % d == 0)
    NB = max(d for d in range(1, NB_MAX + 1) if nt % d == 0)
    kt = K // TILE
    n_blocks = -(-nt // NB)
    row_max = row_max and n_blocks >= 2
    key = (B, M, K, N, bool(row_max))
    ops = _OPS_MAX if row_max else _OPS
    if key not in ops:
        ops[key] = (_make_op_max if row_max else _make_op)(kt, mt, MB, NB)
    a2 = ttnn.view(a, (B * M, K))
    b2 = ttnn.view(bt, (B * K, N))
    dev = a.device()
    first = key not in _COMPILED
    if first:  # ttl pins the compiling call's arguments: give it copies to pin and free them
        a2, b2 = ttnn.clone(a2), ttnn.clone(b2)
    y = ttnn.empty((B * M, N), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    if row_max:
        if id(dev) not in _ONES:
            _ONES[id(dev)] = ttnn.full([TILE, TILE], 1.0, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        ones = _ONES[id(dev)]
        pm = ttnn.empty((B * M, 8 * TILE), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        _call_at_fidelity(ops[key], a2, b2, ones, y, pm)
        if first:  # (pinned by the compiling call, as y)
            pm2 = ttnn.clone(pm)
            ttnn.deallocate(pm)
            pm = pm2
    else:
        _call_at_fidelity(ops[key], a2, b2, y)
    if first:
        _COMPILED.add(key)
        ttnn.deallocate(a2)
        ttnn.deallocate(b2)
        y2 = ttnn.clone(y)
        ttnn.deallocate(y)
        y = y2
    if row_max:
        del _PENDING[:]
        _PENDING.append((y, pm, (n_blocks - 1) * NB * TILE, list(tuple(lead) + (M, N))))
    return ttnn.view(y, tuple(lead) + (M, N))
