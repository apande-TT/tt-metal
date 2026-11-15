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
    return re.sub(r"\bmm_block_init_short\(", "matmul_block_init(", src)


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


# Smallest key count (tiles) the kernel takes: at the 256-area trace's 622 keys (20 tiles) the ttnn product is as fast
# and the per-attention transpose is extra (+1.4 ms/step); at 9696 keys (303 tiles) the kernel is 3.35 -> 2.26 ms/call
MIN_N_TILES = 64


def qk(a, b, make_bt):
    """a @ b^T (float32) through qk_bt for b [.., N, K] with at least MIN_N_TILES key tiles (make_bt() -> b^T), or None."""
    sa, sb = list(a.shape), list(b.shape)
    if len(sb) < 2 or -(-sb[-2] // TILE) < MIN_N_TILES or sa[-1] != sb[-1] or sa[-2] % TILE or sa[-1] % TILE:
        return None
    return qk_bt(a, make_bt())


def qk_bt(a, bt):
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
    key = (B, M, K, N)
    if key not in _OPS:
        _OPS[key] = _make_op(kt, mt, MB, NB)
    a2 = ttnn.view(a, (B * M, K))
    b2 = ttnn.view(bt, (B * K, N))
    first = key not in _COMPILED
    if first:  # ttl pins the compiling call's arguments: give it copies to pin and free them
        a2, b2 = ttnn.clone(a2), ttnn.clone(b2)
    y = ttnn.empty((B * M, N), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=a.device())
    _call_at_fidelity(_OPS[key], a2, b2, y)
    if first:
        _COMPILED.add(key)
        ttnn.deallocate(a2)
        ttnn.deallocate(b2)
        y2 = ttnn.clone(y)
        ttnn.deallocate(y)
        y = y2
    return ttnn.view(y, tuple(lead) + (M, N))
