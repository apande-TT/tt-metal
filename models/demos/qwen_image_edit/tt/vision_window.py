# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The vision tower's window-attention layers on the key band each query chunk can see.

The vision port runs every layer as full [s_pad, s_pad] attention with an additive block mask; in the window layers
(all but fullatt_block_indexes) a token only attends inside its window, and the tokens are in window order, so the
unmasked entries are a band around the diagonal. Here those layers take the query rows in chunks of CHUNK_ROWS; a
chunk's QK^T, mask add, softmax and P @ V run over the whole key tiles that hold its rows' windows only. The dropped
key tiles are all masked (MASK_NEG: their probabilities are exactly 0), so every kept score, row max and P @ V term is
the full layer's; only the softmax sum / P @ V accumulation see fewer (all-zero) tiles. Installed per vision
attention instance (install), the shared stub class is untouched.
"""
from __future__ import annotations

import math
import types

import numpy as np

import ttnn
from models.demos.qwen_image_edit_text_encoder._stubs import attention as A
from models.demos.qwen_image_edit_text_encoder._stubs import vision_transformer_pretrained_model as V

CHUNK_ROWS = 128  # query rows per chunk (whole tiles; 128: the 256 x 256 gate image runs 2 chunks too)
_CHUNKS = {}  # id(window mask) -> (mask, [(r0, r1, k0, k1, chunk mask)])


def _chunks(cu, s, s_pad, rows):
    """[(r0, r1, k0, k1)] over [0, s_pad): query rows [r0, r1) see keys [k0, k1) (whole tiles) at most."""
    cu = [int(v) for v in cu]
    out = []
    for r0 in range(0, s_pad, rows):
        r1 = min(s_pad, r0 + rows)
        if r0 >= s:  # padded query rows (unmasked, sliced away): any key band
            k0, k1 = 0, min(s_pad, 32)
        else:
            last = min(r1, s) - 1
            lo = max(v for v in cu if v <= r0)
            hi = min(v for v in cu if v > last)
            k0, k1 = lo // 32 * 32, min(s_pad, -(-hi // 32) * 32)
        out.append((r0, r1, k0, k1))
    return out


def _consts(self, grid, n_images, _orig=None):
    c = _orig(grid, n_images)
    grid = tuple(int(v) for v in grid)
    _, _, cu_window, _ = V._vision_metadata([grid], self.merge, self.window_size, self.patch_size)
    mask = A.block_mask(cu_window, c.s, c.s_pad)[0, 0]
    chunks = []
    for r0, r1, k0, k1 in _chunks(cu_window, c.s, c.s_pad, CHUNK_ROWS):
        m = np.ascontiguousarray(mask[r0:r1, k0:k1]).reshape(1, 1, r1 - r0, k1 - k0)
        chunks.append((r0, r1, k0, k1, A.upload(self.device, m)))
    _CHUNKS[id(c.mask_win)] = (c.mask_win, chunks)
    return c


def _core(self, q, k, v, mask, chunks, cfg, qk_ex, pv_ex, L):
    """softmax(q k^T * scale + mask) @ v of the window layer, chunk by chunk over its key band."""
    n, hp, _, Dq = (int(d) for d in q.shape)
    Dv = int(v.shape[-1])
    outs = []
    for r0, r1, k0, k1, mc in chunks:
        qc = ttnn.slice(q, [0, 0, r0, 0], [n, hp, r1, Dq])
        kc = ttnn.slice(k, [0, 0, k0, 0], [n, hp, k1, Dq])
        vc = ttnn.slice(v, [0, 0, k0, 0], [n, hp, k1, Dv])
        scores = A.split_matmul(qc, kc, transpose_b=True, compute_kernel_config=cfg, exact=qk_ex, limbs=L)
        if A.VISION_FUSED_SCALE_MASK:
            scale = [ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, self.scale)]
            scores = ttnn.add(scores, mc, input_tensor_a_activations=scale)
        else:
            scores = ttnn.add(ttnn.multiply(scores, self.scale), mc)
        if A.VISION_SOFTMAX_FN is not None:
            probs = A.VISION_SOFTMAX_FN(scores, None, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(scores)
        else:
            mx = ttnn.max(scores, dim=-1, keepdim=True)
            e = ttnn.exp(ttnn.subtract(scores, mx))
            probs = ttnn.divide(e, ttnn.sum(e, dim=-1, keepdim=True, compute_kernel_config=cfg))
        outs.append(A.split_matmul(probs, vc, compute_kernel_config=cfg, exact=pv_ex, limbs=L))
        for t in (qc, kc, vc, probs):
            ttnn.deallocate(t)
    o = ttnn.concat(outs, dim=2)
    for t in outs:
        ttnn.deallocate(t)
    return o


def _forward_precise(self, x, tt_cos, tt_sin, tt_mask, residual=None, out_mem=None):
    """TtVisionAttention._forward_precise with the window layers' attention core chunked (_core)."""
    hit = _CHUNKS.get(id(tt_mask))
    if hit is None or hit[0] is not tt_mask:
        return type(self)._forward_precise(self, x, tt_cos, tt_sin, tt_mask, residual=residual, out_mem=out_mem)
    chunks = hit[1]
    D, hp = self.head_dim, self.local_heads
    n, s_pad = x.shape[0], x.shape[-2]
    loc = hp * D
    cfg = self.compute_cfg
    L = getattr(self, "limbs", 2)
    ex = getattr(self, "exact", True)
    qkv = A.split_linear(x, self.wqkv, bias=self.bqkv, compute_kernel_config=cfg, exact=ex, limbs=L)

    def _heads(i):
        if A.VISION_HEADS_FN is not None:
            t = A.VISION_HEADS_FN(qkv, i * loc, hp, D, ttnn.DRAM_MEMORY_CONFIG)
            if t is not None:
                return t
        t = ttnn.slice(qkv, [0, 0, 0, i * loc], [n, 1, s_pad, (i + 1) * loc])
        t = ttnn.reshape(t, (n, s_pad, hp, D))
        return ttnn.permute(t, (0, 2, 1, 3))

    q, k, v = _heads(0), _heads(1), _heads(2)
    cos = tt_cos if tt_cos.dtype == ttnn.float32 else ttnn.typecast(tt_cos, ttnn.float32)
    sin = tt_sin if tt_sin.dtype == ttnn.float32 else ttnn.typecast(tt_sin, ttnn.float32)

    def _rope(t):
        if A.VISION_ROPE_FN is not None:
            out = A.VISION_ROPE_FN(t, cos, sin, ttnn.DRAM_MEMORY_CONFIG)
            if out is not None:
                ttnn.deallocate(t)
                return out
        if not (0 < 4 * math.prod([int(d) for d in t.padded_shape]) <= A.VISION_ROPE_L1_BYTES):
            return ttnn.add(ttnn.multiply(t, cos), ttnn.multiply(A.rotate_half(t), sin))
        l1 = ttnn.L1_MEMORY_CONFIG
        a = ttnn.multiply(t, cos, memory_config=l1)
        r = A.rotate_half(t, l1)
        b = ttnn.multiply(r, sin, memory_config=l1)
        ttnn.deallocate(r)
        out = ttnn.add(a, b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(a)
        ttnn.deallocate(b)
        return out

    q, k = _rope(q), _rope(k)
    qk_ex = A.VISION_QK_PATTERNS if ex and A.VISION_QK_PATTERNS else ex
    pv_ex = A.VISION_PV_PATTERNS if ex and A.VISION_PV_PATTERNS else ex
    o = _core(self, q, k, v, tt_mask, chunks, cfg, qk_ex, pv_ex, L)
    merged = A.VISION_MERGE_FN(o, ttnn.DRAM_MEMORY_CONFIG) if A.VISION_MERGE_FN is not None else None
    if merged is not None:
        ttnn.deallocate(o)
        o = merged
    else:
        o = ttnn.permute(o, (0, 2, 1, 3))
        o = ttnn.reshape(o, (n, 1, s_pad, loc))
    out = A.split_linear(o, self.wproj, compute_kernel_config=cfg, exact=ex, limbs=L)
    b32 = None
    if residual is not None:
        r = A.exact_all_reduce_add(out, self.device, residual, self._b_rows, out_mem=out_mem)
        if r is not None and r[1]:
            return r[0]
        b32 = ttnn.typecast(self.bproj, ttnn.float32)
        if r is not None:
            y = ttnn.add(r[0], b32)
            return ttnn.add(residual, y, **({} if out_mem is None else {"memory_config": out_mem}))
    if self.tp > 1:
        out = A.exact_all_reduce(out, self.device)
    b32 = ttnn.typecast(self.bproj, ttnn.float32) if b32 is None else b32
    y = ttnn.add(out, b32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if out.memory_config().buffer_type == ttnn.BufferType.L1:
        ttnn.deallocate(out)
    if residual is not None:
        return ttnn.add(residual, y, **({} if out_mem is None else {"memory_config": out_mem}))
    return y


def install(visual):
    """Chunk the window layers of a TtVisionTransformer (vision_transformer_pretrained_model): its consts register the
    window mask's chunks, its vision attentions run them; returns the number of attentions patched."""
    orig = visual.consts
    visual.consts = types.MethodType(lambda self, grid, n_images: _consts(self, grid, n_images, _orig=orig), visual)
    count = 0
    for blk in visual.blocks:
        attn = getattr(getattr(blk, "block", blk), "attn", None)
        if isinstance(attn, A.TtVisionAttention):
            attn._forward_precise = types.MethodType(_forward_precise, attn)
            count += 1
    return count
