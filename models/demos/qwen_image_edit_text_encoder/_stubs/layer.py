# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Native, tensor-parallel TTNN port of the Qwen2.5-VL text decoder layer
(`Qwen2_5_VLDecoderLayer`, `model.language_model.layers[i]`), prefill (no KV cache).

    h = x + o_proj(attn(rope_mrope(q, k), v))       GQA: 28 q heads / 4 kv heads, head_dim 128, causal
    y = h + down(silu(gate(norm2(h))) * up(norm2(h)))

TP scheme (tt_transformers attention.py / mlp.py) on the TP (column) axis, DP axis replicated:
    * q/k/v fused and column-parallel by KV GROUP: chip d owns kv heads [d*kvl, (d+1)*kvl) and the q heads
      that attend to them, so GQA needs no cross-chip traffic. Biases shard with their columns.
    * o_proj row-parallel over the same local heads -> all_reduce.
    * MLP gate/up column-parallel, down row-parallel -> all_reduce.
    * norms replicated; the residual stream is kept in fp32.
mRoPE: the (t, h, w) cos/sin sections are combined on host (metadata, per HF
apply_multimodal_rotary_pos_emb) and applied on device with rotate_half == x @ R.
"""

from __future__ import annotations

import math

import numpy as np
import torch

import ttnn
from models.demos.qwen_image_edit_text_encoder._stubs import attention as _att
from models.demos.qwen_image_edit_text_encoder._stubs.attention import (
    MASK_NEG,
    exact_all_reduce,
    hifi4_config,
    linear_reads_lead_only,
    mesh_shape,
    pad_to_tile,
    rotate_half,
    shard_mapper,
    split_bf16,
    split_linear,
    split_linears,
    split_matmul,
    upload,
    upload_rows,
)
from models.demos.qwen_image_edit_text_encoder._stubs.encoder_stack import TtRMSNorm, _bf16, _fp32


def _t(lin):
    return lin.weight.detach().float().t().contiguous()


# Optional fused kernel for _forward_precise's rotary embedding: ROPE_ROT(t, cos, sin) -> add(multiply(t, cos),
# multiply(rotate_half(t), sin)) bit-identical (output in DRAM), or None for operands it does not take.
ROPE_ROT = None


def rotate_half_matrix(d):
    half = d // 2
    r = np.zeros((d, d), dtype=np.float32)
    r[np.arange(half) + half, np.arange(half)] = -1.0
    r[np.arange(half), np.arange(half) + half] = 1.0
    return r.reshape(1, 1, d, d)


def mrope_tables(cos, sin, mrope_section):
    """HF apply_multimodal_rotary_pos_emb section select: [3, B, S, D] -> [B, S, D] (numpy fp32).
    Already-combined [B, S, D] tables pass through."""
    cos = cos.float().numpy() if isinstance(cos, torch.Tensor) else np.asarray(cos, dtype=np.float32)
    sin = sin.float().numpy() if isinstance(sin, torch.Tensor) else np.asarray(sin, dtype=np.float32)
    if cos.ndim == 3:
        return cos, sin
    bounds = np.cumsum([0] + list(mrope_section) * 2)
    idx = np.zeros(cos.shape[-1], dtype=np.int64)
    for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        idx[lo:hi] = i % 3
    cols = np.arange(cos.shape[-1])
    return cos[idx, :, :, cols].transpose(1, 2, 0), sin[idx, :, :, cols].transpose(1, 2, 0)


def text_attention_mask(attention_mask, b, s, s_pad, rep):
    """Additive [B, 1, rep*s_pad, s_pad] mask: causal (HF default when the mask is None) or the given
    4D mask (bool: True = attend; float: additive), tiled `rep` times along rows (GQA row packing)."""
    causal = np.where(np.arange(s_pad)[None, :] <= np.arange(s_pad)[:, None], 0.0, MASK_NEG).astype(np.float32)
    causal[:, s:] = MASK_NEG
    causal[s:, :] = 0.0
    mask = np.broadcast_to(causal, (b, 1, s_pad, s_pad)).copy()
    if attention_mask is not None:
        am = attention_mask.numpy() if attention_mask.dtype == torch.bool else attention_mask.float().numpy()
        if am.ndim == 2:  # [B, S] padding mask, nonzero = keep
            add = np.where(am.astype(bool), 0.0, MASK_NEG)[:, None, None, :]
        elif am.dtype == bool:  # [B, 1, S, S], True = attend
            add = np.where(am, 0.0, MASK_NEG)
        else:  # [B, 1, S, S] additive
            add = am
        add = np.broadcast_to(add, (b, 1, s, s)).astype(np.float32)
        mask[:, :, :s, :s] = np.maximum(mask[:, :, :s, :s] + add, MASK_NEG)
    return np.tile(mask, (1, 1, rep, 1))


# o_proj's input gathered as its lead limb alone when the linear reads nothing else (linear_reads_lead_only)
LEAD_ONLY_GATHER = False


def _gather_cols(t, tp):
    """The TP chips' column blocks of t, concatenated in chip order (exact data movement)."""
    if tp == 1:
        return t
    return ttnn.all_gather(t, dim=len(t.shape) - 1, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear)


class TtTextAttention:
    def __init__(self, device, torch_module, pair=None):
        """pair: a second attention module placed on mesh row 1 (row-staged layers); same TP split."""
        self.device = device
        _, self.tp = mesh_shape(device)
        cfg = torch_module.config
        self.num_heads = int(torch_module.num_heads)
        self.num_kv = int(torch_module.num_key_value_heads)
        self.head_dim = int(torch_module.head_dim)
        self.mrope_section = list(cfg.rope_parameters["mrope_section"])
        assert self.num_kv % self.tp == 0, f"{self.num_kv} kv heads not divisible by TP={self.tp}"
        self.kvl = self.num_kv // self.tp
        self.group = self.num_heads // self.num_kv
        self.hl = self.kvl * self.group
        self.scale = 1.0 / math.sqrt(self.head_dim)
        D, hl, kvl = self.head_dim, self.hl, self.kvl

        def _fused(m):
            wq, wk, wv = _t(m.q_proj), _t(m.k_proj), _t(m.v_proj)  # [C, out]
            bq, bk, bv = (p.bias.detach().float() for p in (m.q_proj, m.k_proj, m.v_proj))
            w_blocks, b_blocks = [], []
            for d in range(self.tp):
                qs, ks = slice(d * hl * D, (d + 1) * hl * D), slice(d * kvl * D, (d + 1) * kvl * D)
                w_blocks += [wq[:, qs], wk[:, ks], wv[:, ks]]
                b_blocks += [bq[qs], bk[ks], bv[ks]]
            return torch.cat(w_blocks, dim=1), torch.cat(b_blocks).reshape(1, 1, 1, -1), _t(m.o_proj)

        w, b, wo = _fused(torch_module)
        if pair is not None:
            w2, b2, wo2 = _fused(pair)
            self.wqkv = upload_rows(device, [w, w2], col_dim=-1)
            self.bqkv = upload_rows(device, [b, b2], col_dim=-1)
            self.wo = upload_rows(device, [wo, wo2], col_dim=-1)
        else:
            col = shard_mapper(device, -1)
            self.wqkv = upload(device, w, mapper=col)
            self.bqkv = upload(device, b, mapper=col)
            self.wo = upload(device, wo, mapper=shard_mapper(device, -1))
        self.rot = upload(device, rotate_half_matrix(D), dtype=ttnn.float32)
        self.compute_cfg = hifi4_config()
        # precise: every matmul input carried as bf16 hi + lo (exact products), probs @ v in float32,
        # o_proj out in float32. o_proj is column-parallel: each chip takes the gathered heads (exact data
        # movement) and forms its output columns over the whole K, then the columns are gathered -- no float32
        # partial sums cross the TP axis, and its products are 4x narrower than row-parallel full-width partials
        self.precise = False

    def rope_tables(self, position_embeddings, s_pad):
        cos, sin = mrope_tables(*position_embeddings, self.mrope_section)  # [B, S, D]
        b, s, d = cos.shape
        pad = np.zeros((b, s_pad - s, d), dtype=np.float32)
        cos = np.concatenate([cos, pad], axis=1).reshape(b, 1, s_pad, d)
        sin = np.concatenate([sin, pad], axis=1).reshape(b, 1, s_pad, d)
        return upload(self.device, cos, dtype=ttnn.float32), upload(self.device, sin, dtype=ttnn.float32)

    def mask(self, attention_mask, b, s, s_pad):
        return upload(self.device, text_attention_mask(attention_mask, b, s, s_pad, self.group), dtype=ttnn.float32)

    def forward_padded(self, x, tt_cos, tt_sin, tt_mask, resid=None):
        """x: [B, 1, s_pad, C] bf16 replicated -> [B, 1, s_pad, C] bf16 replicated; with resid: resid + that (the
        layer's residual update, on the o_proj column slice before its gather where TP applies)."""
        D, hl, kvl, G = self.head_dim, self.hl, self.kvl, self.group
        b, s_pad = x.shape[0], x.shape[-2]
        if self.precise:
            return self._forward_precise(x, tt_cos, tt_sin, tt_mask, resid=resid)
        if resid is not None:
            return ttnn.add(resid, _fp32(self.forward_padded(x, tt_cos, tt_sin, tt_mask)))
        # q/k carry large biases in Qwen2 (scores of O(100s)); keep the score path in fp32.
        qkv = ttnn.linear(x, self.wqkv, bias=self.bqkv, compute_kernel_config=self.compute_cfg, dtype=ttnn.float32)

        def _heads(lo, n):
            t = ttnn.slice(qkv, [0, 0, 0, lo * D], [b, 1, s_pad, (lo + n) * D])
            t = ttnn.reshape(t, (b, s_pad, n, D))
            return ttnn.permute(t, (0, 2, 1, 3))  # [B, n, S, D]

        q, k, v = _heads(0, hl), _heads(hl, kvl), _heads(hl + kvl, kvl)

        def _rope(t):
            rot = ttnn.matmul(t, self.rot, compute_kernel_config=self.compute_cfg)
            return ttnn.add(ttnn.multiply(t, tt_cos), ttnn.multiply(rot, tt_sin))

        q, k = _rope(q), _rope(k)
        # GQA: pack the G q heads sharing a kv head along rows -> [B, kvl, G*S, D]
        q = ttnn.reshape(q, (b, kvl, G * s_pad, D))
        scores = ttnn.matmul(q, ttnn.transpose(k, -2, -1), compute_kernel_config=self.compute_cfg, dtype=ttnn.float32)
        scores = ttnn.add(ttnn.multiply(scores, self.scale), tt_mask)
        probs = ttnn.softmax(scores, dim=-1, numeric_stable=True, compute_kernel_config=self.compute_cfg)
        o = ttnn.matmul(
            ttnn.typecast(probs, ttnn.bfloat16), ttnn.typecast(v, ttnn.bfloat16), compute_kernel_config=self.compute_cfg
        )  # [B, kvl, G*S, D]
        o = ttnn.reshape(o, (b, hl, s_pad, D))
        o = ttnn.permute(o, (0, 2, 1, 3))
        o = ttnn.reshape(o, (b, 1, s_pad, hl * D))

        out = ttnn.linear(_gather_cols(o, self.tp), self.wo, compute_kernel_config=self.compute_cfg)
        return _gather_cols(out, self.tp)

    @staticmethod
    def _repeat_heads(t, G):
        """[B, kvl, S, D] -> [B * kvl * G, 1, S, D]: each kv head once per q head of its group, in q head order."""
        b, kvl, s, d = t.shape
        return ttnn.reshape(
            ttnn.repeat(ttnn.reshape(t, (b * kvl, 1, s, d)), ttnn.Shape([1, G, 1, 1])), (b * kvl * G, 1, s, d)
        )

    def _forward_precise(self, x, tt_cos, tt_sin, tt_mask, resid=None):
        D, hl, kvl, G = self.head_dim, self.hl, self.kvl, self.group
        b, s_pad = x.shape[0], x.shape[-2]
        cfg = self.compute_cfg
        ex = getattr(self, "exact", True)
        qkv = split_linear(x, self.wqkv, bias=self.bqkv, compute_kernel_config=cfg, exact=ex)
        # the q / k / v heads ([q heads | k heads | v heads] per chip) split by the tile-aligned head kernel (exact
        # data movement; the slice + reshape + permute re-tiled every head)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv, num_heads=hl, num_kv_heads=kvl, transpose_k_heads=False, memory_config=ttnn.L1_MEMORY_CONFIG
        )  # (the heads into L1: the rotary passes read them there)
        ttnn.deallocate(qkv)
        cos = tt_cos if tt_cos.dtype == ttnn.float32 else ttnn.typecast(tt_cos, ttnn.float32)
        sin = tt_sin if tt_sin.dtype == ttnn.float32 else ttnn.typecast(tt_sin, ttnn.float32)

        def _rope(t):
            y = None if ROPE_ROT is None else ROPE_ROT(t, cos, sin)
            if y is not None:
                return y
            return ttnn.add(
                ttnn.multiply(t, cos), ttnn.multiply(rotate_half(t), sin), memory_config=ttnn.DRAM_MEMORY_CONFIG
            )

        q, k = _rope(q), _rope(k)
        v = ttnn.to_memory_config(v, ttnn.DRAM_MEMORY_CONFIG)
        q = ttnn.reshape(q, (b, kvl, G * s_pad, D))
        # with fewer sequences x kv heads than cores (the pipelined LM's 16-sequence micro-batches), one batch entry
        # per q head (its kv head repeated) so the batched products fill the grid with whole-entry work units: an
        # M-split of the packed heads is only correct at one unit per core
        cores = x.device().compute_with_storage_grid_size()
        n_cores = cores.x * cores.y
        per_head = G > 1 and b * kvl < n_cores
        # still short of the grid per head: each head's rows split r ways too (whole-entry units of s_pad / r rows)
        r = next((r for r in range(1, s_pad // 32 + 1) if (s_pad // 32) % r == 0 and b * kvl * G * r >= n_cores), 1)
        rep = 1
        if per_head:
            # each q entry's kv head is read from its shared block by the batched kernel (no repeated copies)
            q = ttnn.reshape(q, (b * kvl * G * r, 1, s_pad // r, D))
            k = ttnn.reshape(k, (b * kvl, 1, s_pad, D))
            rep = G * r
        scores = split_matmul(q, k, transpose_b=True, compute_kernel_config=cfg, exact=ex, b_rep=rep)
        if per_head:
            scores = ttnn.reshape(scores, (b, kvl, G * s_pad, s_pad))
        # the softmax passes over the scores in L1 when they fit (~8 MB per micro-batch), the probs back to DRAM
        vol = 4
        for d in scores.padded_shape:
            vol *= d
        mem = ttnn.L1_MEMORY_CONFIG if vol <= 12 * 2**20 else None
        scores = ttnn.add(ttnn.multiply(scores, self.scale, memory_config=mem), tt_mask, memory_config=mem)
        mx = ttnn.max(scores, dim=-1, keepdim=True)
        e = ttnn.exp(ttnn.subtract(scores, mx, memory_config=mem), memory_config=mem)
        ttnn.deallocate(scores)
        probs = ttnn.divide(
            e, ttnn.sum(e, dim=-1, keepdim=True, compute_kernel_config=cfg), memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(e)
        if per_head:
            probs = ttnn.reshape(probs, (b * kvl * G * r, 1, s_pad // r, s_pad))
            v = ttnn.reshape(v, (b * kvl, 1, s_pad, D))
        o = split_matmul(probs, v, compute_kernel_config=cfg, exact=ex, b_rep=rep)  # [B, kvl, G*S, D]
        o = ttnn.experimental.nlp_concat_heads(ttnn.reshape(o, (b, hl, s_pad, D)))  # [B, 1, S, hl * D]
        # split into bf16 limbs on this chip, then gathered: the same bytes as the float32 heads, the split on a
        # quarter of the data
        if ex and LEAD_ONLY_GATHER and linear_reads_lead_only(o, [self.wo]):
            # (o_proj reads only the lead limb: gather it alone, not the lo limb it never uses -- half the bytes; the
            # unused lo slot is left empty)
            lead, lo = split_bf16(o, 2)
            ttnn.deallocate(lo)
            parts = [_gather_cols(lead, self.tp), None]
        else:
            parts = [_gather_cols(p, self.tp) for p in split_bf16(o, 2)]
        out = split_linear(parts[0], self.wo, compute_kernel_config=cfg, exact=ex, parts=parts)
        if resid is not None and LM_ATTN_RESID and self.tp > 1 and out.dtype == ttnn.float32:
            # (the residual add on this chip's o_proj columns, the updated residual gathered: same gather bytes)
            dim = len(out.shape) - 1
            r_s = ttnn.mesh_partition(_fp32(resid), dim, 1)
            y_s = ttnn.add(r_s, out)
            ttnn.deallocate(r_s)
            ttnn.deallocate(out)
            y = _gather_cols(y_s, self.tp)
            ttnn.deallocate(y_s)
            return y
        out = _gather_cols(out, self.tp)
        return out if resid is None else ttnn.add(resid, _fp32(out))


# The gate and up projections as ONE column-parallel weight: each chip's [gate shard | up shard] side by side, so the
# (exact) linear runs its products once at N = 2 x inter / TP instead of twice, and the halves are sliced apart.
MLP_GATE_UP_FOLD = True
# Optional math fidelity of the MLP down projection's input-lane products alone (None: the stack's own)
DOWN_LANE_FIDELITY = None


def _gate_up(gate_t, up_t, tp):
    """[K, 2 I] with TP column block d = [gate block d | up block d] (each chip's column shard holds its own pair)."""
    s = gate_t.shape[1] // tp
    return torch.cat(
        [torch.cat([gate_t[:, d * s : (d + 1) * s], up_t[:, d * s : (d + 1) * s]], 1) for d in range(tp)], 1
    )


class TtTextMLP:
    """down(silu(gate(x)) * up(x)), no biases -- gate/up column-parallel, down row-parallel."""

    def __init__(self, device, torch_module, pair=None):
        """pair: a second MLP placed on mesh row 1 (row-staged layers); same TP split."""
        _, self.tp = mesh_shape(device)
        self.device = device
        self.w_gu = None
        fold = MLP_GATE_UP_FOLD and torch_module.gate_proj.out_features % (32 * self.tp) == 0
        if pair is not None:
            if fold:
                self.w_gu = upload_rows(
                    device,
                    [
                        _gate_up(_t(torch_module.gate_proj), _t(torch_module.up_proj), self.tp),
                        _gate_up(_t(pair.gate_proj), _t(pair.up_proj), self.tp),
                    ],
                    col_dim=-1,
                )
                self.w_gate = self.w_up = None
            else:
                self.w_gate = upload_rows(device, [_t(torch_module.gate_proj), _t(pair.gate_proj)], col_dim=-1)
                self.w_up = upload_rows(device, [_t(torch_module.up_proj), _t(pair.up_proj)], col_dim=-1)
            self.w_down = upload_rows(device, [_t(torch_module.down_proj), _t(pair.down_proj)], col_dim=0)
        else:
            col = shard_mapper(device, -1)
            if fold:
                self.w_gu = upload(
                    device, _gate_up(_t(torch_module.gate_proj), _t(torch_module.up_proj), self.tp), mapper=col
                )
                self.w_gate = self.w_up = None
            else:
                self.w_gate = upload(device, _t(torch_module.gate_proj), mapper=col)
                self.w_up = upload(device, _t(torch_module.up_proj), mapper=col)
            self.w_down = upload(device, _t(torch_module.down_proj), mapper=shard_mapper(device, 0))
        self.compute_cfg = hifi4_config()

    @staticmethod
    def _halves(gu):
        s = list(gu.shape)
        n = s[-1] // 2
        gate = ttnn.slice(gu, [0] * len(s), s[:-1] + [n])
        up = ttnn.slice(gu, [0] * (len(s) - 1) + [n], s)
        ttnn.deallocate(gu)
        return gate, up

    def __call__(self, x, resid=None):
        """down(silu(gate(x)) * up(x)); with resid: resid + that (the layer's residual update, see _a2a_resid)."""
        if getattr(self, "precise", False):
            cfg = self.compute_cfg
            ex = getattr(self, "exact", True)
            if self.w_gu is not None:
                gate, up = self._halves(split_linear(x, self.w_gu, compute_kernel_config=cfg, exact=ex))
            else:
                gate, up = split_linears(x, [self.w_gate, self.w_up], compute_kernel_config=cfg, exact=ex)
            h = ttnn.multiply(gate, up, input_tensor_a_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)])
            if DOWN_LANE_FIDELITY is not None:
                from models.demos.qwen_image_edit_text_encoder._stubs import attention as _att

                prev = _att.INPUT_LANE_FIDELITY
                _att.INPUT_LANE_FIDELITY = DOWN_LANE_FIDELITY
                try:
                    out = split_linear(h, self.w_down, compute_kernel_config=cfg, exact=ex)
                finally:
                    _att.INPUT_LANE_FIDELITY = prev
            else:
                out = split_linear(h, self.w_down, compute_kernel_config=cfg, exact=ex)
            if resid is not None and LM_SCATTER and self.tp >= 4:
                y = _a2a_resid(out, resid, self.tp)
                if y is not None:
                    return y
            if self.tp > 1:
                out = exact_all_reduce(out, self.device)
            return out if resid is None else ttnn.add(resid, out)
        if self.w_gu is not None:
            gate, up = self._halves(ttnn.linear(x, self.w_gu, compute_kernel_config=self.compute_cfg))
        else:
            gate = ttnn.linear(x, self.w_gate, compute_kernel_config=self.compute_cfg)
            up = ttnn.linear(x, self.w_up, compute_kernel_config=self.compute_cfg)
        out = ttnn.linear(ttnn.multiply(ttnn.silu(gate), up), self.w_down, compute_kernel_config=self.compute_cfg)
        if self.tp > 1:
            out = ttnn.all_reduce(out, cluster_axis=1, topology=ttnn.Topology.Linear)
        return out if resid is None else ttnn.add(resid, _fp32(out))


# The LM MLP's exact reduce as all_to_all + slice sum with the layer's residual add on the slice (_a2a_resid).
LM_SCATTER = True
# The LM attention's residual add on its o_proj column slice before the gather (TtTextAttention._forward_precise).
LM_ATTN_RESID = True


def _a2a_resid(out, resid, tp):
    """resid + (exact TP sum of the float32 partials `out`) with the sum and the residual add on this chip's 1/tp
    column slice: an all_to_all hands each chip every partial's slice of its columns ((tp - 1) / tp fewer link bytes
    than exact_all_reduce's gather of whole partials), SUM_PARTS adds them in the same chip order, the residual add
    runs 1/tp wide (ttnn.mesh_partition), and the UPDATED RESIDUAL is gathered. Bit-identical per element. None where
    it does not apply (out is left as it is)."""
    sum_parts = _att.SUM_PARTS
    shape = list(out.shape)
    if sum_parts is None or shape[-1] % (32 * tp) or out.layout != ttnn.TILE_LAYOUT or out.dtype != ttnn.float32:
        return None
    if list(resid.shape) != shape:
        return None
    g = ttnn.experimental.all_to_all_async_generic(
        ttnn.reshape(out, [1] + shape),
        in_dim=0,
        out_dim=len(shape),
        num_links=1,
        topology=ttnn.Topology.Linear,
        cluster_axis=1,
    )
    part = sum_parts(g, tp)
    ttnn.deallocate(g)
    if part is None:
        return None
    dim = len(shape) - 1
    r_s = ttnn.mesh_partition(_fp32(resid), dim, 1)
    y_s = ttnn.add(r_s, part)
    ttnn.deallocate(r_s)
    ttnn.deallocate(part)
    y = ttnn.all_gather(y_s, dim=dim, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear)
    ttnn.deallocate(y_s)
    return y


class TtTextDecoderLayer:
    def __init__(self, device, torch_module, mlp=None, pair=None):
        """pair: a second decoder layer whose weights live on mesh row 1 (row-staged layers)."""
        self.device = device
        pn = (lambda name: getattr(pair, name)) if pair is not None else (lambda name: None)
        self.input_layernorm = TtRMSNorm(device, torch_module.input_layernorm, pair=pn("input_layernorm"))
        self.post_attention_layernorm = TtRMSNorm(
            device, torch_module.post_attention_layernorm, pair=pn("post_attention_layernorm")
        )
        self.self_attn = TtTextAttention(device, torch_module.self_attn, pair=pn("self_attn"))
        self.mlp = mlp if mlp is not None else TtTextMLP(device, torch_module.mlp, pair=pn("mlp"))

    def forward_padded(self, x, tt_cos, tt_sin, tt_mask):
        """x: [B, 1, s_pad, C] fp32 residual stream (branch inputs stay fp32 with precise_inputs)."""
        cast = _fp32 if getattr(self, "precise_inputs", False) else _bf16
        # (the residual adds inside the branch calls: on their column slices before the gathers where TP applies)
        x = self.self_attn.forward_padded(cast(self.input_layernorm(x)), tt_cos, tt_sin, tt_mask, resid=x)
        if isinstance(self.mlp, TtTextMLP):
            # (the residual add inside the MLP call: on its reduce's column slice when LM_SCATTER applies)
            return self.mlp(cast(self.post_attention_layernorm(x)), resid=x)
        return ttnn.add(x, _fp32(self.mlp(cast(self.post_attention_layernorm(x)))))

    def __call__(self, hidden_states, attention_mask=None, position_embeddings=None, **kwargs):
        b, s, c = hidden_states.shape
        s_pad = pad_to_tile(s)
        tt_cos, tt_sin = self.self_attn.rope_tables(position_embeddings, s_pad)
        tt_mask = self.self_attn.mask(attention_mask, b, s, s_pad)
        x = ttnn.reshape(hidden_states, (b, 1, s, c))
        if s_pad != s:
            x = ttnn.pad(x, [(0, 0), (0, 0), (0, s_pad - s), (0, 0)], 0.0)
        x = self.forward_padded(_fp32(x), tt_cos, tt_sin, tt_mask)
        if s_pad != s:
            x = ttnn.slice(x, [0, 0, 0, 0], [b, 1, s, c])
        return ttnn.reshape(x, (b, s, c))


def build(device, torch_module=None):
    return TtTextDecoderLayer(device, torch_module)


def layer(device, torch_module=None):
    return TtTextDecoderLayer(device, torch_module)
