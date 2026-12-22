# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Native, tensor-parallel TTNN port of the Qwen2.5-VL text model (`Qwen2_5_VLTextModel`,
`model.language_model`), prefill without KV cache -- the text-encoder path of Qwen-Image-Edit.

    x = inputs_embeds (or embed_tokens(input_ids))
    cos, sin = mrope(position_ids)          default positions: arange(S) on all three (t, h, w) axes
    x = layer_i(x, causal & attention_mask, cos, sin) for 28 layers
    return norm(x)                          last_hidden_state

TP scheme per layer (see layer.py): attention split by KV group (TP=4 -> 1 kv head + 7 q heads per
chip), MLP intermediate split; all_reduce after each row-parallel projection. Embedding table, norms
and rotary tables replicated. The rotary tables depend only on integer positions and are precomputed
on host (as tt_transformers does); the residual stream stays in fp32 on device across all layers.
"""
from __future__ import annotations

import numpy as np

import ttnn
from models.demos.qwen_image_edit_text_encoder._stubs import language_model_layers_0_mlp, v_l_decoder_layer
from models.demos.qwen_image_edit_text_encoder._stubs.attention import mesh_shape, pad_to_tile
from models.demos.qwen_image_edit_text_encoder._stubs.encoder_stack import TtRMSNorm, _fp32
from models.demos.qwen_image_edit_text_encoder._stubs.token_embed import TtTokenEmbed

# row-stage hand-off gathers only one 1/stage_rows piece per row (False: every row's full copy)
SPLIT_HANDOFF = False
# a hand-off whose batch does not split over the stage rows (e.g. one sequence) sends 1/stage_rows of x's columns per
# row instead (when the width splits into whole tiles over every mesh row): stages x the bytes gathered, not rows x
WIDTH_HANDOFF = False
# optional fn(x, n_blocks) -> on mesh row r, block r mod n_blocks of the replicated x along dim 0 (what mesh_partition
# of [x] * (rows / n_blocks) hands row r), or None where it does not apply; None: concat + mesh_partition
ROW_BLOCK_FN = None
# the rows of each pipeline stage split the batch (row r runs sequences of block r mod stage_rows) instead of
# every row of the stage running the whole batch on the same weights (False: each row runs every sequence)
ROW_DP = False


class TtTextModel:
    """Composed of the graduated ports: 28 x v_l_decoder_layer, each with its language_model_layers_0_mlp.

    Row-staged on a mesh with an even number R >= 2 of rows (row_stages=True, the default there): every
    layer keeps its TP split over the columns, but the rows form two pipeline stages of R/2 rows each:
    layers [0, n/2) live on rows [0, R/2) and [n/2, n) on rows [R/2, R), so each chip holds half of its
    TP share of the stack. One slot i of `self.layers` is the pair (layer i on stage 0, layer n/2 + i on
    stage 1). The forward runs the slots twice: pass 1 is valid on the stage-0 rows, then row 0's
    activation is handed to every row (all_gather over the row axis, exact), and pass 2 is valid on the
    stage-1 rows, whose row R/2 copy is handed out the same way. On a 2xN mesh the stages are single
    rows. On a 1-row mesh (or row_stages=False) it is the plain TP stack.
    """

    def __init__(self, device, torch_module, embed_tokens=True, row_stages=None):
        self.device = device
        self.embed_tokens = TtTokenEmbed(device, torch_module.embed_tokens) if embed_tokens else None
        rows, _ = mesh_shape(device)
        layers = list(torch_module.layers)
        if row_stages is None:
            row_stages = rows >= 2 and rows % 2 == 0 and len(layers) >= 2
        self.row_stages = bool(row_stages) and rows >= 2 and rows % 2 == 0
        self.stage_rows = rows // 2 if self.row_stages else rows  # rows per pipeline stage
        self.num_layers = len(layers)
        self.layers = []
        if self.row_stages:
            if len(layers) % 2:
                raise ValueError(f"row-staged text stack needs an even depth, got {len(layers)}")
            half = len(layers) // 2
            for i in range(half):
                a, b = layers[i], layers[half + i]
                mlp = language_model_layers_0_mlp.build(device, a.mlp, pair=b.mlp)
                self.layers.append(v_l_decoder_layer.build(device, a, mlp=mlp, pair=b))
        else:
            for lyr in layers:
                mlp = language_model_layers_0_mlp.build(device, lyr.mlp)
                self.layers.append(v_l_decoder_layer.build(device, lyr, mlp=mlp))
        self.norm = TtRMSNorm(device, torch_module.norm)
        rot = torch_module.rotary_emb
        self.inv_freq = rot.inv_freq.detach().float().numpy()
        self.rope_scale = float(getattr(rot, "attention_scaling", 1.0))

    def _position_embeddings(self, position_ids, b, s):
        """HF Qwen2_5_VLTextModel positions -> Qwen2_5_VLRotaryEmbedding (cos, sin) [3, B, S, D]."""
        if position_ids is None:
            pos = np.broadcast_to(np.arange(s)[None, None, :], (3, b, s))
        else:
            pos = position_ids.numpy()
            if pos.ndim == 2:
                pos = np.broadcast_to(pos[None], (3,) + pos.shape)
            elif pos.shape[0] == 4:
                pos = pos[1:]
        freqs = pos.astype(np.float32)[..., None] * self.inv_freq[None, None, None, :]
        emb = np.concatenate([freqs, freqs], axis=-1)
        return np.cos(emb) * self.rope_scale, np.sin(emb) * self.rope_scale

    def _take_row(self, x, row):
        """Every chip gets row `row`'s copy of x (all_gather over the row axis moves bits exactly).

        Every row of row's stage holds the same valid x, so with SPLIT_HANDOFF each row of the mesh sends
        only the 1/stage_rows piece (r mod stage_rows) of it: [x] * stages split over the rows gives row
        r exactly that piece, and the gather's block for row's stage is x again -- stages x the bytes
        of x on the fabric and in the output instead of rows x."""
        b = x.shape[0]
        shape = list(x.shape)
        rows = self.stage_rows * (2 if self.row_stages else 1)
        if SPLIT_HANDOFF and self.row_stages and b % self.stage_rows == 0:
            stages = rows // self.stage_rows
            p = ROW_BLOCK_FN(x, self.stage_rows) if ROW_BLOCK_FN is not None else None
            if p is None:
                xs = ttnn.concat([x] * stages, dim=0)
                p = ttnn.mesh_partition(xs, dim=0, cluster_axis=0)
                ttnn.deallocate(xs)
            g = ttnn.all_gather(p, dim=0, cluster_axis=0, num_links=1, topology=ttnn.Topology.Linear)
            ttnn.deallocate(p)
            s0 = (row // self.stage_rows) * b
        elif SPLIT_HANDOFF and WIDTH_HANDOFF and self.row_stages and shape[-1] % (32 * rows) == 0:
            # [x] * stages side by side, split over the rows: row r sends columns piece (r mod stage_rows) of its x; the
            # gathered block of row's stage is x again
            stages = rows // self.stage_rows
            xs = ttnn.concat([x] * stages, dim=len(shape) - 1)
            p = ttnn.mesh_partition(xs, dim=len(shape) - 1, cluster_axis=0)
            ttnn.deallocate(xs)
            g = ttnn.all_gather(p, dim=len(shape) - 1, cluster_axis=0, num_links=1, topology=ttnn.Topology.Linear)
            ttnn.deallocate(p)
            c0 = (row // self.stage_rows) * shape[-1]
            out = ttnn.slice(g, [0] * (len(shape) - 1) + [c0], shape[:-1] + [c0 + shape[-1]])
            ttnn.deallocate(g)
            return out
        else:
            g = ttnn.all_gather(x, dim=0, cluster_axis=0, num_links=1, topology=ttnn.Topology.Linear)
            s0 = row * b
        out = ttnn.slice(g, [s0] + [0] * (len(shape) - 1), [s0 + b] + shape[1:])
        ttnn.deallocate(g)
        return out

    def _row_split(self, t):
        """Replicated t [B, ...] -> on row r its block r mod stage_rows of B / stage_rows sequences: [t] * stages
        split over the rows hands row r exactly that block."""
        stages = 2 if self.row_stages else 1
        if stages > 1 and ROW_BLOCK_FN is not None:
            p = ROW_BLOCK_FN(t, mesh_shape(t.device())[0] // stages)
            if p is not None:
                return p
        ts = ttnn.concat([t] * stages, dim=0) if stages > 1 else t
        p = ttnn.mesh_partition(ts, dim=0, cluster_axis=0)
        if stages > 1:
            ttnn.deallocate(ts)
        return p

    def _stage_out(self, x, stage, b):
        """ROW_DP: row r holds block r mod stage_rows of the batch; -> the whole batch [b, ...] as `stage`'s rows
        made it, on every chip (all_gather over the row axis moves bits exactly)."""
        shape = list(x.shape)
        g = ttnn.all_gather(x, dim=0, cluster_axis=0, num_links=1, topology=ttnn.Topology.Linear)
        s0 = stage * b
        out = ttnn.slice(g, [s0] + [0] * (len(shape) - 1), [s0 + b] + shape[1:])
        ttnn.deallocate(g)
        return out

    def forward_padded(self, x, tt_cos, tt_sin, tt_mask, kv=None):
        """Device path: x [B, 1, s_pad, C] fp32 -> norm(layers(x)) [B, 1, s_pad, C], replicated. Rotary
        tables ([B|1, 1, s_pad, D]) and the additive causal/padding mask are prepared outside.

        kv: optional shared-prefix K/V cache {"mode": "store" | "use", "P": P, "cache": {}}. "store"
        keeps every layer's roped K/V of positions [0, P); "use" runs x = positions [P, P + s) of
        sequences whose first P tokens match the stored ones, attending to the cached prefix."""
        key = lambda i, j: None if kv is None else (kv["mode"], kv["cache"], (i, j), kv["P"])  # noqa: E731
        b = int(x.shape[0])
        if ROW_DP and self.row_stages and self.stage_rows > 1 and b % self.stage_rows == 0:
            return self._forward_row_dp(x, tt_cos, tt_sin, tt_mask, key)
        for j, lyr in enumerate(self.layers):
            x = lyr.forward_padded(x, tt_cos, tt_sin, tt_mask, kv=key(0, j))
        if self.row_stages:
            x = self._take_row(x, 0)  # layers [0, n/2) done on the stage-0 rows -> hand to every row
            for j, lyr in enumerate(self.layers):
                x = lyr.forward_padded(x, tt_cos, tt_sin, tt_mask, kv=key(1, j))
            x = self._take_row(x, self.stage_rows)  # layers [n/2, n) done on the stage-1 rows -> everyone
        return self.norm(x)

    def _forward_row_dp(self, x, tt_cos, tt_sin, tt_mask, key):
        """forward_padded with each stage's rows splitting the batch: the per-sequence inputs (x, and the rotary
        tables / mask where they are per sequence) are split once; after pass 1 the stage-0 rows' blocks are
        gathered and split again for the stage-1 rows, after pass 2 theirs are gathered on every chip. Each
        sequence runs the same layers on the same weights, B / stage_rows of them per chip."""
        b = int(x.shape[0])
        split = lambda t: self._row_split(t) if t is not None and int(t.shape[0]) == b else t  # noqa: E731
        x, tt_cos, tt_sin, tt_mask = (split(t) for t in (x, tt_cos, tt_sin, tt_mask))
        for j, lyr in enumerate(self.layers):
            x = lyr.forward_padded(x, tt_cos, tt_sin, tt_mask, kv=key(0, j))
        full = self._stage_out(x, 0, b)  # layers [0, n/2) done on the stage-0 rows
        x = self._row_split(full)
        ttnn.deallocate(full)
        for j, lyr in enumerate(self.layers):
            x = lyr.forward_padded(x, tt_cos, tt_sin, tt_mask, kv=key(1, j))
        x = self._stage_out(x, 1, b)  # layers [n/2, n) done on the stage-1 rows -> everyone
        return self.norm(x)

    def __call__(self, inputs_embeds=None, input_ids=None, attention_mask=None, position_ids=None, **kwargs):
        x = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        b, s, c = x.shape
        s_pad = pad_to_tile(s)
        attn0 = self.layers[0].self_attn
        tt_cos, tt_sin = attn0.rope_tables(self._position_embeddings(position_ids, b, s), s_pad)
        tt_mask = attn0.mask(attention_mask, b, s, s_pad)

        x = ttnn.reshape(x, (b, 1, s, c))
        if s_pad != s:
            x = ttnn.pad(x, [(0, 0), (0, 0), (0, s_pad - s), (0, 0)], 0.0)
        x = self.forward_padded(_fp32(x), tt_cos, tt_sin, tt_mask)
        if s_pad != s:
            x = ttnn.slice(x, [0, 0, 0, 0], [b, 1, s, c])
        return ttnn.reshape(x, (b, s, c))


def build(device, torch_module=None):
    return TtTextModel(device, torch_module)


def v_l_text_model(device, torch_module=None):
    return build(device, torch_module)
