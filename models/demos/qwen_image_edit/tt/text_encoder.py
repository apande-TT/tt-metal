# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen2.5-VL text encoder (QwenImageEditPipeline._get_qwen_prompt_embeds), chained from the graduated ports.

    img_emb  = vision_transformer_pretrained_model(pixels)         patch_embed -> 32 blocks -> merger
    x        = token_embed(ids) with img_emb spliced at the <|image_pad|> run
    h        = v_l_text_model(x)                                   28 decoder layers + final norm
    prompt   = h[:, 64:L] * mask                                   drop the template prefix, zero the padding

Mesh: 8x4 (Galaxy). Every layer keeps its graduated TP=4 split over the 4 columns (mesh axis 1). The
LM is stage-split over the 8 rows: rows 0-3 hold layers 0-13 and rows 4-7 hold layers 14-27 (half of
the TP=4 share of the stack per chip), with an exact all_gather hand-off over axis 0 between the two
stages (v_l_text_model row_stages, generalised from the T3K's 2 single-row stages to 2 stages of
rows/2 rows). Replicating the whole LM on every row instead is 4.72 GB per chip (measured on T3K);
next to the 5.36 GB TP=8 transformer and the 0.41 GB VAE that is 10.49 GB, over the registered 10.5
GB usable per chip with a CCL axis once activations are counted. The vision tower splits its images
over the rows.
"""
from __future__ import annotations

import numpy as np
import torch

import ttnn
from models.demos.qwen_image_edit.tt.block_sum import fused_block_sum, fused_block_sum_gated, mesh_row_block
from models.demos.qwen_image_edit.tt.inputs import PROMPT_TEMPLATE_DROP
from models.demos.qwen_image_edit.tt.joint_heads import fused_face_heads, fused_face_merge_heads
from models.demos.qwen_image_edit.tt.lane_bmm import fused_lane_bmm, fused_lane_linear, fused_lane_linear_patterns
from models.demos.qwen_image_edit.tt.limb_bmm import fused_limb_bmm
from models.demos.qwen_image_edit.tt import limb_bmm as _limb_bmm
from models.demos.qwen_image_edit.tt.limb_linear import fused_limb_linear
from models.demos.qwen_image_edit.tt.limb_split import fused_split_merge_heads
from models.demos.qwen_image_edit.tt.rms_rows import fused_rms_norm
from models.demos.qwen_image_edit.tt.rope_rows import fused_rope, fused_rope_heads, fused_rope_rows
from models.demos.qwen_image_edit.tt.softmax_rows import fused_softmax_rows
from models.demos.qwen_image_edit.tt.upload import host_tiled_from_torch
from models.demos.qwen_image_edit_text_encoder._stubs import attention as _te_attention
from models.demos.qwen_image_edit_text_encoder._stubs import language_model_layers_0_mlp
from models.demos.qwen_image_edit_text_encoder._stubs import layer as _te_layer
from models.demos.qwen_image_edit_text_encoder._stubs import token_embed as _te_embed_mod
from models.demos.qwen_image_edit_text_encoder._stubs import (
    v_l_decoder_layer,
    v_l_patch_merger,
    v_l_rotary_embedding,
    v_l_text_model,
    v_l_vision_block,
    vision_patch_embed,
    vision_transformer_pretrained_model,
)
from models.demos.qwen_image_edit_text_encoder._stubs.attention import MASK_NEG, pad_to_tile
from models.demos.qwen_image_edit_text_encoder._stubs.layer import mask_k_tiles, text_attention_mask

# fused_limb_bmm (the LM P @ V) writes its float32 output to L1 when it takes at most this many bytes (0: DRAM)
PV_OUT_L1_BYTES = 6 * 1024 * 1024


def _pv_out_mem(ah, bh):
    dims = [int(d) for d in ah.padded_shape]
    nbytes = 4 * (dims[0] if len(dims) else 1)
    for d in dims[1:-1]:
        nbytes *= d
    nbytes *= int(bh.padded_shape[-1])
    return ttnn.L1_MEMORY_CONFIG if 0 < nbytes <= PV_OUT_L1_BYTES else ttnn.DRAM_MEMORY_CONFIG


# the vision tower's window-attention layers run per 128-row query chunk on the key tiles holding the chunk's windows
# (tt/vision_window.py) instead of full [s, s] attention under the block mask
VISION_WINDOW_CHUNKS = True
# the LM attention's P @ V skips, per tile row, the key tiles the causal + padding mask zeroes (bit-identical:
# those probabilities are exactly 0; one table for every chip's sequences: per tile row the most any sequence needs);
# False: every P @ V accumulates all key tiles
PV_K_TILES = True


def _replicated(device, t, dtype, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(
        t.contiguous(), dtype=dtype, layout=layout, device=device, mesh_mapper=ttnn.ReplicateTensorToMesh(device)
    )


LM_EXACT = False
# 2026-12-12: the whole vision tower as two-limb dense products (LIMB_LINEAR_FN, HiFi3) holds e2e PCC 0.9968 at
# 1024 (vision 1548 -> ~1000 ms trace); the older 0.55 measure predates the 2-limb fp32-dest kernels. When True,
# the exact 8-lane K reduction, formed
# forms it with one lane pattern instead of the median of three: the median only outvotes a rare
# power-of-two glitch, and it triples the ~24 matmuls + masks + adds of every vision linear.
# True = every LANE_PATTERNS pattern; TtQwenTextEncoder sets LANE_PATTERNS / VISION_QK_PATTERNS / VISION_PV_PATTERNS
# to the single "strided" pattern (2026-11-05: e2e gate PCC 0.9508 -> 0.9636, vision 823 -> 391 ms; on tt-metal
# f6b166e383 one image's min PCC had fallen to 0.942 with a single pattern).
VISION_EXACT = False
# the vision tower's dense two-limb linears from their input's bf16 hi limb only (no lo @ w product)
VISION_HI_ONLY = True
# and the LM's (text_encode)
LM_HI_ONLY = True
# bf16 limbs of the vision MLP's input in the precise path (the rest of the tower uses 3)
VISION_MLP_LIMBS = 2
# bf16 limbs of the vision attention's operands in the precise path
VISION_ATTN_LIMBS = 2
# negatives reuse the prompts' K/V of their common token prefix (whole tiles): the LM is causal, so
# those positions' hidden states are identical, and only the negatives' tail is run (attending to it)
PREFIX_SHARE = True
# mesh axis the vision batch is split over (the tower's TP=4 runs on the other axis)
VISION_DP_AXIS = 0
# LM stack slots whose MLP down projection takes its lower-limb product at LoFi (the rest: LO_FIDELITY)
LM_DOWN_LOFI_SLOTS = range(3, 14)


class TextEncoderInputs:
    """Device-resident encoded inputs for one batched call (uploaded once, outside the forward)."""


class TtQwenTextEncoder:
    def __init__(self, device, hf_text_encoder, text_layers=None, vision_layers=None, tracker=None):
        self.device = device
        te = hf_text_encoder
        self.hf_config = te.config
        self.image_token_id = int(te.config.image_token_id)
        visual, lm = te.model.visual, te.model.language_model
        n_lm = len(lm.layers)
        self.num_text_layers = n_lm if text_layers is None else max(1, min(int(text_layers), n_lm))
        rows = tuple(device.shape)[0]
        if rows >= 2 and rows % 2 == 0 and self.num_text_layers % 2:
            # the two-stage row-staged stack needs one layer per stage per slot: round a cap up to even
            self.num_text_layers = min(n_lm, self.num_text_layers + 1)
        self.num_vision_layers = (
            len(visual.blocks) if vision_layers is None else max(1, min(int(vision_layers), len(visual.blocks)))
        )
        # the towers' weights arrive already tiled (host tilize + cast, the device path's transient buffers replayed),
        # not as row-major float32 tilized on device
        _te_attention.FROM_TORCH_FN = host_tiled_from_torch
        # Depth caps build fewer repeats of each stack; the rest of each module is intact.
        vis_blocks, lm_layers = visual.blocks, lm.layers
        try:
            visual.blocks = torch.nn.ModuleList(list(vis_blocks)[: self.num_vision_layers])
            lm.layers = torch.nn.ModuleList(list(lm_layers)[: self.num_text_layers])
            self.visual = vision_transformer_pretrained_model.build(device, visual)
            self.text_model = v_l_text_model.build(device, lm)
        finally:
            visual.blocks, lm.layers = vis_blocks, lm_layers
        if VISION_WINDOW_CHUNKS:  # the window layers' attention over each query chunk's key band only
            from models.demos.qwen_image_edit.tt import vision_window

            vision_window.install(self.visual)
        self.rotary = v_l_rotary_embedding.build(device, lm.rotary_emb)
        # the LM's 2-limb projections run on the full core grid (ttnn.linear's own pick left it partial)
        grid = device.compute_with_storage_grid_size()
        _te_attention.LINEAR_CORE_GRID = ttnn.CoreGrid(y=grid.y, x=grid.x)
        _te_attention.LINEAR_BLOCK = True
        _te_attention.LINEAR_BLOCK_TRANSPOSE = True  # (single-tile-row shares stay one row: the whole grid)
        _te_attention.LINEAR_BLOCK_MOST_CORES = True  # per shape, the orientation that occupies more cores
        # the hi-only (DENSE_HI_ONLY) stock dense products at HiFi2 (one bf16 x bf16 product, no lo limb to carry)
        _te_attention.DENSE_HI_FIDELITY = ttnn.MathFidelity.HiFi2
        _te_attention.DENSE_HI_CAST = True  # and their inputs cast to bf16 once, not split into two limbs
        # the exact fp32 TP all-reduce gathers and sums in L1, in chunks of at most 48 MB per gather
        _te_attention.EXACT_REDUCE_L1_BYTES = 48 * 1024 * 1024
        # where the batch splits over the TP devices: all_to_all + local adds + all_gather instead
        _te_attention.A2A_REDUCE = True
        _te_attention.A2A_SUM_FN = fused_block_sum  # its local sum of the n source partials as one C++ kernel
        # and the vision MLP's reduce with its bias and the block's residual add in that pass
        _te_attention.A2A_RESIDUAL_FN = fused_block_sum_gated
        _te_attention.A2A_ROW_FOLD = True  # one image (vision at 1024): its rows as n blocks for that fused reduce
        _te_attention.A2A_L1_BYTES = 12 * 1024 * 1024  # the all_to_all's received partials in L1
        _te_attention.A2A_GATHER_L1_BYTES = 16 * 1024 * 1024  # the vision attention reduce's gathered sum (14.4 MB)
        _te_attention.A2A_RESIDUAL_GATHER_L1_BYTES = 4 * 1024 * 1024  # the LM's residual after each fused reduce
        _te_attention.BMM_LIMBS_L1_BYTES = 2 * 1024 * 1024  # the LM P @ V operands' limbs (P: 1 MB) split into L1
        _te_attention.A2A_FOLD = True  # several items per device: one fused sum over row-folded blocks
        # (its local sum in L1 too when it fits A2A_L1_BYTES)
        _te_attention.A2A_FOLD_L1_BYTES = 24 * 1024 * 1024  # and its received partials (22 MB) in L1
        # the one-item-per-device all_to_all's received partials (the vision reduce's 28 MB) in L1 too
        _te_attention.A2A_ITEM_L1_BYTES = 32 * 1024 * 1024
        _te_attention.A2A_RESIDUAL_SUM_L1_BYTES = 8 * 1024 * 1024  # and its summed 7 MB slice, for the all_gather
        # the row-stage hand-off moves one piece per row instead of every row's full copy
        v_l_text_model.SPLIT_HANDOFF = True
        v_l_text_model.WIDTH_HANDOFF = True  # one sequence: each row sends a column piece of the hand-off
        # its row-stage hand-off / row split take each row's block straight from the replicated tensor (no [x] * stages)
        v_l_text_model.ROW_BLOCK_FN = mesh_row_block
        # and the rows of each LM pipeline stage split the batch (B / 4 sequences per row) instead of all four rows
        # running every sequence on the same weights
        v_l_text_model.ROW_DP = True
        # the vision attention's exact-lane products: one batch-parallel full-K block per core on the grid
        _te_attention.EXACT_CORE_GRID = ttnn.CoreGrid(y=grid.y, x=grid.x)
        # and the LM attention's plain limb products (QK^T, P @ V; ttnn's own pick: 42 cores) on it too
        _te_attention.BMM_CORE_GRID = ttnn.CoreGrid(y=grid.y, x=grid.x)
        # with M split over the grid too (full K per block): one batch per core left most of the grid idle
        _te_attention.BMM_SPLIT_M = True
        # as one product over the limbs concatenated along K ([ah | ah | al] @ [bh ; bl ; bh]), not three + two adds
        _te_attention.BMM_CONCAT_K = True
        _te_attention.BMM_CONCAT_L1_BYTES = 9 * 1024 * 1024  # its stacked operands (Q side 8.3 MB) in L1
        # and P @ V rather as one C++ limb_bmm program (limb_bmm.fused_limb_bmm, full grid) where it fits
        # (its output -- the LM P @ V, [8, 1, 1344, 128] float32, 5.5 MB -- in L1 for the merge-heads limb split,
        # which frees it: _te_layer.PV_OUT_L1)
        # (a long K -- the LM P @ V past ~1200 keys -- up to 448 KB of cbs per core rather than the concat fallback)
        _limb_bmm.LONG_K_CB_BUDGET = 448 * 1024
        _te_attention.LIMB_BMM_FN = lambda ah, al, bh, bl, k_tiles=None: fused_limb_bmm(
            ah, al, bh, bl, _pv_out_mem(ah, bh), k_tiles=k_tiles
        )
        # and its exact-lane linears on the full core grid (ttnn's own pick: 30-48 cores)
        _te_attention.EXACT_LINEAR_CORE_GRID = ttnn.CoreGrid(y=grid.y, x=grid.x)
        # with their weight and activation limbs (vision qkv / proj / MLP: <= 4 MB per chip) staged in L1 once
        # per projection instead of re-read from DRAM by each lane product
        _te_attention.EXACT_OPERANDS_L1_BYTES = 4 * 1024 * 1024
        # the fused exact-lane linears' own limb splits of x into L1 (vision qkv: 5504 x 1280 -> 28 MB of limbs)
        _te_attention.EXACT_PARTS_L1_BYTES = 32 * 1024 * 1024
        # and the vision MLP's gate / up shared limbs of x (5504 x 1280: 28 MB) likewise
        from models.demos.qwen_image_edit_text_encoder._stubs import encoder_stack as _te_encoder_stack

        _te_encoder_stack.VISION_MLP_LIMBS_L1_BYTES = 32 * 1024 * 1024
        # and keeps the lane copies / products / sums of products up to 6 MB in L1
        _te_attention.EXACT_SUM_L1_BYTES = 6 * 1024 * 1024
        # and the attention's exact-lane products (QK^T ~7.9 MB, PV ~2.2 MB) likewise
        _te_attention.EXACT_BMM_L1_BYTES = 8 * 1024 * 1024
        _te_attention.VISION_PV_PATTERNS = ("strided",)  # vision P @ V: one lane pattern, no median of three
        _te_attention.VISION_QK_PATTERNS = ("strided",)  # and QK^T likewise
        # and every other exact-lane product (the vision linears, the patch embed): one lane pattern, no median of three
        _te_attention.LANE_PATTERNS = ("strided",)
        # each lane pattern of P @ V and QK^T as one C++ kernel (lane copies, products and adds in one program)
        _te_attention.EXACT_BMM_FN = fused_lane_bmm
        # over K chunks where the whole K does not fit it (the vision P @ V at 1024: K = 172 tiles; 14 fit L1)
        _te_attention.EXACT_BMM_K_CHUNK = 14
        # and their operands' limb splits (q / k / P / v of each window chunk) straight into L1 within 16 MB
        _te_attention.EXACT_BMM_LIMBS_L1_BYTES = 16 * 1024 * 1024
        # the exact-lane linears (vision tower) likewise: a lane pattern's limb x lane products + adds as one kernel
        _te_attention.EXACT_LINEAR_FN = fused_lane_linear
        _te_attention.EXACT_LINEAR_PATTERNS_FN = fused_lane_linear_patterns  # all patterns + median in one
        _te_attention.EXACT_PAD_K = (
            True  # K not whole tiles (vision MLP down: 1176 per chip): limbs + w zero-padded to whole tiles
        )
        # and the float32 bias add of those linears (vision qkv) after the median in the same program (its bias rows
        # built on host when the attention loads, so neither a trace capture nor a device op records the build)
        _te_attention.LINEAR_BIAS_FUSED = True
        # the vision token permutations as one bf16 matmul per limb (one-hot rows: each output is a single
        # 1 * v product, already exact without the exact-lane decomposition)
        vision_transformer_pretrained_model.ONEHOT_PERMUTE = True
        vision_transformer_pretrained_model.EMBED_PERMUTE = True  # and as row gathers (ttnn.embedding) of each limb
        # MLP gate / up share their input's bf16 limb split (LM and vision tower)
        _te_attention.SHARE_SPLIT = True
        # the LM's two-limb linears as one C++ program each (limb_linear.cpp: the weight streamed once for both limbs,
        # the same fp32 products and RNE add)
        _te_attention.LIMB_LINEAR_FN = lambda hi, lo, w, mem=ttnn.DRAM_MEMORY_CONFIG: fused_limb_linear(
            hi,
            lo,
            w,
            mem,
            fidelity=ttnn.MathFidelity.HiFi3,  # both limbs' products at HiFi3
            long_groups=True,  # columns split over parallel senders so the rows' cores fill the grid
            chunk_tiles=128,  # in weight chunks of up to 256 KB (fewer sender / receivers handshakes)
            full_dest=True,  # with 8 float32 DEST tiles: 4-column output blocks
        )
        # the two-limb linears it declines (LM MLP down: K = 4736) take their lower-limb product at HiFi3
        _te_attention.LO_FIDELITY = ttnn.MathFidelity.HiFi3
        # and their two limb products of a short batch (the negatives' tail: 14.7 MB each) written to L1 for the add
        _te_attention.LIMB_PRODUCTS_L1_BYTES = 16 * 1024 * 1024
        # and at LoFi on the LM stack slots LM_DOWN_LOFI_SLOTS (slot j = layers j and n/2 + j on the two row stages):
        # LoFi on every layer fails PCC, so only part of the stack takes it
        for j, lyr in enumerate(self.text_model.layers):
            if j in LM_DOWN_LOFI_SLOTS:
                lyr.mlp.lo_fidelity = ttnn.MathFidelity.LoFi
        # the LM attention moves heads by per-head slices + concat, not a padded reshape + permute
        from models.demos.qwen_image_edit_text_encoder._stubs import layer as _te_layer

        _te_layer.HEADS_BY_SLICES = True
        _te_layer.HEADS_L1_BYTES = 8 * 1024 * 1024  # with the per-head slices in L1
        _te_layer.RESIDUAL_REDUCE = True  # and each residual add made in its branch's TP reduce pass
        # the out projection's limbs split straight from the head-major attention output (no per-head slices / concat)
        _te_layer.MERGE_SPLIT_FN = fused_split_merge_heads
        # the LM MLP's gate / up limbs of a short batch (the negatives' tail: 14.7 MB) split straight into L1
        _te_layer.MLP_LIMBS_L1_BYTES = 16 * 1024 * 1024
        _te_layer.MLP_FUSED_SILU = True  # and its SiLU fused into the gate * up multiply
        _te_layer.FUSED_SCALE_MASK = True  # the LM attention's logit scale fused into its mask add
        _te_layer.SOFTMAX_L1_BYTES = 8 * 1024 * 1024  # and its softmax intermediates in L1
        _te_layer.SOFTMAX_FUSED_EXP = True  # with the exp fused into the scores - max subtract
        _te_layer.SOFTMAX_EXP_SHARDED = True  # and that exp height-sharded in L1 (whole rows per core)
        _te_layer.SOFTMAX_IO_L1 = True  # and the masked scores and the probabilities in L1 as well
        _te_layer.SCORES_L1 = True  # and the raw QK^T scores the mask add reads
        _te_layer.ROPE_FN = fused_rope  # and its float32 RoPE as one C++ kernel (no float32 intermediates)
        _te_layer.ROPE_HEADS_FN = fused_rope_heads  # reading q's / k's heads straight from the fused qkv
        _te_layer.ROPE_L1_BYTES = 8 * 1024 * 1024  # into L1 (q: 5.4 MB), freed after the QK^T product
        _te_layer.QKV_L1_BYTES = 8 * 1024 * 1024  # reading the fused qkv (7.1 MB float32) from L1, freed after
        _te_attention.LIMB_OUT_L1_WITH_BIAS = True  # and its pre-bias product in L1 as well, freed after the bias add
        _te_attention.VISION_FUSED_SCALE_MASK = True  # and the vision attention's
        _te_attention.VISION_ROPE_L1_BYTES = 4 * 1024 * 1024  # its RoPE intermediates (q / k: 2.2 MB) in L1
        # the vision attention's q / k / v heads by one C++ face-copy program each (head width 80: five 16-column
        # faces), not slice + reshape [N, S, heads, 80] + permute (the reshape pads the 4 local heads to a tile dim)
        _te_attention.VISION_HEADS_FN = fused_face_heads
        _te_attention.VISION_MERGE_FN = fused_face_merge_heads  # and the P @ V heads merged back by whole-face copies
        _te_attention.VISION_ROPE_FN = (
            fused_rope_rows  # and the q / k rope as one program (D / 2 = 40: not tile aligned)
        )
        _te_attention.VISION_SOFTMAX_FN = fused_softmax_rows  # and its softmax after the mask add as one kernel
        from models.demos.qwen_image_edit_text_encoder._stubs import encoder_stack as _te_stack

        _te_stack.VISION_MLP_FUSED_SILU = True  # the vision MLP's SiLU likewise
        _te_embed_mod.OUT_ROW_MAJOR = True  # token embeddings row major: the image splice slices them unaligned
        _te_stack.VISION_MLP_RESIDUAL_FUSED = True
        _te_stack.VISION_ATTN_RESIDUAL_FUSED = True  # and its attention's (x + attn)
        _te_stack.NORM_L1_BYTES = 8 * 1024 * 1024  # the vision RMSNorm's x * x and x * rsqrt (7.2 MB) in L1
        _te_stack.RESIDUAL_L1_BYTES = 8 * 1024 * 1024  # and the block's mid residual x + attn (7.2 MB)
        self.set_precise(True)
        # the vision blocks' float32 RMSNorms as two C++ programs each (rms_rows: row scale, then (x * rs) * w),
        # bit-identical to the six-op chain (and taking precedence over NORM_L1_BYTES)
        for blk in self.visual.blocks:
            blk.block.norm1.fused_fn = blk.block.norm2.fused_fn = fused_rms_norm
        # and the LM decoder layers' (row-staged pairs: one weight row per device) and the final norm
        for lyr in self.text_model.layers:
            lyr.input_layernorm.fused_fn = lyr.post_attention_layernorm.fused_fn = fused_rms_norm
        self.text_model.norm.fused_fn = fused_rms_norm
        self.mrope_section = list(te.config.text_config.rope_parameters["mrope_section"])
        self.group = self.text_model.layers[0].self_attn.group

        if tracker is not None:
            tracker.track(
                "vision_transformer_pretrained_model",
                self.visual,
                ("forward_batched",),
                stub_module=vision_transformer_pretrained_model,
            )
            tracker.track("vision_patch_embed", self.visual.patch_embed, stub_module=vision_patch_embed)
            for blk in self.visual.blocks:
                tracker.track("v_l_vision_block", blk, ("forward_padded",), stub_module=v_l_vision_block)
            tracker.track("v_l_patch_merger", self.visual.merger, ("forward_padded",), stub_module=v_l_patch_merger)
            tracker.track("v_l_text_model", self.text_model, ("forward_padded",), stub_module=v_l_text_model)
            for lyr in self.text_model.layers:
                tracker.track("v_l_decoder_layer", lyr, ("forward_padded",), stub_module=v_l_decoder_layer)
                tracker.track("language_model_layers_0_mlp", lyr.mlp, stub_module=language_model_layers_0_mlp)

    def set_precise(self, on=True):
        """Float32 / exact-product path through every text-encoder port (see the ports' `precise` flags).

        Why: both towers grow massive activations (vision |x| 44 -> 8136 at block 17 and 26208 at block
        31) that amplify bf16-level rounding. Measured at B=2 over the full depth: merged image
        embeddings PCC 0.9936 (bf16 branches) -> 0.9992, and the LM on HF's own embeddings 0.99984
        (bf16 MLP) before this flag."""
        # the vision tower sits at an ill-conditioned point for some inputs (e.g. patches next to the
        # massive-activation tokens at blocks 16 and 31 amplify input error ~1000x; HF fp32 vs fp64
        # differs by <0.4% there): its matmul inputs are carried as 3 bf16 limbs (~float32)
        vl = 3 if on else 2
        self.visual.precise = on
        self.visual.limbs = self.visual.patch_embed.limbs = vl
        self.visual.exact = self.visual.patch_embed.exact = VISION_EXACT
        for blk in self.visual.blocks:
            b = blk.block
            b.attn.precise = b.mlp.precise = b.norm1.precise = b.norm2.precise = on
            b.precise_inputs = on
            # attention operands as 2 bf16 limbs too: 3 limb terms per exact product instead of 6
            b.attn.limbs = min(vl, VISION_ATTN_LIMBS)
            # the MLP input carried as 2 bf16 limbs (~16 mantissa bits) instead of 3: 48 lane products, not 72
            b.mlp.limbs = min(vl, VISION_MLP_LIMBS)
            b.attn.exact = b.mlp.exact = VISION_EXACT
        self.visual.merger.merger.precise = on
        self.visual.merger.merger.ln_q.precise = on
        self.visual.merger.merger.limbs = vl
        self.visual.merger.merger.exact = VISION_EXACT
        for lyr in self.text_model.layers:
            lyr.self_attn.precise = lyr.mlp.precise = on
            # the LM is well conditioned: 2-limb dense products hold it at PCC ~1 - 2e-6 on HF inputs,
            # so it skips the 8-lane exact reduction (which would cost ~3x the text-encode time)
            lyr.self_attn.exact = lyr.mlp.exact = LM_EXACT
            lyr.input_layernorm.precise = lyr.post_attention_layernorm.precise = on
            lyr.precise_inputs = on
        self.text_model.norm.precise = on
        if on:  # upload the float32 norm weights now (not lazily inside the first forward)
            norms = [self.text_model.norm, self.visual.merger.merger.ln_q]
            for blk in self.visual.blocks:
                norms += [blk.block.norm1, blk.block.norm2]
            for lyr in self.text_model.layers:
                norms += [lyr.input_layernorm, lyr.post_attention_layernorm]
            for n in norms:
                n._ensure_w32()

    # ---- input encoding -> device (outside the forward) ------------------------------------------
    def prepare(self, enc):
        d = self.device
        cond, uncond = enc.cond, enc.uncond
        B = cond["input_ids"].shape[0]
        grids = [tuple(int(v) for v in g) for g in cond["image_grid_thw"].tolist()]
        assert len(set(grids)) == 1 and torch.equal(cond["image_grid_thw"], uncond["image_grid_thw"])
        assert torch.equal(cond["pixel_values"], uncond["pixel_values"])

        p = TextEncoderInputs()
        p.B = B
        # vision: [N, 1, s_pad, 1176], the images split over the mesh rows (each row's TP group runs
        # its own B / rows images; the rows otherwise repeat the same tower on the same images)
        rows = tuple(d.shape)[VISION_DP_AXIS]
        p.vision_dp = rows if B % rows == 0 else 1
        vc = self.visual.consts(grids[0], B // p.vision_dp)
        pix = cond["pixel_values"].to(torch.float32).reshape(B, 1, vc.s, -1)
        pix = torch.nn.functional.pad(pix, (0, 0, 0, vc.s_pad - vc.s))
        p.vision_consts = vc
        if p.vision_dp > 1:
            dims = [None, None]
            dims[VISION_DP_AXIS] = 0
            mapper = ttnn.ShardTensor2dMesh(d, mesh_shape=tuple(d.shape), dims=tuple(dims))
            p.pixels = ttnn.from_torch(
                pix.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=d, mesh_mapper=mapper
            )
        else:
            p.pixels = _replicated(d, pix, ttnn.float32)

        # text: prompts (row 0) and negatives (row 1) right-padded to one length
        pad_id = 151643
        lc, lu = int(cond["attention_mask"].sum(1).max()), int(uncond["attention_mask"].sum(1).max())
        L = max(cond["input_ids"].shape[1], uncond["input_ids"].shape[1])
        s_pad = pad_to_tile(L)

        def _padded(o):
            ids = torch.full((B, s_pad), pad_id, dtype=torch.int64)
            am = torch.zeros((B, s_pad), dtype=torch.int64)
            ids[:, : o["input_ids"].shape[1]] = o["input_ids"]
            am[:, : o["attention_mask"].shape[1]] = o["attention_mask"]
            return ids, am

        ids_c, am_c = _padded(cond)
        ids_u, am_u = _padded(uncond)
        ids = torch.cat([ids_c, ids_u], 0)
        am = torch.cat([am_c, am_u], 0)
        # the <|image_pad|> run must sit at one position in every sequence (shared template prefix)
        pos = [(r == self.image_token_id).nonzero().flatten() for r in ids]
        p0, m = int(pos[0][0]), int(pos[0].numel())
        assert all(int(q[0]) == p0 and q.numel() == m for q in pos) and m == vc.m, "image token run differs"
        p.img_start, p.img_len, p.s_pad = p0, m, s_pad
        # one batch of 2B sequences: prompts [0, B), negative prompts [B, 2B)
        p.ids = _replicated(d, ids.to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        # causal + key-padding additive mask (GQA row packing), per sequence
        mask = text_attention_mask(am, 2 * B, s_pad, s_pad, self.group)
        # per (sequence, P tile row): the key tiles the LM P @ V accumulates (past them the mask zeroes P)
        p.pv_k_tiles = mask_k_tiles(mask) if PV_K_TILES else None
        # HF passes position_ids=None -> arange on all three mRoPE axes
        posn = torch.arange(s_pad, dtype=torch.float32).reshape(1, 1, s_pad, 1).expand(3, 1, s_pad, 1)
        p.positions = _replicated(d, posn, ttnn.float32)

        # output: drop the 64 template tokens, keep up to the longest valid sequence, zero the padding
        drop = PROMPT_TEMPLATE_DROP
        p.len_cond, p.len_uncond = lc - drop, lu - drop
        mc = am_c[:, drop:lc].to(torch.float32)
        mu = am_u[:, drop:lu].to(torch.float32)
        p.keep_cond = _replicated(d, mc.reshape(B, lc - drop, 1), ttnn.float32)
        p.keep_uncond = _replicated(d, mu.reshape(B, lu - drop, 1), ttnn.float32)
        # shared prefix: prompts and negatives agree on their first `first_diff` tokens (template +
        # image), so the negatives' first P (whole tiles, >= the dropped template) hidden states are the
        # prompts'; the negatives run only [P, P + suffix) against the prompts' cached prefix K/V
        n = min(ids_c.shape[1], ids_u.shape[1])
        diff = (ids_c[:, :n] != ids_u[:, :n]).any(0).nonzero()
        first_diff = int(diff[0]) if diff.numel() else n
        P = (first_diff // 32) * 32
        p.prefix = None
        if PREFIX_SHARE and drop <= P < lu and bool((am_c[:, :P] == am_u[:, :P]).all()):
            su = pad_to_tile(lu - P)
            if P + su <= s_pad:
                q = np.arange(P, P + su)[:, None]
                keys = np.arange(P + su)[None, :]
                causal = np.where(keys <= q, 0.0, MASK_NEG).astype(np.float32)
                pad = np.where(am_u[:, : P + su].numpy().astype(bool), 0.0, MASK_NEG).astype(np.float32)
                m = np.maximum(causal[None, None] + pad[:, None, None, :], MASK_NEG)
                m = np.tile(m, (1, 1, self.group, 1))
                p.prefix = (P, su)
                p.mask_suffix = _replicated(d, torch.from_numpy(m), ttnn.float32)
                p.pv_k_tiles_suffix = mask_k_tiles(m) if PV_K_TILES else None
        # the device masks, one per half (prompts, negatives): each half's program reads its own, with no slice
        # copy of a [2B, ...] upload; the negatives' half is not uploaded when they run only their suffix (the
        # mask grows with s_pad^2 x the GQA row packing: at a large image area it is GBs per chip)
        p.mask_halves = tuple(
            None if (lo and p.prefix) else _replicated(d, torch.from_numpy(mask[lo : lo + B]), ttnn.float32)
            for lo in (0, B)
        )
        # QwenImageEditPipeline.encode_prompt: an all-ones mask is dropped (None)
        p.mask_cond = None if bool(mc.all()) else mc
        p.mask_uncond = None if bool(mu.all()) else mu
        return p

    # ---- device forward --------------------------------------------------------------------------
    def _rope(self, positions):
        cos3, sin3 = self.rotary(None, positions, dtype=ttnn.float32)
        return self._mrope(cos3), self._mrope(sin3)

    def _mrope(self, t3):
        """[3, 1, S, D] per-axis tables -> [1, 1, S, D] (HF apply_multimodal_rotary_pos_emb section select)."""
        bounds = np.cumsum([0] + self.mrope_section * 2).tolist()
        a, b, s, dim = t3.shape
        parts = []
        for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
            ax = i % 3
            parts.append(ttnn.slice(t3, [ax, 0, 0, lo], [ax + 1, b, s, hi]))
        return ttnn.concat(parts, dim=-1)

    def encode_vision(self, p):
        """Vision tower over all B condition images -> image embeddings [B, m, 3584] (replicated)."""
        _te_attention.DENSE_HI_ONLY = VISION_HI_ONLY  # the tower's dense two-limb products from the hi limb alone
        try:
            _, img = self.visual.forward_batched(p.pixels, p.vision_consts)
        finally:
            _te_attention.DENSE_HI_ONLY = False
        if p.vision_dp > 1:  # each row's images -> the whole batch on every chip (exact data movement)
            img = ttnn.all_gather(img, dim=0, cluster_axis=VISION_DP_AXIS, num_links=1, topology=ttnn.Topology.Linear)
        return img

    def __call__(self, p):
        """-> (prompt_embeds [B, Lc, 3584], negative_prompt_embeds [B, Lu, 3584]) fp32, replicated."""
        return self.encode_text(p, self.encode_vision(p))

    def encode_text(self, p, img):
        """_encode_text with the LM's dense two-limb products from the hi limb alone (LM_HI_ONLY)."""
        _te_attention.DENSE_HI_ONLY = LM_HI_ONLY
        try:
            return self._encode_text(p, img)
        finally:
            _te_attention.DENSE_HI_ONLY = False

    def _encode_text(self, p, img):
        """Token embed + splice the image embeddings + 28 LM layers, for the prompts [0, B) and the
        negative prompts [B, 2B). The 2B sequences run as TEXT_CHUNKS programs of B each: the text-encode
        peak must fit beside the 896 MB trace region that the precise denoise trace needs. Measured at
        B=32: one 64-sequence program ran out of DRAM (a 704 MB allocation) with that region; two
        32-sequence programs fit."""
        B2, s_pad = p.ids.shape[0], p.ids.shape[1]
        B = B2 // 2
        a, m = p.img_start, p.img_len
        # HF: inputs_embeds.masked_scatter(image_mask, image_embeds) in the embeddings' dtype (float32 in
        # the golden): splice in float32 (the bf16 table values are exact in float32)
        img = ttnn.typecast(img, ttnn.float32)
        rm = _te_embed_mod.OUT_ROW_MAJOR  # row-major splice: unaligned row slices, no untilize
        if rm:
            img = ttnn.to_layout(img, ttnn.ROW_MAJOR_LAYOUT)
        cos, sin = self._rope(p.positions)
        drop = PROMPT_TEMPLATE_DROP
        prefix = getattr(p, "prefix", None)
        kv = {"mode": "store", "P": prefix[0], "cache": {}} if prefix else None
        outs = []
        h_cond = None
        for lo, L, keep in ((0, p.len_cond, p.keep_cond), (B, p.len_uncond, p.keep_uncond)):
            # this half's ids embedded on their own (no [2B, s_pad, 3584] lookup sliced into halves)
            t = self.text_model.embed_tokens(ttnn.slice(p.ids, [lo, 0], [lo + B, s_pad]))  # [B, s_pad, 3584]
            C = t.shape[2]
            t = ttnn.typecast(t, ttnn.float32)
            x = ttnn.concat(
                [ttnn.slice(t, [0, 0, 0], [B, a, C]), img, ttnn.slice(t, [0, a + m, 0], [B, s_pad, C])], dim=1
            )  # sequence lo + b uses condition image b
            if rm:
                x = ttnn.to_layout(x, ttnn.TILE_LAYOUT)
            x = ttnn.reshape(x, (B, 1, s_pad, C))
            if lo and prefix:
                # negatives: run [P, P + su) only, attending to the prompts' cached prefix K/V
                P, su = prefix
                xs = ttnn.slice(x, [0, 0, P, 0], [B, 1, P + su, C])
                rows = lambda r: ttnn.slice(r, [0, 0, P, 0], list(r.shape)[:2] + [P + su, r.shape[-1]])  # noqa: E731
                kv["mode"] = "use"
                _te_layer.PV_K_TILES = getattr(p, "pv_k_tiles_suffix", None)
                hs = self.text_model.forward_padded(xs, rows(cos), rows(sin), p.mask_suffix, kv=kv)
                _te_layer.PV_K_TILES = None
                h = ttnn.concat(
                    [
                        ttnn.slice(h_cond, [0, 0, drop, 0], [B, 1, P, C]),
                        ttnn.slice(hs, [0, 0, 0, 0], [B, 1, drop + L - P, C]),
                    ],
                    dim=2,
                )
                kv["cache"].clear()
            else:
                mask = p.mask_halves[1 if lo else 0]
                kt = getattr(p, "pv_k_tiles", None)
                _te_layer.PV_K_TILES = None if kt is None else kt[lo : lo + B]
                h_full = self.text_model.forward_padded(x, cos, sin, mask, kv=kv)  # [B, 1, s_pad, C] replicated
                _te_layer.PV_K_TILES = None
                h_cond = h_full if prefix else None
                h = ttnn.slice(h_full, [0, 0, drop, 0], [B, 1, drop + L, C])
            outs.append(ttnn.multiply(ttnn.reshape(h, (B, L, C)), keep))
            ttnn.deallocate(x)
        return outs[0], outs[1]
