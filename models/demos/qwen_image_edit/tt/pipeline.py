# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen-Image-Edit on TT: the ONE chained forward shared by the demo and the e2e test.

    image, instruction --(HF processors, host)--> encoded inputs --(prepare, upload once)--> device inputs
    run_image_edit(device inputs):
        img_emb        = vision tower(pixels)                                  [vision_encode]
        pe, neg_pe     = text model(ids with img_emb spliced)                  [text_encode]  (cond | uncond rows)
        image_latents  = pack(normalize(quant_conv(vae encoder(image))))       [vae_encode]
        rope_c, rope_u = qwen_embed_rope(img_shapes, len(pe)), (.., len(neg_pe))
        for t in schedule:                                                     [denoise] x num_inference_steps
            x      = cat[latents, image_latents]
            eps_c  = transformer(x, pe, t), eps_u = transformer(x, neg_pe, t)  (the latent part)
            eps    = true-CFG(eps_c, eps_u) with norm rescale
            latents += (sigma_next - sigma) * eps                              (FlowMatch Euler)
        image          = vae decoder(post_quant_conv(denormalize(unpack(latents))))  [vae_decode]

Every stage consumes the previous stage's device tensor; nothing is read back to the host until the
final image.

Mesh: Galaxy, 32 Wormhole chips as an 8x4 mesh (build_pipeline reshapes a 1x32 / 4x8 handle in place).
  vision_encode  replicated over the 8 rows, TP=4 over the 4 columns (graduated)
  text_encode    TP=4 over the columns; the 28 LM layers are stage-split over the rows
                 (rows 0-3: layers 0-13, rows 4-7: layers 14-27), exact all_gather hand-off on axis 0
  vae_encode     batch over the 8-axis, W over the 4-axis (the re-graduated VAE ports)
  denoise        transformer TP=8 over mesh axis 0; the batch is split over mesh axis 1 (DP=4, B/4
                 samples per column: mesh_partition of the replicated text / VAE outputs)
  vae_decode     latents all_gathered over axis 1 -> batch over the 8-axis, W over the 4-axis
"""
from __future__ import annotations

import gc
import math
import os
import sys
import time
from types import SimpleNamespace

import torch

import ttnn
from models.demos.qwen_image_edit.mesh import DEVICE_PARAMS, MESH_SHAPE  # noqa: F401 (re-exported)
from models.demos.qwen_image_edit.tt import rms_rows as _rms_rows
from models.demos.qwen_image_edit.tt import softmax_rows as _softmax_rows
from models.demos.qwen_image_edit.tt.a2a_fabric import fabric_all_to_all, ring_reduce_scatter
from models.demos.qwen_image_edit.tt.block_sum import (
    fused_block_sum,
    fused_block_sum_bias,
    fused_block_sum_gated,
    fused_face_sum_bias,
    fused_sum_bias,
)
from models.demos.qwen_image_edit.tt.exact_qk import fused_exact_qk
from models.demos.qwen_image_edit.tt.inputs import EditConfig, EncodedInputs, encode_inputs
from models.demos.qwen_image_edit.tt.joint_heads import fused_joint_heads
from models.demos.qwen_image_edit.tt.lane_bmm import fused_lane_bmm
from models.demos.qwen_image_edit.tt.limb_bmm import _mcast_plan, fused_limb_bmm, fused_limb_bmm_mcast
from models.demos.qwen_image_edit.tt.limb_linear import fused_limb_linear
from models.demos.qwen_image_edit.tt.limb_split import (
    fused_gelu_hi_bf16,
    fused_gelu_split_bf16,
    fused_split_bf16,
    fused_split_merge_heads,
    zero_lo,
)
from models.demos.qwen_image_edit.tt.ln_rows import fused_ln_modulate
from models.demos.qwen_image_edit.tt.rms_rows import fused_rms_norm
from models.demos.qwen_image_edit.tt.rope_rows import fused_rms_rope, fused_rms_rope_split, fused_rope, fused_rope_split
from models.demos.qwen_image_edit.tt.softmax_rows import fused_softmax_rows
from models.demos.qwen_image_edit.tt.text_encoder import TtQwenTextEncoder
from models.demos.qwen_image_edit.tt.tracker import InvocationTracker
from models.demos.qwen_image_edit.tt.transformer import TtQwenImageTransformer
from models.demos.qwen_image_edit.tt.upload import host_tiled_from_torch
from models.demos.qwen_image_edit.tt.vae import TtQwenVAE
from models.demos.qwen_image_edit_text_encoder._stubs import attention as _te_attention
from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import _ccl as _tr_ccl

PIPELINE_STAGES = ["vision_encode", "text_encode", "vae_encode", "denoise", "vae_decode"]

# The 25 graduated modules (status NEW + last_good snapshot) across the three bring-ups.
GRADUATED = {
    "text_encoder": [
        "vision_patch_embed",
        "v_l_vision_block",
        "v_l_patch_merger",
        "vision_transformer_pretrained_model",
        "v_l_decoder_layer",
        "language_model_layers_0_mlp",
        "v_l_text_model",
    ],
    "vae": [
        "qwen_image_encoder3d",
        "qwen_image_decoder3d",
        "qwen_image_causal_conv3d",
        "qwen_image_residual_block",
        "qwen_image_resample",
        "zero_pad2d",
        "qwen_image_mid_block",
        "qwen_image_attention_block",
        "qwen_image_r_m_s",
        "qwen_image_up_block",
        "qwen_image_upsample",
    ],
    "transformer": [
        "timesteps",
        "timestep_embedding",
        "qwen_timestep_proj_embeddings",
        "qwen_embed_rope",
        "qwen_image_transformer_block",
        "feed_forward",
        "ada_layer_norm_continuous",
    ],
}
GRADUATED_ALL = [n for v in GRADUATED.values() for n in v]

# Galaxy layout (e2e_plan.json "decisions"): the mesh is 8x4; the transformer's TP axis is mesh axis 0
# (TP=8, 24 heads / 8 = 3 per chip) and the denoise batch is split over mesh axis 1 (DP=4).
GALAXY_SHAPE = (8, 4)
TP_AXIS = 0
DP_AXIS = 1


def run_batch(b, mesh_shape=MESH_SHAPE, cfg=None):
    """The batch the pipeline runs for a request of b images on mesh_shape: b itself when the denoise can take it --
    it splits over the DP columns, or CFG_SPLIT splits its (prompt, sample) rows over them (true CFG) -- else b padded
    up to a multiple of the columns. (The vision tower and the VAE take any batch: a batch that does not split over
    the mesh rows replicates / is repeated there.)"""
    cfg = cfg or EditConfig()
    shape = tuple(int(d) for d in mesh_shape)
    if math.prod(shape) == math.prod(GALAXY_SHAPE):
        shape = GALAXY_SHAPE  # normalize_mesh's 8x4
    cols = shape[DP_AXIS] if len(shape) > DP_AXIS else 1
    do_cfg = cfg.true_cfg_scale > 1.0 and cfg.negative_prompt is not None
    if cols <= 1 or b % cols == 0 or (CFG_SPLIT and do_cfg):
        return b
    return b + (-b) % cols


def normalize_mesh(device):
    """Reshape a 32-chip mesh handed as 1x32 or 4x8 to the 8x4 grid, in place, before anything is
    allocated on it (the same device.reshape the VAE ports' physical_grid uses). Returns the device."""
    shape = tuple(device.shape)
    if device.get_num_devices() == GALAXY_SHAPE[0] * GALAXY_SHAPE[1] and shape != GALAXY_SHAPE:
        device.reshape(ttnn.MeshShape(*GALAXY_SHAPE))
    return device


# Per-stage batch ceilings (images per program). None -> the whole batch in one program.
# Empty on the 8x4 Galaxy: every stage ran all 32 samples in one program (2026-09-25, B=32 demo +
# full-depth trace test); the T3K ceilings (vae_decode 16, text 2 x 32) did not reproduce here.
STAGE_MAX_BATCH = {}
# true CFG as ONE transformer pass over [cond; uncond] (the shorter text zero-padded to the longer and masked
# out) instead of a cond pass and an uncond pass per step: half the per-block programs and TP reduces
CFG_BATCH = True
# a batch that does not split over the DP columns (one image on the 8x4 Galaxy) runs true CFG with its cond and uncond
# passes on different columns instead of padding the batch: the 2 B (prompt, sample) rows (repeated up to a multiple
# of the column count) are split over the columns, every column runs ONE transformer pass on its rows with its own text
# (both texts zero-padded to one tile-aligned length and masked), and an all_gather of the noise predictions gives
# every column the CFG combine and the Euler update on the replicated latents
CFG_SPLIT = True
# float32 bytes per device the CFG_BATCH pass's hidden activation [2 B, image rows, dim] may take (past it: two passes)
CFG_BATCH_ACT_BYTES = 256 * 1024 * 1024
# float32 bytes per device the denoise blocks' JOINT_HEADS norm tables may take (past it: the streams' own heads / norms)
JOINT_NORM_TABLE_BYTES = 192 * 1024 * 1024
# L1 bytes per device the denoise's largest staged activation may take for its on/off L1 placements to stay on
DENOISE_L1_STAGING_BYTES = 32 * 1024 * 1024
# L1 bytes per device the exact QK^T's q / k limbs may take to stay in L1 when the denoise's other placements do not
EXACT_QK_LIMBS_L1_BYTES = 64 * 1024 * 1024


def _free(*tensors):
    """Deallocate the device tensors given (None skipped)."""
    for t in tensors:
        if t is not None:
            ttnn.deallocate(t)


def _l1_knobs(package):
    """(module name, global name) of every module global set to True with "L1" in its name in the imported modules of
    `package` (the on/off L1 placements; names, not module objects, so walkers of the pipeline's state skip them)."""
    mods = [(k, m) for k, m in list(sys.modules.items()) if m is not None and k.startswith(package + ".")]
    return tuple((k, n) for k, m in mods for n, v in list(vars(m).items()) if "L1" in n and v is True)


# CFG_BATCH's text zero-padding appended in TILE layout straight into L1 (ttnn.pad), then batched into DRAM (no
# untilize -> row-major zeros + concat -> tilize round trip)
CFG_PAD_TILED_L1 = True


# the hoisted txt_in(txt_norm(.)) of the prompt and the negative embeddings as one call over both (_step_txt_pair)
TXT_PAIR = True


def _replicated(device, t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(
        t.contiguous(), dtype=dtype, layout=layout, device=device, mesh_mapper=ttnn.ReplicateTensorToMesh(device)
    )


# math fidelity of the transformer's one-pattern exact-lane QK^T program (fused_lane_bmm)
EXACT_QK_FIDELITY = ttnn.MathFidelity.LoFi
# and its lane count (8: exact tile dots; at LoFi the products are rounded anyway, so fewer lanes = fewer products)
EXACT_QK_LANES = 1
# and its limb terms (3: hi.hi + hi.lo + lo.hi; 1: hi.hi alone -- at LoFi the lo terms sit under its rounding)
EXACT_QK_TERMS = 1


# the 1024 attention's QK^T formed inside its streamed softmax (softmax_rows.fused_qk_softmax_rows): no float32 logits
# in DRAM; only for the one-lane hi.hi LoFi QK^T that program reproduces
QK_SOFTMAX = True
# row blocks of more query rows than this write their P to DRAM, not L1 (0: as the attention asks)
QK_P_L1_ROWS = 1536


_ROW_GRID = None  # the device's compute grid, for _row_blocks (set at pipeline init)


# _row_blocks: of the fewest-block splits whose every size is a multiple of 3 tiles (the fused QK^T's row groups) and
# that the multicast P @ V can take, those with the least P @ V work per core (rounds x rows) and the fewest b streams,
# the most even one -- no short tail block (the fused QK^T + softmax runs a short block at about half its rate)
ROW_BLOCKS_BALANCED = False


# _balanced_row_blocks: of the tied splits, the one with the most rows on whole-grid P @ V plans before the most even one
ROW_BLOCKS_FULL_GRID = True


def _balanced_row_blocks(batch, m, n_t, step, grid):
    plans = {}

    def plan(t):
        if t not in plans:
            plans[t] = _mcast_plan(batch, t, n_t, grid) if t % 3 == 0 else None
        return plans[t]

    for n in range(-(-m // step), min(m, -(-m // step) + 1) + 1):
        found = []

        def rec(rem, k, cur):
            if k == 1:
                if 0 < rem <= step and (not cur or rem <= cur[-1]) and plan(rem) is not None:
                    found.append(cur + [rem])
                return
            for b in range(min(step, rem - 3 * (k - 1)), 0, -1):
                if (cur and b > cur[-1]) or plan(b) is None:
                    continue
                rec(rem - b, k - 1, cur + [b])

        rec(m, n, [])
        if found:
            full = grid.x * grid.y
            cost = lambda s: (  # noqa: E731
                max(plan(t)[0] * plan(t)[4] for t in s),
                sum(plan(t)[3] for t in s),
                # ROW_BLOCKS_FULL_GRID: then the most rows on blocks whose P @ V plan takes the whole grid
                -sum(t for t in s if plan(t)[1] * plan(t)[2] * plan(t)[3] == full) if ROW_BLOCKS_FULL_GRID else 0,
                max(s) - min(s),
            )
            return min(found, key=cost)
    return None


def _row_blocks(B, H, Sq, D, step):
    """attention.ROW_BLOCKS_FN: the fewest query row blocks of at most step rows (whole tiles) whose every size the
    hi-only multicast P @ V (limb_bmm._mcast_plan) can take, the largest leading block size first; None when no
    split works (the attention's own step blocks)."""
    if Sq % 32 or step % 32 or D % 32:
        return None
    grid = _ROW_GRID
    if grid is None:
        return None
    m, n_t = Sq // 32, D // 32
    ok = lambda t: _mcast_plan(B * H, t, n_t, grid) is not None  # noqa: E731
    if ROW_BLOCKS_BALANCED:
        blocks = _balanced_row_blocks(B * H, m, n_t, step // 32, grid)
        if blocks is not None:
            out, r0 = [], 0
            for t in blocks:
                out.append((r0, r0 + 32 * t))
                r0 += 32 * t
            return out
    best = None
    for b in range(step // 32, 0, -1):
        sizes = [b] * (m // b) + ([m % b] if m % b else [])
        if all(ok(t) for t in set(sizes)) and (best is None or len(sizes) < len(best)):
            best = sizes
    if best is None:
        return None
    blocks, r0 = [], 0
    for t in best:
        blocks.append((r0, r0 + 32 * t))
        r0 += 32 * t
    return blocks


# q / k reach the fused QK^T + softmax as bf16 casts (their hi limbs) without the lo limbs split_bf16 also writes
QK_HI_CAST = True
# and k's cast made once per attention (in DRAM) and shared by its query row blocks, not made again per block
QK_HI_CAST_SHARE = True
_KH_SHARED = [None, None]  # (k, its bf16 cast) of the attention whose row blocks are running


def _kh_release():
    """attention.ROW_BLOCKS_END_FN: the shared cast of k freed with its attention's row blocks (allocated and freed
    within the same attention, so a trace capture never keeps it)."""
    if _KH_SHARED[1] is not None:
        ttnn.deallocate(_KH_SHARED[1])
    _KH_SHARED[0] = _KH_SHARED[1] = None


def _qk_softmax(q, k, mask_add, split_mem):
    """attention.QK_SOFTMAX_FN: q / k's bf16 hi limbs into fused_qk_softmax_rows, or None (their limbs re-registered
    for the separate QK^T)."""
    from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import _precise as _tr_precise

    if not (
        EXACT_QK_TERMS == 1
        and EXACT_QK_LANES == 1
        and EXACT_QK_FIDELITY == ttnn.MathFidelity.LoFi
        and len(_tr_precise.PATTERNS) == 1
        and _tr_precise.EXACT_QK_FN is _exact_qk
        and not MCAST_LIMB_BMM_A_LO
    ):
        return None
    lmem = ttnn.L1_MEMORY_CONFIG if _tr_precise.EXACT_QK_LIMBS_L1 else None
    if QK_P_L1_ROWS and int(q.shape[2]) > QK_P_L1_ROWS:  # a longer row block's P goes to DRAM
        split_mem = ttnn.DRAM_MEMORY_CONFIG
    pre = _tr_precise._PRESPLIT
    if QK_HI_CAST and id(q) not in pre and id(k) not in pre:  # the fused QK^T reads the hi limbs only: cast them
        kw = {"memory_config": lmem} if lmem is not None else {}
        qh = ttnn.typecast(q, ttnn.bfloat16, **kw)
        if QK_HI_CAST_SHARE:
            if _KH_SHARED[0] is not k:  # a new attention's k: the previous one's cast freed, this one's made once
                if _KH_SHARED[1] is not None:
                    ttnn.deallocate(_KH_SHARED[1])
                _KH_SHARED[0] = k
                _KH_SHARED[1] = ttnn.typecast(k, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            kh = _KH_SHARED[1]
        else:
            kh = ttnn.typecast(k, ttnn.bfloat16, **kw)
        res = _softmax_rows.fused_qk_softmax_rows(qh, kh, mask_add, split_mem)
        ttnn.deallocate(qh)
        if res is not None and PV_SCALE_FUSED and res[2] is not None:
            p, parts, r = res
            _PV_SCALE[id(parts[0])] = r  # the P @ V scales its rows (the caller's separate multiply skipped)
            res = (p, parts, None)
        if not QK_HI_CAST_SHARE:
            ttnn.deallocate(kh)
        if res is not None:
            return res
        if QK_HI_CAST_SHARE:  # declined: nothing shares the cast
            _kh_release()
    tried = QK_HI_CAST and id(q) not in pre and id(k) not in pre  # (before the splits pop the presplits)
    qp = _tr_precise.split_bf16(q, lmem)
    kp = _tr_precise.split_bf16(k, lmem)
    res = None if tried else _softmax_rows.fused_qk_softmax_rows(qp[0], kp[0], mask_add, split_mem)
    if res is not None and PV_SCALE_FUSED and res[2] is not None:  # the P @ V scales its rows here too
        p, parts, r = res
        _PV_SCALE[id(parts[0])] = r
        res = (p, parts, None)
    if res is None:
        _tr_precise.register_split(q, qp)
        _tr_precise.register_split(k, kp)
    return res


def _exact_qk(pa, pb, lanes_per_pattern):
    """The transformer's exact-lane QK^T: three patterns + median as fused_exact_qk, one pattern as fused_lane_bmm."""
    if len(lanes_per_pattern) == 1:
        return fused_lane_bmm(
            pa,
            pb,
            lanes_per_pattern[0],
            True,
            ttnn.DRAM_MEMORY_CONFIG,
            EXACT_QK_FIDELITY,
            EXACT_QK_LANES,
            EXACT_QK_TERMS,
        )
    return fused_exact_qk(pa, pb, lanes_per_pattern)


# where fused_limb_bmm declines (its K does not fit one core's buffers: the 1024 x 1024 P @ V, K = 300 / 303 tiles),
# the three limb products as stock batched matmuls on ttnn's 2-D multicast layout with a wide K block (_mcast_limb_bmm)
# instead of the default config's in0_block_w = 1 (one multicast round per K tile)
MCAST_LIMB_BMM = True
# before that, one C++ program (limb_bmm.fused_limb_bmm_mcast): a read once, b multicast once per group of cores
# sharing a batch item, all three products in one float32 DEST accumulator per output tile
FUSED_LIMB_BMM_MCAST = True
# with a narrow N (the attention's P @ V, D = 128: 4 of the 8 grid columns) ah @ bh and ah @ bl as one product against
# [bh | bl]: twice the grid columns and one read of ah
MCAST_LIMB_BMM_PAIR_N = True
# the FF GELU output reaches its down projection as the bf16 hi limb only (limb_split.fused_gelu_hi_bf16): the lo
# limb is never written and the down projection's limb linear runs hi @ w only
FF_GELU_HI_ONLY = True
# and the GELU applied in the FF up projection's fused limb linear (gelu_out: bf16 hi straight from DEST), not a pass
FF_UP_GELU = True


def _divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def _mcast_config(m_t, k_t, n_t, grid):
    """The hand-written 2-D multicast config of _mcast_limb_bmm for an [m_t, k_t] x [k_t, n_t] tile product, or None:
    M over the grid rows, N over the columns, each multicast round carrying up to 12 K tiles."""
    pm = -(-m_t // grid.y)
    pn = -(-n_t // grid.x)
    if m_t % pm or n_t % pn:
        return None
    # in0 / in1 double-buffered bf16 blocks + the float32 output / partials
    ibw = max(
        d for d in _divisors(k_t) if d <= 12 and (2 * pm * d + 2 * d * pn) * 2048 + 2 * pm * pn * 4096 <= 256 * 1024
    )
    sw = max(d for d in _divisors(pn) if d <= 4)
    sh = max(d for d in _divisors(pm) if d * sw <= 4)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(grid.x, grid.y),
        in0_block_w=ibw,
        out_subblock_h=sh,
        out_subblock_w=sw,
        out_block_h=pm,
        out_block_w=pn,
        per_core_M=pm,
        per_core_N=pn,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
    )


# the last [bh | bl] made by _paired_b: (bh, bl, concat), kept while the same limbs come back
_PAIRED_B = []


def _paired_b(bh, bl):
    """[bh | bl] along N, made once per (bh, bl): every query row block of an attention multiplies the same V limbs,
    so the concat is reused across the blocks (the previous pair's is freed when new limbs arrive)."""
    if _PAIRED_B and _PAIRED_B[0][0] is bh and _PAIRED_B[0][1] is bl:
        return _PAIRED_B[0][2]
    if _PAIRED_B:
        _free(_PAIRED_B.pop()[2])
    b2 = ttnn.concat([bh, bl], dim=-1)
    _PAIRED_B.append((bh, bl, b2))
    return b2


def _mcast_limb_bmm(ah, al, bh, bl):
    """(ah @ bh + ah @ bl) + al @ bh in float32 as stock batched matmuls on a hand-written
    MatmulMultiCoreReuseMultiCastProgramConfig (_mcast_config). With MCAST_LIMB_BMM_PAIR_N and a narrow N, ah @ bh and
    ah @ bl run as ONE product against [bh | bl] (twice N: twice the grid columns, ah read once) whose halves are then
    added -- the same products and adds. None when the shapes do not fit it."""
    a_s, b_s = [int(v) for v in ah.padded_shape], [int(v) for v in bh.padded_shape]
    if len(a_s) < 3 or a_s[:-2] != b_s[:-2] or a_s[-1] != b_s[-2]:
        return None
    m_t, k_t, n_t = a_s[-2] // 32, a_s[-1] // 32, b_s[-1] // 32
    grid = ah.device().compute_with_storage_grid_size()
    pc = _mcast_config(m_t, k_t, n_t, grid)
    if pc is None:
        return None
    pc2 = _mcast_config(m_t, k_t, 2 * n_t, grid) if MCAST_LIMB_BMM_PAIR_N and 2 * n_t <= grid.x else None
    from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import _precise as _tr_precise

    cfg = _tr_precise.precise_config()
    mm = lambda p, q, c=pc: ttnn.matmul(
        p, q, program_config=c, compute_kernel_config=cfg, dtype=ttnn.float32
    )  # noqa: E731
    if pc2 is not None:
        y2 = mm(ah, _paired_b(bh, bl), pc2)
        y_s = [int(v) for v in y2.shape]  # logical: the slices match the separate products' shapes
        w = y_s[-1] // 2
        hh = ttnn.slice(y2, [0] * len(y_s), y_s[:-1] + [w])
        hl = ttnn.slice(y2, [0] * (len(y_s) - 1) + [w], y_s)
    else:
        y2 = None
        hh, hl = mm(ah, bh), mm(ah, bl)
    s = ttnn.add(hh, hl)
    _free(hh, hl, y2)
    lh = mm(al, bh)
    y = ttnn.add(s, lh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    _free(s, lh)
    return y


# fused_limb_bmm_mcast (the 1024 x 1024 attention P @ V) with P's lo limb product al @ bh; False: dropped -- P in
# [0, 1], its lo limb ~2^-9 of it: the P @ V of bf16 P (as stock attention), V still as two limbs
MCAST_LIMB_BMM_A_LO = False
# and V's lo limb product ah @ bl (False: dropped, bl not multicast -- bf16 P @ bf16 V, as stock attention)
MCAST_LIMB_BMM_B_LO = False
# the hi-only (row-blocked) P @ V writes its float32 output to L1 while it is at most this many bytes (0: DRAM)
PV_OUT_L1_BYTES = 8 * 1024 * 1024
# the deferred softmax normalisation (QK_DEFER_NORM's 1 / den) applied inside the hi-only multicast P @ V (its output
# rows scaled before they are written, to DRAM) instead of a separate ttnn.multiply of the P @ V output
PV_SCALE_FUSED = False
# the fused-scale P @ V's output in L1 while it is at most this many bytes (0: DRAM)
PV_SCALED_OUT_L1_BYTES = 8 * 1024 * 1024
_PV_SCALE = {}  # id(P's hi limb) -> its rows' 1 / den, from _qk_softmax to _limb_matmul
# the attention's row blocks: each fused-scale P @ V writes its rows in place into one [B, H, Sq, D] output (the
# stub's ROW_OUT_FN target (o, row0)) instead of its own tensor + a concat of the blocks
PV_ROWS_IN_PLACE = True
_PV_OUT_ROWS = [None]


def _set_pv_out_rows(target):
    _PV_OUT_ROWS[0] = target


def _limb_matmul(ah, al, bh, bl):
    """_precise.MATMUL_FN: fused_limb_bmm, else (MCAST_LIMB_BMM) _mcast_limb_bmm, else None (the stub's ttnn ops)."""
    if al is ah or bl is bh:  # hi-only limbs ((hi, hi)): only the matching lo-free multicast product is exact
        if (al is ah and MCAST_LIMB_BMM_A_LO) or (bl is bh and MCAST_LIMB_BMM_B_LO):
            raise RuntimeError("hi-only limbs reached a P @ V configured to read the lo limb")
        mem = ttnn.DRAM_MEMORY_CONFIG
        scale = _PV_SCALE.pop(id(ah), None)
        if scale is not None:
            if PV_SCALED_OUT_L1_BYTES:  # the scaled output (the row blocks' concat input) in L1 while it fits
                out_bytes = 4 * math.prod([int(d) for d in ah.padded_shape][:-1]) * int(bh.padded_shape[-1])
                mem = ttnn.L1_MEMORY_CONFIG if out_bytes <= PV_SCALED_OUT_L1_BYTES else mem
            y = fused_limb_bmm_mcast(
                ah, al, bh, bl, mem, MCAST_LIMB_BMM_A_LO, MCAST_LIMB_BMM_B_LO, scale=scale, out_rows=_PV_OUT_ROWS[0]
            )
            if y is None:
                raise RuntimeError("a fused-scale P @ V the multicast kernel declined")
            ttnn.deallocate(scale)
            return y
        if PV_OUT_L1_BYTES:  # its float32 output in L1 while it fits (the deferred 1 / den scale reads it there)
            out_bytes = 4 * math.prod([int(d) for d in ah.padded_shape][:-1]) * int(bh.padded_shape[-1])
            mem = ttnn.L1_MEMORY_CONFIG if out_bytes <= PV_OUT_L1_BYTES else mem
        y = fused_limb_bmm_mcast(ah, al, bh, bl, mem, MCAST_LIMB_BMM_A_LO, MCAST_LIMB_BMM_B_LO)
        if y is None:
            raise RuntimeError("hi-only limbs reached a P @ V that reads the lo limb")
        return y
    y = fused_limb_bmm(ah, al, bh, bl, ttnn.DRAM_MEMORY_CONFIG)
    if y is None and FUSED_LIMB_BMM_MCAST:
        y = fused_limb_bmm_mcast(ah, al, bh, bl, ttnn.DRAM_MEMORY_CONFIG, MCAST_LIMB_BMM_A_LO, MCAST_LIMB_BMM_B_LO)
    if y is None and MCAST_LIMB_BMM:
        y = _mcast_limb_bmm(ah, al, bh, bl)
    return y


def _dp_sharded(device, t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
    """Host input -> device, dim 0 (the batch) split over the DP mesh axis, replicated over the TP axis."""
    dims = [None, None]
    dims[DP_AXIS] = 0
    mapper = ttnn.ShardTensor2dMesh(device, mesh_shape=tuple(device.shape), dims=tuple(dims))
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=device, mesh_mapper=mapper)


def to_host(t):
    """Replicated device tensor -> torch (device 0's copy)."""
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


# txt_in's limb-sum epilogue over the prompt / negative pair writes each item to its own tensor (no ttnn.slice of the
# pair's output)
TXT_PAIR_SPLIT_SUM = True
_SUM_SPLIT = [0]  # set around the pair's embed_txt: the items' row counts the fused limb sum splits its output into


class PreparedInputs:
    """Device-resident encoded inputs for one batched image_edit call (uploaded once, outside the forward)."""


def _one_row_limb_linear(hi, lo, w, bias_rows):
    """fused_limb_linear + bias for limbs of a single tile row with K < N (the timestep MLP's linear_1), its output
    columns split over the grid columns (wide_groups); None for any other shape."""
    if lo is None or math.prod(int(d) for d in list(hi.padded_shape)[:-1]) != 32:
        return None
    if int(w.padded_shape[-2]) >= int(w.padded_shape[-1]):
        return None
    return fused_limb_linear(
        hi, lo, w, ttnn.L1_MEMORY_CONFIG, wide_groups=True, bias_rows=bias_rows, chunk_tiles=128, full_dest=True
    )


def _limb_linear_config(x, w):
    """_te_attention._block_config for x @ w with K < N. Else ttnn's own pick, on the full core grid when x's
    sequences have fewer row tiles than the grid has rows (the text-token projections: 128 x 3072 x 384 6.8 ->
    3.5 ms; on the 512-row image ones the full grid measured slower, 23.1 -> 30.9 ms)."""
    if int(w.shape[-2]) < int(w.shape[-1]):
        return _te_attention._block_config(x, w)
    grid = _te_attention.LINEAR_CORE_GRID
    return grid if grid is not None and int(x.shape[-2]) // 32 < grid.y else None


def _qk_rms(x, w, eps, mem):
    """The transformer's q / k RMSNorm through rms_rows.fused_rms_norm (bit-identical to its six-op chain) where
    the shapes fit: float32 TILE interleaved x [B, H, S, D] (D tile aligned, S unpadded) and w [1, 1, 1, D] or a
    per-row [1, 1, S, D] table; None otherwise (the caller runs the chain)."""
    if len(x.shape) != 4 or len(w.shape) != 4 or x.is_sharded() or w.is_sharded():
        return None
    if any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT for t in (x, w)):
        return None
    D, S = int(x.shape[-1]), int(x.shape[-2])
    if D % 32 or int(x.padded_shape[-1]) != D or list(w.shape)[:2] != [1, 1] or int(w.shape[-1]) != D:
        return None
    if int(w.shape[-2]) != 1 and (int(w.shape[-2]) != S or S % 32 or int(x.padded_shape[-2]) != S):
        return None
    return fused_rms_norm(x, w, eps, mem)


class QwenImageEditTT:
    """Resident TT pipeline. Build with build_pipeline()."""

    def __init__(
        self,
        device,
        hf_pipe,
        layers=None,
        vision_encode_layers=None,
        text_encode_layers=None,
        denoise_layers=None,
        cfg: EditConfig | None = None,
        precise_transformer: bool = True,
    ):
        self.device = normalize_mesh(device)
        self.hf = hf_pipe  # HF reference kept reachable: ground truth for section structure / depth
        self.cfg = cfg or EditConfig()
        self.batch_size = int(self.cfg.batch)  # images per image_edit call (what the trace hooks run)
        self.dp = tuple(device.shape)[DP_AXIS]  # denoise batch split (samples per column = B / dp)
        self.tp = tuple(device.shape)[TP_AXIS]  # transformer tensor parallelism
        self.tracker = InvocationTracker()
        pick = lambda v: layers if v is None else v  # noqa: E731
        t0 = time.time()
        self.text_encoder = TtQwenTextEncoder(
            device,
            hf_pipe.text_encoder,
            text_layers=pick(text_encode_layers),
            vision_layers=pick(vision_encode_layers),
            tracker=self.tracker,
        )
        self.vae = TtQwenVAE(device, hf_pipe.vae, tracker=self.tracker)
        from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import attention as _tr_attention

        # q/k/v (and the text stream's add_q/k/v) as one fused column-parallel weight per stream: one limb
        # linear pair reads the activation limbs and the weights once instead of three times
        _tr_attention.FUSED_QKV = True
        _tr_attention.TXT_QKV_DTYPE = ttnn.bfloat8_b  # the text stream's q/k/v weight (stock matmul) in bf8_b
        _tr_attention.TXT_QKV_HI_ONLY = True  # and from its activation's hi limb only (no lo @ w product)
        _tr_attention.TXT_OUT_DTYPE = ttnn.bfloat8_b  # the text stream's attention out weight (stock matmul) in bf8_b
        _tr_attention.TXT_OUT_HI_ONLY = True  # and from its input's hi limb only (no lo @ w product)
        # (its float32 partial stays in DRAM: the ring reduce_scatter's static CBs clash with an 18.5 MB L1 input)
        _tr_attention.TXT_OUT_L1_BYTES = 0
        _tr_attention.IMG_OUT_HI_ONLY = True  # the image attention out projection from the hi limb only, too
        from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import feed_forward as _tr_ff

        _tr_ff.TXT_UP_HI_ONLY = True  # the text FF up projection (stock matmuls at 1504 rows) from the hi limb only
        _tr_ff.TXT_DTYPE = ttnn.bfloat8_b  # and the text FF's weights (stock matmuls) in bf8_b
        _tr_ff.TXT_UP_FIDELITY = ttnn.MathFidelity.HiFi2  # and its up projection at HiFi2
        _tr_ff.TXT_DOWN_FIDELITY = ttnn.MathFidelity.HiFi2  # and its down projection
        _tr_attention.TXT_FIDELITY = ttnn.MathFidelity.HiFi2  # and the text q/k/v and attention out projections
        # an attention whose float32 logits pass 128 MB per device (a large image area: 2.2 GB at 1024 x 1024 and
        # batch 8) attends in query row blocks of at most that; at 256 x 256 and batch 32 they are whole
        _tr_attention.ATTEND_LOGITS_BYTES = (
            4608 * 4 * 3 * 9696 + 4096
        )  # 4608-row blocks at 1024 x 1024 (bf16 P in DRAM)
        _tr_attention.ATTEND_MERGE_TAIL = True  # the 480-row tail block folded into the last one (1248 rows)
        _tr_attention.V_HI_ONLY = not MCAST_LIMB_BMM_B_LO  # V's lo limb not made when the (row-blocked) P @ V drops it
        # the block stack's sharded weights (modulation) tilized on the host (see tt/upload.py)
        _tr_ccl.FROM_TORCH_FN = host_tiled_from_torch
        with _tr_ccl.tp_axis(TP_AXIS):  # TP=8 over mesh axis 0, replicated over axis 1 (see _ccl)
            self.transformer = TtQwenImageTransformer(
                device, hf_pipe.transformer, layers=pick(denoise_layers), tracker=self.tracker
            )
        # Precise transformer (see _stubs/_precise.py): 2-limb activations + exact-lane QK^T. Measured at
        # B=2, full depth: CFG noise PCC 0.99993 -> 0.9999956 per forward. Over the 50-step trajectory
        # that moved the worst samples' image PCC from 0.52-0.64 to 0.76 (sample 30) and from ~0.85 to
        # 0.988 (sample 25).
        from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import _precise as _tr_precise

        _tr_precise.ENABLED = bool(precise_transformer)
        # exact QK^T with its 3 terms x 8 lanes folded into K: 3 matmuls per attention instead of 72
        # matmuls + 69 float32 adds of the [Sq, Sk] logits (denoise trace 25.7 s -> 15.9 s, pcc 0.9587)
        _tr_precise.FOLD_LANES = True
        # and its three lane patterns + median as one C++ kernel (lane copies made per row block, each pattern
        # accumulated in DEST in the folded K order): no folded query operand, masks or [Sq, Sk] estimates
        _tr_precise.EXACT_QK_FN = _exact_qk
        _tr_precise.FALLBACK_LO_FIDELITY = ttnn.MathFidelity.HiFi2  # the text stream's stock lo @ w
        _tr_precise.SKIP_ZERO_LO = True  # and no lo @ w at all for a known-zero lo limb
        _tr_precise.EXACT_QK_LIMBS_L1 = True  # with q / k's limbs split straight into L1
        # one lane pattern (no median of three): the median only outvotes a rare power-of-two glitch
        _tr_precise.PATTERNS = ("strided",)
        # projections of one activation (q/k/v, ada-norm scale/shift) share its hi/lo split, and the image and
        # text queries share the joint K's folded operand and V's limbs
        _tr_precise.SHARE_SPLIT = True
        _tr_precise.FF_HIDDEN_L1 = True  # the FF hidden activation (25 MB fp32) is staged in L1 for its split
        from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import attention as _tr_attention

        _tr_attention.HEADS_INPUT_L1 = True  # the head split reads its input from L1
        _tr_attention.HEADS_BY_SLICES = True  # heads in/out by per-head slices, not a padded permute
        _tr_attention.MERGE_L1 = True  # the merge's per-head slices in L1
        _tr_attention.SPLIT_L1 = True  # and the merged rows in L1 until the two streams' rows are sliced out
        # each stream's out projection limbs split straight from the head-major attention output's rows instead
        _tr_attention.MERGE_SPLIT_FN = fused_split_merge_heads
        _tr_attention.MERGE_SPLIT_HI_ONLY = True  # structural: only the hi limb for the hi-only out projections
        # the image and text queries as one joint query block: one exact QK^T / softmax / P @ V per attention
        _tr_attention.JOINT_QUERIES = True
        # with the two streams' fused q/k/v outputs joined as [txt; img] rows first: one head split, norm and rope
        # over the joint rows instead of per stream + the q/k/v joins
        _tr_attention.JOINT_HEADS = True
        _tr_attention.ROPE_SWAP = True  # rope as x * [cos | cos] + swap(x) * [-sin | sin] on cached tables
        _tr_attention.ROPE_FN = fused_rope  # as one C++ kernel (no halves, swap or products written)
        # and q / k (only ever split into bf16 limbs by the exact QK^T) roped straight into those limbs: no float32
        # roped q / k written and no split program (rope_rows.fused_rope_split)
        _tr_attention.ROPE_SPLIT_FN = fused_rope_split
        _tr_precise.PRESPLIT_ANY_MEM = True
        _tr_attention.RMS_FN = _qk_rms  # and the q / k RMSNorm as the two rms_rows C++ programs
        # structural: the joint q / k's norm applied inside the RoPE + limb split program (no normalised float32 q / k)
        _tr_attention.RMS_ROPE_SPLIT_FN = fused_rms_rope_split
        # and each stream's own q / k norm + RoPE (1024 x 1024: no joint heads) as one program, float32 out
        _tr_attention.RMS_ROPE_FN = fused_rms_rope
        _rms_rows.RS_MEMORY_CONFIG = ttnn.L1_MEMORY_CONFIG  # with its row scale in L1 between them
        _tr_attention.NLP_SPLIT = True  # the joint q/k/v heads split by one nlp_create_qkv_heads tile copy
        # and q / k / v each written head-major straight from the two streams' projections by one C++ copy program
        # (joint_heads.fused_joint_heads), with no [txt; img] join
        _tr_attention.JOINT_HEADS_FN = fused_joint_heads
        _tr_attention.JOINT_HEADS_DIRECT = True  # and the q/k/v limb linears write those heads themselves (no copy)
        _tr_attention.SOFTMAX_L1 = True  # the softmax's float32 logits in L1, subtract / exp in place
        _tr_attention.QK_NORM_L1 = True  # the q / k norm and RoPE intermediates in L1
        _tr_attention.QK_ROPE_L1 = True  # and the normalised q / k and the RoPE products as well
        _tr_attention.SOFTMAX_FN = fused_softmax_rows  # and the whole softmax as one bit-identical C++ kernel
        if not MCAST_LIMB_BMM_A_LO:  # whose streamed rows' P lo limb is then not written (the P @ V never reads it)
            _tr_attention.SOFTMAX_FN = lambda s, m, mem, split_mem=None: fused_softmax_rows(
                s, m, mem, split_mem, hi_only=True
            )
        # writing P's bf16 limbs for P @ V straight from the softmax (no P round trip): -786 ms per 1024 request and a
        # clean 50-step PCC run (2026-11-17). Its variants that paired tiles per DEST acquire hung the e2e PCC run, so
        # the split tail stays unpaired
        _tr_attention.SOFTMAX_SPLIT = True
        if QK_SOFTMAX:
            _tr_attention.QK_SOFTMAX_FN = _qk_softmax
            _tr_attention.ROW_BLOCKS_FN = _row_blocks  # row blocks the hi-only multicast P @ V can take
            if PV_ROWS_IN_PLACE:  # each block's P @ V written straight into its rows of one output (no concat)
                _tr_attention.ROW_OUT_FN = _set_pv_out_rows
            global ROW_BLOCKS_BALANCED
            ROW_BLOCKS_BALANCED = True  # even row blocks (no short tail)
            _tr_attention.ROW_BLOCKS_END_FN = _kh_release  # QK_HI_CAST_SHARE's k cast freed after the blocks
            global _ROW_GRID
            _ROW_GRID = self.device.compute_with_storage_grid_size()
            _softmax_rows.QK_MIN_GROUP = 6  # k slice + row cache over 6 cores per row (the 4608-row blocks)
            _softmax_rows.QK_EXP_21F = True  # its exponentials as exp_21f (~3 float32 ulp)
            _softmax_rows.QK_DEFER_NORM = True  # P @ V of the unnormalised e, its output scaled by 1 / den
            _softmax_rows.QK_OUT_PAGES = 12  # its e written up to 6 tiles per flush
            from models.demos.qwen_image_edit.tt import limb_bmm as _limb_bmm

            _limb_bmm.MCAST_FIDELITY = ttnn.MathFidelity.LoFi  # the P @ V at LoFi
            _limb_bmm.MCAST_SENDERS = 2  # its V stream from two sender cores per group (even / odd chunks)
            global PV_SCALE_FUSED
            PV_SCALE_FUSED = True  # that scaling inside the P @ V kernel, not a separate multiply
            _softmax_rows.QK_XCACHE = True  # x = s + mask cached once (no second mask add, a lighter max pass)
            _softmax_rows.QK_ESUM = True  # one float32 partial sum cached per exp group (not each e)
            _softmax_rows.QK_SUM_LAG = True  # a row's sum exchange finished after the next row's s (latency hidden)
            _softmax_rows.QK_EXP_FOLD = True  # each exp group's e + partial sum in one SFPU pass
            _softmax_rows.QK_EXP_BIAS = True  # exp in bias form (127 - mx / ln2 per row): one FMA, one-sided clamp
            _softmax_rows.QK_MAX_FOLD = True  # max pass: 3 tiles per SFPU pass
            _softmax_rows.QK_SUM_ACC = True  # exp partial sums by packer L1 accumulation into one tile
            _softmax_rows.QK_E_DTYPE = ttnn.bfloat8_b  # e (P) written as bfloat8_b: half the P bytes P @ V reads
        # the transformer's exact fp32 TP reduce gathers, slices and adds each token chunk in L1
        _tr_ccl.L1_GATHER_BYTES = 48 * 1024 * 1024
        _tr_ccl.L1_GATHER_INPUT = True  # and each chunk's own partial is staged in L1 for the gather
        _tr_ccl.GATHER_SUM_FN = fused_block_sum  # and its 8 gathered partials summed in one C++ pass
        # where the tokens split into whole tiles per device (else the batch splits evenly): all_to_all + local
        # float32 adds + all_gather instead of gathering every partial
        _tr_ccl.A2A_REDUCE = True
        _tr_ccl.A2A_SUM_L1 = True  # with its per-source slices and their sum in L1
        # and the text stream's plain reduces (1504 rows: no whole-tile row split) split over the 3072 features
        _tr_ccl.A2A_WIDTH = True
        _tr_ccl.A2A_TOPOLOGY = ttnn.Topology.Ring  # the text stream's all_to_all the short way round the ring
        _tr_ccl.A2A_SUM_FN = fused_block_sum  # the local sum of the n source blocks as one C++ kernel
        # and with the row-parallel layer's bias added in that same pass (before the all_gather, not after it)
        _tr_ccl.A2A_SUM_BIAS_FN = fused_block_sum_bias
        # and the blocks' gated residual updates r + g * reduce on each device's 1/8 token slice before the gather
        _tr_ccl.GATED_RESIDUAL = True
        _tr_ccl.A2A_GATED_SUM_FN = fused_block_sum_gated  # with the local sum, bias and update as one C++ program
        _tr_ccl.A2A_RECV_L1_BYTES = 32 * 1024 * 1024  # the text stream's received partials (25 MB) in L1
        _tr_ccl.A2A_FN = fabric_all_to_all  # the image stream's all_to_all itself as a C++ fabric kernel
        # structural: the image stream's all_to_all + block sum as one ring reduce_scatter (less link traffic)
        _tr_ccl.A2A_RS_FN = ring_reduce_scatter
        # and the text stream's feature-split reduce likewise (its scattered 1/8 sum straight into L1)
        _tr_ccl.A2A_RS_WIDTH_FN = ring_reduce_scatter
        _tr_ccl.A2A_SKIP_ONE_SUM = True  # its scattered sum gathered as is (no one-block copy pass)
        _tr_ccl.A2A_WIDTH_BIAS = True  # and a bias added on that 1/8 slice before the gather, not on the full sum after
        # the image stream stays each device's token slice between the blocks' updates: its LN + modulation runs on
        # the slice and only the modulated activation's bf16 limbs are gathered, not the float32 residual
        _tr_ccl.KEEP_SLICES = True
        # the precise paths' float32 -> (hi, lo) bf16 splits as one C++ kernel pass (transformer + text encoder)
        _tr_precise.SPLIT_FN = fused_split_bf16
        _te_attention.SPLIT_FN = fused_split_bf16
        # the FF GELU fused into its down projection's split; the down projection gets the bf16 hi limb only
        # (a persistent known-zero lo: hi @ w, half the limb bytes and products)
        _tr_precise.GELU_SPLIT_FN = fused_gelu_hi_bf16 if FF_GELU_HI_ONLY else fused_gelu_split_bf16
        if FF_GELU_HI_ONLY and FF_UP_GELU:
            # the GELU in the FF up projection's own pass: its output is the bf16 hi limb, no float32 round trip
            _tr_precise.FF_UP_GELU = True
            _tr_precise.ZERO_LO_FN = zero_lo
        # the transformer's wide-output limb linears (K < N: attention out, FF up, ada-norm) on the text encoder's
        # full-grid 2-D multicast block configs. Long-K narrow-N ones (q/k/v, FF down) stay on ttnn's pick, on
        # the full grid for short activations: there the 2-D blocks measured slower (512 x 3072 x 384: 23.1 ->
        # 41.8 ms)
        _tr_precise.LINEAR_PC_FN = _limb_linear_config
        # and their limb products' sum + float32 bias add as one C++ kernel pass (same adds, same order)
        # (txt_in over the prompt / negative pair: the two items written as their own tensors, _SUM_SPLIT)
        _tr_precise.LINEAR_SUM_BIAS_FN = lambda a, b, bias_rows: (
            _SUM_SPLIT[0] and fused_sum_bias(a, b, bias_rows, ttnn.DRAM_MEMORY_CONFIG, split=_SUM_SPLIT[0])
        ) or fused_sum_bias(a, b, bias_rows, ttnn.DRAM_MEMORY_CONFIG)
        # limb linears as one C++ program: both limbs' products accumulated in the float32 DEST from one multicast
        # stream of the weight (long-K ones, K >= N: whole output rows per core; wide ones, K < N: each grid column
        # its own slice of the output columns)
        # every one as whole output rows per core from one weight stream: the wide ones' (K < N: attention out, FF
        # down) per-grid-column groups measured 2x slower for the same work (512 x 1536 x 3072: 8.5 vs FF up's 4.1 ms)
        # in up to 256 KB weight chunks: a quarter of the sender / receivers handshakes of 64 KB ones
        from models.demos.qwen_image_edit.tt import limb_linear as _limb_linear

        _limb_linear.PAD_UNITS = True  # every compute grid row, the last round's surplus cores on padding units
        _limb_linear.HI_ONLY_BLOCK = True  # and their products as one matmul_block per K tile
        _limb_linear.WEIGHT_STATIONARY = True  # and (short K) the weight streamed once per core, not once per unit
        # the text q/k/v (bf8_b weight, hi-only, bias) at the stock path's text fidelity, bias added in the same pass
        _limb_linear.BF8_W_FIDELITY = ttnn.MathFidelity.HiFi2
        _limb_linear.BF8_GROUPS = 4  # and (K < N: the text FF down) its columns over 4 two-column groups, 8 senders
        _limb_linear.BF8_GROUPS_WSTAT_BYTES = 640 * 1024  # each group's weight slice streamed once (4-column blocks)
        _limb_linear.HI_ONLY_WIDE = True  # hi-only, no-bias calls: 8-column output blocks (all DEST tiles to hi)
        _tr_precise.LIMB_LINEAR_FN = lambda hi, lo, w: fused_limb_linear(
            hi, lo, w, ttnn.DRAM_MEMORY_CONFIG, wide_groups=False, chunk_tiles=128, full_dest=True, senders=2
        )
        # and a column-parallel one's float32 bias added in that same pass (no separate bias add over the output)
        # a one-tile-row one (the timestep MLP's, no whole rows to deal over the grid) takes the grid-column groups
        _tr_precise.LIMB_LINEAR_BIAS_FN = lambda hi, lo, w, bias_rows: fused_limb_linear(
            hi,
            lo,
            w,
            ttnn.DRAM_MEMORY_CONFIG,
            wide_groups=False,
            bias_rows=bias_rows,
            chunk_tiles=128,
            heads_out=_tr_precise.HEADS_OUT,
            full_dest=True,  # 8 float32 DEST tiles: 4-column output blocks
            # two weight sender cores alternating chunks: twice the weight stream rate (the text encoder's short
            # limb linears measured slower with them: text_encode +33 ms)
            senders=2,
            gelu_out=_tr_precise.GELU_OUT,  # the FF up projection's GELU applied in this pass (bf16 hi output)
        ) or _one_row_limb_linear(hi, lo, w, bias_rows)
        _tr_precise.MATMUL_PRODUCTS_L1 = True  # the attention P @ V limb products and their partial sum in L1
        _tr_precise.MATMUL_A_L1 = True  # and P's bf16 limbs split straight into L1 for them
        # and the three limb products + two adds as one kernel over the full grid (P's rows read once per row block)
        _tr_precise.MATMUL_FN = _limb_matmul
        from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import encoder_stack as _tr_stack

        _tr_stack.SKIP_SAME_CAST = True  # no float32 -> float32 copy of the modulated activations
        _tr_stack.SHARE_TEMB_LIMBS = True  # temb's SiLU + L1 limbs once per forward, shared by every block
        # stacked [hi; lo], so each modulation linear (B rows: too few for the fused limb linear) is one matmul that
        # reads its weight once instead of one per limb
        _tr_stack.STACK_TEMB_LIMBS = True
        # both limbs in one tile row (B <= 16) and the products' sum + bias as one face-sum pass over that tile row
        _tr_precise.FACE_SUM_BIAS_FN = lambda y, rows, bias_rows: fused_face_sum_bias(
            y, rows, bias_rows, ttnn.DRAM_MEMORY_CONFIG
        )
        # the blocks' float32 LayerNorm + modulation as one C++ program (ln_rows: no float32 intermediates)
        _tr_stack.MODULATE_FN = fused_ln_modulate
        from models.demos.qwen_image_edit.tt import ln_rows as _ln_rows

        _ln_rows.ONEPASS = True  # its subtract / square / add chains and apply pass as single SFPU bodies
        _ln_rows.ONEPASS_HOIST = True  # its mean / variance loops' inits once per pass
        _ln_rows.ONEPASS_STATS = True  # and its mean / rsqrt(var + eps) from one pass (sums of x and x * x)
        _tr_stack.MODULATE_SPLIT = True  # writing its bf16 limbs (the q/k/v and FF-up inputs) instead of float32
        _tr_stack.TABLE_ROWS = True  # the modulation tables as [B, dim] rows the kernels index (no reshape per table)
        _tr_stack.MOD_GATHER_L1 = True  # with the modulation's gather in L1 while its tables are sliced out
        _tr_stack.GATHER_PACKED = True  # a sliced stream's limbs stacked in one tensor: one all_gather, not two
        _tr_stack.GATHER_HI_ONLY = True  # only the hi limb is gathered (half the bytes); the lo limb is zero
        _tr_stack.MODULATE_HI_ONLY = True  # and where only hi is read, the modulation does not write lo at all
        from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import timestep_embedding as _tr_temb

        _tr_temb.LIMBS_L1 = True  # the timestep MLP's activation limbs in L1
        # the denoise's on/off L1 placements as configured above: they are sized for the activations they were
        # measured on, so prepare() runs them from DRAM for a request whose activations exceed the staging budget
        self._denoise_l1_knobs = _l1_knobs(_tr_precise.__name__.rpartition(".")[0])
        self._exact_qk_limbs_l1 = bool(_tr_precise.EXACT_QK_LIMBS_L1)  # as configured (prepare re-gates it by size)
        tcfg = hf_pipe.transformer.config
        self._inner_dim = tcfg.num_attention_heads * tcfg.attention_head_dim
        self._head_dim = tcfg.attention_head_dim
        self._n_blocks = len(self.transformer.transformer_blocks)
        self._joint_heads = _tr_attention.JOINT_HEADS  # as configured above (prepare() gates it per request)
        self._ff_local = 4 * self._inner_dim // self.tp  # FF hidden per device
        self.build_seconds = time.time() - t0
        # repeated stacks (plain lists of same-typed elements), one per stage that owns one
        self.stacks = {
            "vision_encode": self.text_encoder.visual.blocks,
            "text_encode": self.text_encoder.text_model.layers,
            "denoise": self.transformer.transformer_blocks,
            "vae_encode": self.vae.encoder.down_blocks,
            "vae_decode": self.vae.decoder.up_blocks,
        }
        self._ts = {}  # per-stage resident trace inputs, keyed by stage name
        self._ts_stage = None  # the stage whose trace step ran last (_trace_state)
        self._trace_p = self._trace_p_key = None  # the trace inputs' PreparedInputs (_trace_prepared)
        self.trace_denoise = True  # replay one captured scheduler step for steps 1..N-1 (see _denoise_loop)
        # the prompt embeddings' txt_norm + txt_in run once per request, not in every step's cond / uncond pass
        self.hoist_txt = True

    # ------------------------------------------------------------------ input encoding / upload
    def encode(self, cfg: EditConfig | None = None, images=None, prompts=None, seeds=None) -> EncodedInputs:
        return encode_inputs(cfg or self.cfg, images=images, prompts=prompts, seeds=seeds)

    def prepare(self, enc: EncodedInputs) -> PreparedInputs:
        d = self.device
        p = PreparedInputs()
        p.enc = enc
        p.B = enc.latents.shape[0]
        p.cfg_scale = float(enc.cfg.true_cfg_scale)
        p.do_cfg = p.cfg_scale > 1.0 and enc.cfg.negative_prompt is not None
        # CFG_SPLIT: the denoise's rows are the 2 B (prompt, sample) pairs, repeated up to a multiple of the columns
        p.cfg_split = CFG_SPLIT and p.do_cfg and self.dp > 1 and p.B % self.dp != 0
        p.rows = -(-2 * p.B // self.dp) * self.dp if p.cfg_split else p.B
        assert p.rows % self.dp == 0, f"batch {p.B} must split evenly over the {self.dp} DP columns"
        p.B_local = p.rows // self.dp
        p.te = self.text_encoder.prepare(enc)
        p.vae_image = _replicated(d, enc.vae_image, ttnn.float32)
        p.latents = _replicated(d, enc.latents.to(torch.float32), ttnn.float32)  # (vae_decode trace input)
        # the denoise loop's initial noise: DP-split, or replicated when the columns split the CFG rows instead
        p.latents_dp = p.latents if p.cfg_split else _dp_sharded(d, enc.latents.to(torch.float32))
        p.S_lat = enc.latents.shape[1]
        # the denoise's L1 placements only while its largest staged activation (the image stream's float32 FF hidden
        # on one device: 25 MB at a 256 x 256 area and batch 32) fits DENOISE_L1_STAGING_BYTES; a larger area runs
        # them from DRAM (at 1024 x 1024 it is ~100 MB: the placements overflow L1)
        stage_l1 = p.B_local * 2 * p.S_lat * self._ff_local * 4 <= DENOISE_L1_STAGING_BYTES
        for mod, name in self._denoise_l1_knobs:
            setattr(sys.modules[mod], name, stage_l1)
        p.lat_h = 2 * (enc.height // 16)
        p.lat_w = 2 * (enc.width // 16)
        p.img_shapes = list(enc.img_shapes)
        ts = enc.timesteps.to(torch.float32)
        sig = enc.sigmas.to(torch.float32)
        p.num_steps = int(ts.numel())
        # per step: t / 1000 for every denoise row (DP-split like the rows), and the Euler step size
        p.timesteps = [_dp_sharded(d, torch.full((p.rows,), float(t) / 1000.0)) for t in ts.tolist()]
        p.dts = [_replicated(d, torch.full((1, 1, 1), float(sig[i + 1] - sig[i]))) for i in range(p.num_steps)]

        def joint_mask(m):
            if m is None:
                return None
            full = torch.cat([m.to(torch.float32), torch.ones(p.B, 2 * p.S_lat)], dim=1)
            return _dp_sharded(d, full.reshape(p.B, 1, 1, -1))

        # every joint mask below is 1 over its trailing 2 * S_lat image keys: the streamed softmax skips its add there
        _softmax_rows.MASK_ZERO_TAIL_COLS = 2 * p.S_lat
        p.joint_mask_cond = None if p.cfg_split else joint_mask(p.te.mask_cond)
        p.joint_mask_uncond = None if p.cfg_split else joint_mask(p.te.mask_uncond)
        # CFG_BATCH while the batched pass's float32 hidden activation on one device fits CFG_BATCH_ACT_BYTES (100 MB at
        # a 256 x 256 area and batch 32; ~400 MB at 1024 x 1024 and batch 8, where cond and uncond then run as two
        # passes and every denoise activation halves). CFG_SPLIT already gives each column one pass over its own rows.
        act = 2 * p.B_local * 2 * p.S_lat * self._inner_dim * 4
        p.cfg_batch = CFG_BATCH and not p.cfg_split and act <= CFG_BATCH_ACT_BYTES
        if not stage_l1:
            # the exact QK^T's q / k bf16 limbs (4 x [rows, heads, txt + img, D]) stay in L1 on their own while they fit
            # EXACT_QK_LIMBS_L1_BYTES, when the larger staged activations have gone to DRAM (~60 MB at 1024 x 1024)
            from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import _precise as _tr_precise

            rows = (2 if p.cfg_batch and p.do_cfg else 1) * p.B_local
            txt = max(n for n in (p.te.len_cond, p.te.len_uncond, 1) if n)
            s = -(-txt // 32) * 32 + 2 * p.S_lat
            heads = self._inner_dim // self._head_dim // self.tp
            limbs = 4 * rows * heads * s * self._head_dim * 2
            _tr_precise.EXACT_QK_LIMBS_L1 = self._exact_qk_limbs_l1 and limbs <= EXACT_QK_LIMBS_L1_BYTES
        # JOINT_HEADS while the blocks' joint-row (q, k) norm tables [1, 1, L + S, D] float32 (two per block per text
        # length the passes see) fit JOINT_NORM_TABLE_BYTES per device: ~43 MB at 256 x 256 (one batched length);
        # ~590 MB at 1024 x 1024, where the streams then take their heads / norms apart
        from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import attention as _tr_attention

        lens = {n for n in (p.te.len_cond, p.te.len_uncond if p.do_cfg else None) if n}
        lens = lens if p.do_cfg and not (p.cfg_batch or p.cfg_split) else {max(lens)}
        tables = self._n_blocks * 2 * sum(-(-n // 32) * 32 + 2 * p.S_lat for n in lens) * self._head_dim * 4
        _tr_attention.JOINT_HEADS = self._joint_heads and tables <= JOINT_NORM_TABLE_BYTES
        if p.do_cfg and (p.cfg_batch or p.cfg_split):
            # [cond; uncond] rows, every text padded to L = the longer text rounded up to whole tiles (0 = masked): the
            # blocks' [txt, img] concats and splits then fall on tile boundaries. CFG_BATCH: each DP column's samples'
            # cond rows then their uncond rows; CFG_SPLIT: _cfg_split_rows' order, split over the columns
            lc, lu = p.te.len_cond, p.te.len_uncond
            L = -(-max(lc, lu) // 32) * 32

            def padded(m, n):
                m = torch.ones(p.B, n) if m is None else m.to(torch.float32)
                return torch.cat([m, torch.zeros(p.B, L - n), torch.ones(p.B, 2 * p.S_lat)], dim=1)

            mc, mu = padded(p.te.mask_cond, lc), padded(p.te.mask_uncond, lu)
            if p.cfg_split:
                rows = [self._cfg_split_rows(p, mc, mu)]
            else:
                bl = p.B // self.dp
                rows = [t for c in range(self.dp) for t in (mc[c * bl : (c + 1) * bl], mu[c * bl : (c + 1) * bl])]
            p.cfg_len = L
            if _tr_attention.JOINT_HEADS:  # the blocks' joint-row norm tables for this [txt; img] length
                self.transformer.joint_norm_tables(L, 2 * p.S_lat)
            mask = torch.cat(rows, dim=0)
            p.joint_mask_cfg = _dp_sharded(d, mask.reshape(mask.shape[0], 1, 1, -1))
        return p

    @staticmethod
    def _cfg_split_rows(p, cond, uncond):
        """CFG_SPLIT's denoise rows from per-sample cond / uncond tensors ([B, ...] each, torch or device): row j is
        (cond if j % 2B < B else uncond) of sample j % B, for j < p.rows -- the 2 B pairs, repeated up to a multiple
        of the DP columns."""
        dev = isinstance(cond, ttnn.Tensor)
        cat = ttnn.concat if dev else torch.cat
        reps = -(-p.rows // (2 * p.B))
        out = cat([cond, uncond] * reps, dim=0)
        if reps * 2 * p.B == p.rows:
            return out
        if not dev:
            return out[: p.rows]
        shape = [int(s) for s in out.shape]
        cut = ttnn.slice(out, [0] * len(shape), [p.rows] + shape[1:])
        ttnn.deallocate(out)
        return cut

    # ------------------------------------------------------------------ stages (device only)
    def vision_encode(self, p):
        return self.text_encoder.encode_vision(p.te)

    def text_encode(self, p, img_emb):
        return self.text_encoder.encode_text(p.te, img_emb)

    def vae_encode(self, p):
        return self.vae.encode(p.vae_image)

    def rope(self, p, txt_len):
        return self.transformer.rope(p.img_shapes, txt_len)

    def dp_split(self, x):
        """Replicated device tensor -> this column's B/dp samples (dim 0 split over the DP axis)."""
        return ttnn.mesh_partition(x, dim=0, cluster_axis=DP_AXIS) if self.dp > 1 else x

    def dp_gather(self, x):
        """DP-split device tensor -> the whole batch on every chip (exact all_gather over the DP axis)."""
        if self.dp == 1:
            return x
        return ttnn.all_gather(x, dim=0, cluster_axis=DP_AXIS, num_links=1, topology=ttnn.Topology.Linear)

    def _step_txt(self, pe):
        """The denoise steps' text input: the prompt embeddings, or their txt_in(txt_norm(.)) when hoisted."""
        return self.transformer.embed_txt(pe) if self.hoist_txt else pe

    def _step_txt_pair(self, pe, neg):
        """_step_txt of the prompt and the negative embeddings ([B, Lp, C], [B, Ln, C]) as ONE embed_txt over both
        (the shorter zero-padded to the longer, batched along dim 0, then each sliced back to its own rows): txt_in's
        weight streamed once on twice the rows instead of twice; txt_norm / txt_in are per row, so the same values."""
        if not (TXT_PAIR and self.hoist_txt) or neg is None:
            return self._step_txt(pe), (self._step_txt(neg) if neg is not None else None)
        (b, lp, c), (bn, ln, cn) = ([int(d) for d in t.shape] for t in (pe, neg))
        if b != bn or c != cn or len(pe.shape) != 3:
            return self._step_txt(pe), self._step_txt(neg)
        L = max(lp, ln)
        pad = lambda t, n: t if n == L else ttnn.pad(t, [(0, 0), (0, L - n), (0, 0)], 0.0)  # noqa: E731
        both = ttnn.concat([pad(pe, lp), pad(neg, ln)], dim=0)
        # one item each: txt_in's epilogue writes each item's rows as its own tensor (no slices of the pair)
        _SUM_SPLIT[0] = (lp, ln) if (TXT_PAIR_SPLIT_SUM and b == 1) else 0
        try:
            y = self.transformer.embed_txt(both)
        finally:
            _SUM_SPLIT[0] = 0
        ttnn.deallocate(both)
        if isinstance(y, tuple):
            return y
        e = int(y.shape[-1])
        out = ttnn.slice(y, [0, 0, 0], [b, lp, e]), ttnn.slice(y, [b, 0, 0], [2 * b, ln, e])
        ttnn.deallocate(y)
        return out

    def denoise_step(self, p, i, latents, image_latents, pe, neg_pe, rope_c, rope_u, t=None, dt=None):
        """One FlowMatch-Euler step with true CFG on this column's B/dp samples (every tensor here is
        DP-split over mesh axis 1). t / dt default to step i's persistent buffers."""
        t = p.timesteps[i] if t is None else t
        dt = p.dts[i] if dt is None else dt
        x = ttnn.concat([latents, image_latents], dim=1)
        B, S = latents.shape[0], p.S_lat
        if p.cfg_split:
            # this column's CFG rows (latents and image latents replicated; pe = this column's texts, from
            # _denoise_inputs), one pass, then every row's noise prediction on every column
            xr = ttnn.mesh_partition(self._cfg_split_rows(p, x, x), dim=0, cluster_axis=DP_AXIS)
            ttnn.deallocate(x)
            out = self.transformer(xr, pe, t, rope_c, p.joint_mask_cfg, txt_embedded=self.hoist_txt)
            ttnn.deallocate(xr)
            out_s = ttnn.slice(out, [0, 0, 0], [p.B_local, S, out.shape[-1]])
            ttnn.deallocate(out)
            out = self.dp_gather(out_s)
            ttnn.deallocate(out_s)
            eps = ttnn.slice(out, [0, 0, 0], [B, S, out.shape[-1]])
            neg = ttnn.slice(out, [B, 0, 0], [2 * B, S, out.shape[-1]])
            ttnn.deallocate(out)
        elif p.do_cfg and p.cfg_batch:
            txt2, rope2 = self._cfg_inputs(p, pe, neg_pe)
            both = self.transformer(
                ttnn.concat([x, x], dim=0),
                txt2,
                ttnn.concat([t, t], dim=0),
                rope2,
                p.joint_mask_cfg,
                txt_embedded=self.hoist_txt,
            )
            eps = ttnn.slice(both, [0, 0, 0], [B, S, both.shape[-1]])
            neg = ttnn.slice(both, [B, 0, 0], [2 * B, S, both.shape[-1]])
            ttnn.deallocate(both)
        else:
            eps = self.transformer(x, pe, t, rope_c, p.joint_mask_cond, txt_embedded=self.hoist_txt)
            eps = ttnn.slice(eps, [0, 0, 0], [B, S, eps.shape[-1]])
        if p.do_cfg:
            if not (p.cfg_batch or p.cfg_split):
                neg = self.transformer(x, neg_pe, t, rope_u, p.joint_mask_uncond, txt_embedded=self.hoist_txt)
                neg = ttnn.slice(neg, [0, 0, 0], [B, S, neg.shape[-1]])
            comb = ttnn.add(neg, ttnn.multiply(ttnn.subtract(eps, neg), p.cfg_scale))
            cond_norm = ttnn.sqrt(ttnn.sum(ttnn.multiply(eps, eps), dim=-1, keepdim=True))
            comb_norm = ttnn.sqrt(ttnn.sum(ttnn.multiply(comb, comb), dim=-1, keepdim=True))
            eps = ttnn.multiply(comb, ttnn.divide(cond_norm, comb_norm))
        return ttnn.add(latents, ttnn.multiply(eps, dt))

    def _cfg_inputs(self, p, pe, neg_pe):
        """CFG_BATCH's step constants, built once per (pe, neg_pe): [pe; neg_pe] each zero-padded to p.cfg_len
        text rows (DP-split like them), and the RoPE tables for that length."""
        key = (id(pe), id(neg_pe))
        if getattr(p, "_cfg_key", None) != key:
            L = p.cfg_len

            def pad(t):
                n = int(t.shape[1])
                if n == L:
                    return t
                if CFG_PAD_TILED_L1 and t.layout == ttnn.TILE_LAYOUT:
                    return ttnn.pad(t, [(0, 0), (0, L - n), (0, 0)], 0.0, memory_config=ttnn.L1_MEMORY_CONFIG)
                z = ttnn.zeros((t.shape[0], L - n, t.shape[2]), dtype=t.dtype, layout=t.layout, device=self.device)
                return ttnn.concat([t, z], dim=1)

            parts = [pad(pe), pad(neg_pe)]
            p._cfg_txt = ttnn.concat(parts, dim=0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for t, src in zip(parts, (pe, neg_pe)):
                if t is not src:
                    ttnn.deallocate(t)
            p._cfg_rope = self.rope(p, L)
            p._cfg_key = key
        return p._cfg_txt, p._cfg_rope

    def _denoise_loop(self, p, n, latents, image_latents, pe, neg_pe, rope_c, rope_u, on_step=None):
        """The scheduler loop. Step 0 runs eagerly (it compiles every program the step uses); the step is
        then captured ONCE as a device trace over persistent (latents, t, dt) buffers and replayed for
        steps 1..n-1. Each replay is fed by device-to-device copies of that step's pre-uploaded t / dt
        and the previous step's output, so the loop never touches the host. self.trace_denoise=False
        runs every step eagerly (same ops, same order: the replay matches eager to PCC 1.0)."""
        if n <= 0:
            return latents
        latents = self.denoise_step(p, 0, latents, image_latents, pe, neg_pe, rope_c, rope_u)
        if on_step is not None:
            on_step(0, latents)
        if n == 1 or not self.trace_denoise:
            for i in range(1, n):
                latents = self.denoise_step(p, i, latents, image_latents, pe, neg_pe, rope_c, rope_u)
                if on_step is not None:
                    on_step(i, latents)
            return latents
        d = self.device
        lat_buf = latents
        t_buf = ttnn.clone(p.timesteps[1])
        dt_buf = ttnn.clone(p.dts[1])
        tid = ttnn.begin_trace_capture(d, cq_id=0)
        out = self.denoise_step(p, 1, lat_buf, image_latents, pe, neg_pe, rope_c, rope_u, t=t_buf, dt=dt_buf)
        ttnn.end_trace_capture(d, tid, cq_id=0)
        try:
            for i in range(1, n):
                if i > 1:
                    ttnn.copy(out, lat_buf)
                    ttnn.copy(p.timesteps[i], t_buf)
                    ttnn.copy(p.dts[i], dt_buf)
                ttnn.execute_trace(d, tid, cq_id=0, blocking=False)
                if on_step is not None:
                    on_step(i, out)
            result = ttnn.clone(out)
        finally:
            ttnn.release_trace(d, tid)
        for t in (t_buf, dt_buf, lat_buf, out):
            ttnn.deallocate(t)
        return result

    def vae_decode(self, p, latents):
        return self.vae.decode(latents, p.lat_h, p.lat_w, max_batch=STAGE_MAX_BATCH.get("vae_decode"))

    # ------------------------------------------------------------------ the chain
    def _denoise_inputs(self, p, pe, neg_pe, image_latents):
        """The denoise loop's step inputs from the encoders' replicated outputs -> (pe, neg, image latents, rope_c,
        rope_u); pe / neg / image_latents are consumed. The batch is split over mesh axis 1 (DP), the transformer is TP
        over axis 0. CFG_SPLIT: pe is this column's rows' texts (cond / uncond, each zero-padded to p.cfg_len), neg is
        None, the image latents stay replicated and rope_c is the tables for p.cfg_len."""
        if p.cfg_split:
            pe_s, neg_s = self._step_txt_pair(pe, neg_pe)
            _free(*(t for t, s in ((pe, pe_s), (neg_pe, neg_s)) if s is not t))
            L = p.cfg_len

            def pad(t):
                n = int(t.shape[1])
                return t if n == L else ttnn.pad(t, [(0, 0), (0, L - n), (0, 0)], 0.0)

            parts = [pad(pe_s), pad(neg_s)]
            rows = self._cfg_split_rows(p, *parts)
            _free(*{id(t): t for t in parts + [pe_s, neg_s]}.values())
            txt = ttnn.mesh_partition(rows, dim=0, cluster_axis=DP_AXIS)
            ttnn.deallocate(rows)
            return txt, None, image_latents, self.rope(p, L), None
        rope_c = self.rope(p, pe.shape[1])
        rope_u = self.rope(p, neg_pe.shape[1]) if neg_pe is not None else None
        split = [self.dp_split(t) if t is not None else None for t in (pe, neg_pe, image_latents)]
        pe_l, neg_l, img_lat_l = split
        _free(*(t for t, s in zip((pe, neg_pe, image_latents), split) if s is not t))  # not read again
        pe_s, neg_s = self._step_txt_pair(pe_l, neg_l)
        _free(*(t for t, s in ((pe_l, pe_s), (neg_l, neg_s)) if s is not t))
        return pe_s, neg_s, img_lat_l, rope_c, rope_u

    def run_image_edit(self, p, num_steps=None, on_step=None):
        """The full image_edit forward on device -> image [B, 3, H, W] in [0, 1] (device tensor)."""
        img_emb = self.vision_encode(p)
        pe, neg_pe = self.text_encode(p, img_emb)
        image_latents = self.vae_encode(p)
        n = p.num_steps if num_steps is None else num_steps
        pe_s, neg_s, img_lat_l, rope_c, rope_u = self._denoise_inputs(p, pe, neg_pe, image_latents)
        latents = self._denoise_loop(p, n, p.latents_dp, img_lat_l, pe_s, neg_s, rope_c, rope_u, on_step)
        # the chain's text / image-latent inputs are not read past the denoise: freed before the decode (its full-
        # resolution activation is the widest of the pipeline)
        _free(pe_s, neg_s, img_lat_l)
        if not p.cfg_split:  # CFG_SPLIT's latents are already replicated
            latents = self.dp_gather(latents)  # the whole batch on every chip for the decode
        self.last_latents = latents
        self.steps_run = n
        return self.vae_decode(p, latents)

    def image_edit(self, enc: EncodedInputs):
        """Host convenience: upload, run the chain, read the image back as torch [B, 3, H, W]."""
        p = self.prepare(enc)
        out = self.run_image_edit(p)
        return to_host(out).to(torch.float32)

    # ================================================================== trace contract (per stage)
    # Stages come from the HF config: the text encoder (Qwen2_5_VLForConditionalGeneration) has a
    # vision_config and a text_config -> [vision_encode, text_encode]; the VAE encodes the condition
    # image -> [vae_encode]; the transformer runs once per scheduler step -> [denoise]; the VAE
    # decodes the final latent -> [vae_decode]. Every variable dim is pinned by the fixed image area
    # (vision patches, latent tokens) and by the padded text capacity C (tile multiple of the longest
    # prompt), so each stage replays at one shape.

    def _trace_inputs_common(self):
        if getattr(self, "_trace_enc", None) is None:
            self._trace_enc = encode_inputs(self.cfg)
        return self._trace_enc

    def _trace_state(self, stage):
        """`stage`'s resident trace inputs. Every stage's setup runs before any stage is timed, and the stages are
        timed in PIPELINE_STAGES order, each trace released before the next: so the first step of a stage drops the
        inputs of the stages before it and the VAE halo buffers they left (at 1024 they do not fit beside
        vae_decode). The shared PreparedInputs stay while a stage still to run holds them, and are dropped once
        none does (vae_decode keeps only its latents)."""
        if self._ts_stage != stage:
            self._ts_stage = stage
            for done in PIPELINE_STAGES[: PIPELINE_STAGES.index(stage)]:
                self._ts.pop(done, None)
            if not any(v is self._trace_p for st in self._ts.values() for v in st.values()):
                self._trace_p = self._trace_p_key = None
            self.vae.release_buffers()
            gc.collect()
        return self._ts[stage]

    def _trace_prepared(self, inputs):
        key = id(inputs)
        if self._trace_p_key != key:
            self._trace_p = self.prepare(inputs)
            self._trace_p_key = key
        return self._trace_p

    def _trace_dims(self):
        """The host sizes the stages' item counts read off the trace inputs, kept apart from the device
        PreparedInputs (which _trace_state drops once no stage still to run holds them)."""
        if getattr(self, "_trace_dims_cache", None) is None:
            p = self._trace_prepared(self._trace_inputs_common())
            self._trace_dims_cache = SimpleNamespace(
                B=p.B,
                patches=p.te.vision_consts.s,
                s_pad=p.te.s_pad,
                len_cond=p.te.len_cond,
                len_uncond=p.te.len_uncond,
                S_lat=p.S_lat,
                do_cfg=p.do_cfg,
            )
        return self._trace_dims_cache

    # ---- vision_encode
    def vision_encode_trace_inputs(self):
        return self._trace_inputs_common()

    def vision_encode_trace_setup(self, inputs):
        self._ts["vision_encode"] = {"p": self._trace_prepared(inputs)}

    def vision_encode_trace_step(self):
        return self.vision_encode(self._trace_state("vision_encode")["p"])

    def vision_encode_trace_items(self):
        d = self._trace_dims()
        return int(d.B * d.patches)  # patches through the 32 vision blocks

    # ---- text_encode
    def text_encode_trace_inputs(self):
        return self._trace_inputs_common()

    def text_encode_trace_setup(self, inputs):
        p = self._trace_prepared(inputs)
        img = self.vision_encode(p)  # the stage's image-embedding input, resident
        self._ts["text_encode"] = {"p": p, "img": img}

    def text_encode_trace_step(self):
        s = self._trace_state("text_encode")
        pe, neg = self.text_encode(s["p"], s["img"])
        return pe

    def text_encode_trace_items(self):
        d = self._trace_dims()
        return int(2 * d.B * d.s_pad)  # prompts + negatives, padded capacity, through 28 layers

    # ---- vae_encode
    def vae_encode_trace_inputs(self):
        return self._trace_inputs_common()

    def vae_encode_trace_setup(self, inputs):
        self.vae.release_after_stage = False  # halo buffers must stay put while a trace references them
        self._ts["vae_encode"] = {"p": self._trace_prepared(inputs)}

    def vae_encode_trace_step(self):
        return self.vae_encode(self._trace_state("vae_encode")["p"])

    def vae_encode_trace_items(self):
        return int(self._trace_dims().B * self._vae_items("encode"))

    # ---- denoise (one scheduler step: cond + uncond transformer, true CFG, Euler update)
    def denoise_trace_inputs(self):
        return self._trace_inputs_common()

    def denoise_trace_setup(self, inputs):
        p = self._trace_prepared(inputs)
        img = self.vision_encode(p)
        pe, neg = self.text_encode(p, img)
        lat_img = self.vae_encode(p)
        # the step runs on run_image_edit's step inputs (RoPE tables: shape-dependent constants, pre-uploaded)
        pe_s, neg_s, img_lat, rope_c, rope_u = self._denoise_inputs(p, pe, neg, lat_img)
        self._ts["denoise"] = {
            "p": p,
            "pe": pe_s,
            "neg": neg_s,
            "img_lat": img_lat,
            "rope_c": rope_c,
            "rope_u": rope_u,
            "latents": p.latents_dp,
            "t": ttnn.clone(p.timesteps[0]),  # persistent step inputs
            "dt": ttnn.clone(p.dts[0]),
        }

    def denoise_trace_step(self):
        s = self._trace_state("denoise")
        return self.denoise_step(
            s["p"], 0, s["latents"], s["img_lat"], s["pe"], s["neg"], s["rope_c"], s["rope_u"], t=s["t"], dt=s["dt"]
        )

    def denoise_trace_repeats(self):
        """How many times ONE image-edit request runs denoise_trace_step: its scheduler's step count.

        The production schedule (EditConfig's default), not this instance's cfg -- the perf test builds
        a shortened schedule to time one step, and the count is about a real request."""
        return int(EditConfig().num_inference_steps)

    def denoise_trace_items(self):
        d = self._trace_dims()
        n_img = 2 * d.S_lat  # noise latent + condition latent tokens
        return int(
            d.B * (n_img + d.len_cond) + (d.B * (n_img + d.len_uncond) if d.do_cfg else 0)
        )  # tokens through the 60 blocks

    # ---- vae_decode
    def vae_decode_trace_inputs(self):
        return self._trace_inputs_common()

    def vae_decode_trace_setup(self, inputs):
        self.vae.release_after_stage = False
        p = self._trace_prepared(inputs)
        # only what the decode reads: the shared PreparedInputs (text masks, vision / VAE inputs) can then go
        self._ts["vae_decode"] = {"latents": p.latents, "dims": SimpleNamespace(lat_h=p.lat_h, lat_w=p.lat_w)}

    def vae_decode_trace_step(self):
        s = self._trace_state("vae_decode")
        return self.vae_decode(s["dims"], s["latents"])

    def vae_decode_trace_items(self):
        return int(self._trace_dims().B * self._vae_items("decode"))

    def _vae_items(self, which):
        """Per-image items for the conv VAE: FLOPs / (2 x params), i.e. the parameter-weighted mean
        number of output positions each weight is applied at (from the HF module at the pinned size)."""
        cache = getattr(self, "_vae_items_cache", {})
        if which in cache:
            return cache[which]
        vae = self.hf.vae
        h = w = None
        enc = self._trace_inputs_common()
        h, w = enc.height, enc.width
        macs = [0]
        params = sum(p.numel() for p in (vae.encoder if which == "encode" else vae.decoder).parameters())

        def hook(m, a, o):
            if isinstance(m, (torch.nn.Conv3d, torch.nn.Conv2d)):
                macs[0] += m.weight.numel() * (o.numel() // o.shape[1] // o.shape[0])

        mod = vae.encoder if which == "encode" else vae.decoder
        hs = [m.register_forward_hook(hook) for m in mod.modules() if isinstance(m, (torch.nn.Conv3d, torch.nn.Conv2d))]
        try:
            with torch.no_grad():
                if which == "encode":
                    vae.encode(torch.zeros(1, 3, 1, h, w))
                else:
                    vae.decode(torch.zeros(1, vae.config.z_dim, 1, h // 8, w // 8))
        finally:
            for hh in hs:
                hh.remove()
        cache[which] = max(1, macs[0] // max(1, params))
        self._vae_items_cache = cache
        return cache[which]

    def _trace_readback(self, t):
        """Whole stage output on host: device 0's copy, plus the other DP columns for a DP-split tensor
        (the denoise step's output), concatenated along the batch."""
        t = t[0] if isinstance(t, tuple) else t
        shape = tuple(self.device.shape)
        devs = ttnn.get_device_tensors(t)
        cols = [ttnn.to_torch(devs[c]).to(torch.float32) for c in range(shape[1])]
        if all(torch.equal(cols[0], c) for c in cols[1:]):
            return cols[0]
        return torch.cat(cols, dim=0)

    def trace_capture_selftest(self, device=None, pcc_threshold=0.999):
        """Per stage: eager reference, then capture ONE step, execute it, compare, release the trace
        before the next stage (stage traces never co-reside). True only if every stage captured and
        matched. trace_region_size comes from DEVICE_PARAMS (sized for the largest stage, denoise)."""
        from models.common.utility_functions import comp_pcc

        d = device or self.device
        ok_all = True
        self.trace_report = {}
        for stage in PIPELINE_STAGES:
            inputs = getattr(self, f"{stage}_trace_inputs")()
            getattr(self, f"{stage}_trace_setup")(inputs)
            step = getattr(self, f"{stage}_trace_step")
            ref = self._trace_readback(step())  # eager warm-up: compiles, allocates halo buffers
            tid = None
            try:
                tid = ttnn.begin_trace_capture(d, cq_id=0)
                out = step()
                ttnn.end_trace_capture(d, tid, cq_id=0)
            except Exception as e:  # noqa: BLE001
                msg = str(e).splitlines()[0][:200]
                print(
                    f"[trace] {stage}: capture FAILED ({msg}); this stage's capacity is pinned by the config "
                    f"(image area / prompt length), so there is no smaller C to fall back to",
                    flush=True,
                )
                self.trace_report[stage] = {"captured": False, "error": msg}
                ok_all = False
                if tid is not None:
                    try:
                        ttnn.release_trace(d, tid)
                    except Exception:  # noqa: BLE001
                        pass
                self._ts.pop(stage, None)
                self.vae.release_after_stage = True
                self.vae.release_buffers()
                gc.collect()
                continue
            ttnn.execute_trace(d, tid, cq_id=0, blocking=True)
            got = self._trace_readback(out)
            _, pcc = comp_pcc(ref, got, pcc_threshold)
            ttnn.release_trace(d, tid)
            passed = float(pcc) >= pcc_threshold
            self.trace_report[stage] = {"captured": True, "pcc_vs_eager": float(pcc)}
            print(f"[trace] {stage}: captured, replay PCC vs eager {float(pcc):.6f}", flush=True)
            ok_all = ok_all and passed
            # the trace is gone: drop this stage's resident state before the next stage sets up
            del out
            self._ts.pop(stage, None)
            self.vae.release_after_stage = True
            self.vae.release_buffers()
            gc.collect()
        self.vae.release_after_stage = True
        self.vae.release_buffers()
        self._ts, self._ts_stage = {}, None
        return ok_all

    def host_op_selftest(self, p=None, num_steps=None, on_step=None):
        """Run the image_edit forward (encoded + uploaded inputs -> image, every stage) under
        host_op_observer. Input encoding and the weight build happen outside the observed region.
        on_step is run_image_edit's per-scheduler-step callback, passed through unchanged.
        Returns (verdict, output device tensor)."""
        from scripts.tt_hw_planner import host_op_observer

        p = p if p is not None else self.prepare(self._trace_inputs_common())
        with host_op_observer.observe_host_ops() as ops:
            out = self.run_image_edit(p, num_steps=num_steps, on_step=on_step)
            ttnn.synchronize_device(self.device)
        return host_op_observer.verdict(list(ops)), out


def load_hf_reference(dtype=torch.float32):
    from diffusers import QwenImageEditPipeline

    from models.demos.qwen_image_edit.tt.inputs import MODEL_ID

    return QwenImageEditPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype)


def build_pipeline(
    device, model=None, layers=None, vision_encode_layers=None, text_encode_layers=None, denoise_layers=None, **kwargs
):
    """Construct and RETURN the resident TT pipeline object (weights on device; nothing is run).

    model: an HF QwenImageEditPipeline (float32); loaded from the hub when None.
    layers: default depth cap for EVERY repeated stack (None = all layers); per-stack overrides
        vision_encode_layers / text_encode_layers / denoise_layers fall back to `layers`.
    Other kwargs (prompt, image, ...) are accepted and ignored: shapes come from the config.
    A 32-chip mesh handed as 1x32 or 4x8 is reshaped to 8x4 in place before anything is allocated.
    """
    normalize_mesh(device)
    if layers is None and os.environ.get("TT_PERF_LAYERS"):
        layers = int(os.environ["TT_PERF_LAYERS"])
    hf = model if model is not None else load_hf_reference()
    cfg = kwargs.get("cfg")
    return QwenImageEditTT(
        device,
        hf,
        layers=layers,
        vision_encode_layers=vision_encode_layers,
        text_encode_layers=text_encode_layers,
        denoise_layers=denoise_layers,
        cfg=cfg if isinstance(cfg, EditConfig) else None,
        precise_transformer=kwargs.get("precise_transformer", True),
    )


# ====================================================================== harness entry points (zero-arg)
# The emit-e2e probes import this module and call these with no arguments, in a fresh process. They are
# standalone self-tests, so they open (and close) the mesh themselves via models/demos/qwen_image_edit/mesh.py;
# the pipeline proper only ever runs on the device handed to build_pipeline. They check properties of
# the CODE PATH (no host aten op in the forward; every stage captures and replays), which do not depend
# on depth or batch, so they build shallow (2 of each repeated stack) at B=8 -- the smallest batch the
# 8x4 layout takes: one image per mesh row in the batch-parallel VAE, 2 samples per DP column in the
# denoise -- for 2 scheduler steps (step 0 eager + one traced replay) to stay inside the probes' budget.
SELFTEST_LAYERS = 2
SELFTEST_CFG = dict(batch=8, num_inference_steps=2)


def _selftest_pipeline(mesh):
    cfg = EditConfig(**SELFTEST_CFG)
    return build_pipeline(mesh, model=load_hf_reference(), layers=SELFTEST_LAYERS, cfg=cfg), cfg


def host_op_selftest():
    """The full image_edit forward (every stage, traced denoise loop) under host_op_observer -> verdict."""
    from models.demos.qwen_image_edit.mesh import close_mesh, open_mesh

    mesh = open_mesh()
    try:
        pipe, cfg = _selftest_pipeline(mesh)
        verdict, _ = pipe.host_op_selftest(pipe.prepare(pipe.encode(cfg)))
        return verdict
    finally:
        close_mesh(mesh)


def trace_capture_selftest(device=None):
    """Every PIPELINE_STAGES step captured, replayed and compared against eager -> True iff all match.

    device: an open mesh to run on (it must carry a trace region, DEVICE_PARAMS); None opens and closes one.
    """
    from models.demos.qwen_image_edit.mesh import close_mesh, open_mesh

    mesh = device if device is not None else open_mesh()
    try:
        pipe, _ = _selftest_pipeline(mesh)
        ok = pipe.trace_capture_selftest()
        print(f"[trace] report {pipe.trace_report}", flush=True)
        return ok
    finally:
        if device is None:
            close_mesh(mesh)
