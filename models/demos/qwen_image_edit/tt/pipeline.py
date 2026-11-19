# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The ONE chained TTNN forward of Qwen-Image-Edit (image + instruction -> edited image).

Both demo/demo_image_edit.py and tests/e2e/test_e2e_image_edit.py call `run_image_edit`, which is the
HF QwenImageEditPipeline.__call__ chain on the graduated ports:

    encode_inputs (host, tt/inputs.py)   processor, image resize, seeded noise, sigma table
    vision_encode   qwen2.5-VL vision tower on the condition image
    text_encode     token embed + image embeddings -> 28-layer LM -> drop the 64 template tokens
    vae_encode      VAE encoder -> quant_conv -> mode -> normalise -> 2x2 pack
    denoise x N     cat[latents, image latents] -> 60-block transformer -> FlowMatch Euler step
    vae_decode      unpack -> denormalise -> post_quant_conv -> VAE decoder -> image in [0, 1]

N is the scheduler's own schedule (num_inference_steps timesteps); nothing caps it. Everything between
the uploaded encoded inputs and the output image runs on device.
"""

from __future__ import annotations

import contextlib
import functools
import time

import torch

import ttnn
from models.demos.qwen_image_edit.tt import inputs as I
from models.demos.qwen_image_edit.tt import guard_kernel as _guard_kernel
from models.demos.qwen_image_edit.tt import lanes_ttl, qk_ttl, round_ttl, square_ttl
from models.demos.qwen_image_edit.tt.guard_kernel import (
    _col_masks,
    batched_matmul,
    kcat_qk_cpp,
    bias_resid_add,
    exp_split,
    guard_tail,
    guard_tail_norms,
    head_split,
    lane_cols_sum,
    masked_lane_bmm,
    masked_lane_linear,
    masked_lane_linear2,
    modulate_tail,
    repeat_k,
    row_gather,
    row_sumsq,
    small_weight_linear,
    split_limbs,
    sum_list,
    sum_parts,
    vote_tail,
    weight_lanes,
)
from models.demos.qwen_image_edit.tt.text_encoder import TtQwenTextEncoder
from models.demos.qwen_image_edit.tt.transformer import TtQwenImageTransformer
from models.demos.qwen_image_edit.tt.vae import TtQwenVAE
from models.demos.qwen_image_edit_text_encoder._stubs import attention as _te_attention
from models.demos.qwen_image_edit_text_encoder._stubs import encoder_stack as _te_stack
from models.demos.qwen_image_edit_text_encoder._stubs import layer as _te_layer
from models.demos.qwen_image_edit_text_encoder._stubs import vision_transformer_pretrained_model as _vision_tower
from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import _ccl as _dit_ccl
from models.tt_dit.models.vae import vae_wan2_1 as _wan_vae
from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import _precise as _dit_precise
from models.tt_dit.pipelines.qwen_image_edit_vae._stubs import qwen_image_r_m_s as _vae_rms
from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import attention as _dit_attention
from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import encoder_stack as _dit_stack
from models.tt_dit.pipelines.qwen_image_edit_vae._stubs import _batch_split as _vae_batch_split
from models.tt_dit.pipelines.qwen_image_edit_vae._stubs import _resident as _vae_resident
from models.tt_dit.pipelines.qwen_image_edit_vae._stubs import qwen_image_attention_block as _vae_attention

# Stages from the HF reference (model_index.json): the Qwen2.5-VL text_encoder is a vision tower + an
# LM, the vae encodes the condition image and decodes the result, and the transformer is the step the
# scheduler repeats.
PIPELINE_STAGES = ["vision_encode", "text_encode", "vae_encode", "denoise", "vae_decode"]

# The denoiser's masked-lane linears' column lanes of x: 4 lanes of 8 K terms per 32-group halve the lane products
# of the 8-lane form (the encoders keep 8)
DENOISE_MM_LANES = 4
# the encoders' C++ masked batched products (the LM's P @ V) at 4 a-side lanes too, the linears' count
ENCODER_BMM_LANES = 4
_SCHED_COLS = 32  # schedule table width: col 0 = t / 1000, col 1 = sigma_next - sigma


def _replicated(device, t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
    kw = {"mesh_mapper": ttnn.ReplicateTensorToMesh(device)} if isinstance(device, ttnn.MeshDevice) else {}
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=device, **kw)


def to_host(t, device):
    """Replicated device tensor -> torch (the first device's copy)."""
    if isinstance(device, ttnn.MeshDevice) and device.get_num_devices() > 1:
        return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(device, dim=0))[: t.shape[0]]
    return ttnn.to_torch(t)


_BMM_2D = {}


def _divisor_upto(n, cap):
    return next(d for d in range(min(n, cap), 0, -1) if n % d == 0)


def _bmm_long_k(p, q):
    """A FEW-entry batched p @ q with a long K and a narrow N (the denoiser's P @ V lane products: 3 heads x 768 query
    rows x 9696 keys @ 128): M over the grid rows, N over as many columns as it has tiles, and K in blocks of up to 4
    tiles instead of the auto pick's 1 (303 single-tile K steps per output block). None for other shapes."""
    ps, qs = list(p.padded_shape), list(q.padded_shape)
    if len(ps) < 3 or ps[:-2] != qs[:-2] or ps[-1] % 32 or ps[-2] % 32 or qs[-1] % 32:
        return None
    mt, kt, nt = ps[-2] // 32, ps[-1] // 32, qs[-1] // 32
    batch = 1
    for d in ps[:-2]:
        batch *= d
    grid = q.device().compute_with_storage_grid_size()
    if kt < 64 or batch > 8 or mt < grid.y or nt > grid.x:
        return None
    key = ("long_k", mt, kt, nt, grid.x, grid.y)
    if key not in _BMM_2D:
        pcm = -(-mt // grid.y)
        _BMM_2D[key] = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(nt, grid.y),
            in0_block_w=_divisor_upto(kt, 4),
            out_subblock_h=_divisor_upto(pcm, 4),
            out_subblock_w=1,
            out_block_h=pcm,
            out_block_w=1,
            per_core_M=pcm,
            per_core_N=1,
            transpose_mcast=False,
            fuse_batch=False,
        )
    return _BMM_2D[key]


def _round_bf16(t):
    """The VAE exact convs' hi-limb rounding in one pass: the tt-lang kernel for a tile-aligned row count, else (the
    convs' halo-padded rows, 100620 of them, off a tile boundary) the C++ pass over the padded tiles."""
    y = round_ttl.round_bf16(t)
    return y if y is not None else _guard_kernel.round_bf16(t)


def bmm_config_2d(p, q, transpose_b=False):
    """bmm_program_config, else -- for a FEW-entry batched p @ q^T with a short K (the denoiser's dense QK^T limb
    products: 3 heads x 864 query rows x 9696 keys, K = 128) -- a 2D-multicast config over the whole grid. The stock
    pick for those is a 1D multicast with each core holding all 27 M tiles x 5 N tiles (61 cores); this splits M over
    the rows and N over the columns, with the whole K in one block (each output tile's K order unchanged)."""
    cfg = _te_attention.bmm_program_config(p, q, transpose_b)
    if cfg is not None:
        return cfg
    if not transpose_b:
        return _bmm_long_k(p, q)
    ps, qs = list(p.padded_shape), list(q.padded_shape)
    if len(ps) < 3 or ps[:-2] != qs[:-2] or ps[-1] % 32 or ps[-2] % 32 or qs[-2] % 32:
        return None
    mt, kt, nt = ps[-2] // 32, ps[-1] // 32, qs[-2] // 32
    batch = 1
    for d in ps[:-2]:
        batch *= d
    grid = q.device().compute_with_storage_grid_size()
    # (K up to 32 tiles: the K-stacked exact-lane QK^T, 8 lanes x 128, takes it too -- a narrower K block keeps its
    # 3 x 38-tile blocks within L1; and up to 64: the unguarded QK^T's lanes + trailing limbs, 8 x 128 + 5 x 128)
    if kt > 64 or batch > 8 or mt < grid.y or nt < 4 * grid.x:
        return None
    key = (mt, kt, nt, grid.x, grid.y)
    if key not in _BMM_2D:
        pcm, pcn = -(-mt // grid.y), -(-nt // grid.x)
        obw = pcn if pcn <= 16 else _divisor_upto(pcn, 20)
        sbw = _divisor_upto(obw, 4)
        sbh = _divisor_upto(pcm, max(1, 4 // sbw))
        _BMM_2D[key] = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            in0_block_w=_divisor_upto(kt, 4 if kt <= 20 else 2),
            out_subblock_h=sbh,
            out_subblock_w=sbw,
            out_block_h=pcm,
            out_block_w=obw,
            per_core_M=pcm,
            per_core_N=pcn,
            transpose_mcast=False,
            fuse_batch=False,
        )
    return _BMM_2D[key]


_HF = {}


def load_hf_pipeline():
    """The HF reference (float32; the checkpoint is bf16, so this is an exact upcast). The TT build reads
    its config and weights; it is also the ground truth for section structure."""
    if "pipe" not in _HF:
        from diffusers import QwenImageEditPipeline

        _HF["pipe"] = QwenImageEditPipeline.from_pretrained(I.MODEL_ID, torch_dtype=torch.float32)
    return _HF["pipe"]


class Uploaded:
    """Device-resident encoded inputs of one call."""


class DenoiseState:
    """Persistent device buffers of the denoising loop (the trace reads only these)."""


class TtQwenImageEditPipeline:
    def __init__(
        self,
        device,
        hf=None,
        layers=None,
        vision_encode_layers=None,
        text_encode_layers=None,
        denoise_layers=None,
        tracker=None,
        precise=True,
        image_hw=None,
    ):
        self.device = device
        # the batch every <stage>_trace_inputs() builds (the perf adapter reads it back via resolve_batch)
        self.batch_size = I.batch_size_from_env()
        self.hf = hf if hf is not None else load_hf_pipeline()
        self.tracker = tracker
        # Exact-lane products of every precise port (text encoder, transformer, VAE encoder convs) in
        # their "guarded" form: exact lanes on the leading bf16 limb only, glitch-guarded by the dense
        # bound (see text-encoder _stubs/attention.py). Measured on this T3K against the HF float32
        # golden, B=2 then B=32: prompt embeddings 2.20e-4 -> 2.07e-4 rel, image latents 8.56e-6 ->
        # 8.53e-6, one teacher-forced denoise step's velocity 1.3e-4..4.0e-4 -> 1.8e-4..3.5e-4 (the same
        # floor), while B=32 per-pass cost fell vision 68 -> 14 s, text 86 -> 24 s, VAE encode 228 -> 144 s,
        # denoise step 257 -> 83 s. The stubs' own default stays "median3" (their PCC tests unchanged).
        if precise:
            _te_attention.EXACT_MODE = "guarded"
        # the guarded tail (~9 float32 passes per precise product) as one fused kernel, bit-identical, while
        # the text encoder runs (see _fused_tail)
        self.fused_tail = guard_tail if precise else None
        # and their lead limb's 8 exact lanes formed in one pass (a ragged K zero-padded to take it)
        self.lane_split = lanes_ttl.lanes8 if precise else None
        self.bmm_kernel = batched_matmul if precise else None
        # (the VAE shortcuts' small-weight products: the whole weight in every core's L1, M over the whole grid)
        self.linear_kernel = small_weight_linear if precise else None
        # and their trailing limbs' products -- and the guard's tie-break product -- at HiFi2
        self.lo_fidelity = ttnn.MathFidelity.HiFi2 if precise else ttnn.MathFidelity.HiFi4
        # and their TP all-reduce's sum of the gathered float32 partials in one pass (no slice copies)
        self.sum_parts = sum_parts if precise else None
        # and their exact-lane sums' products, and the trailing limb terms after the guard, added six at a time in
        # one pass (no add chain round trips)
        self.lane_sum = sum_list if precise else None
        # and their inputs' two bf16 limbs in one pass (the vision and LM attention out-projections column-parallel,
        # the LM one split before its gather)
        self.split_limbs = split_limbs if precise else None
        # and their exact lanes masked onto the weights' rows where the weights are small beside the input (the
        # vision merger's fc2 column-parallel)
        self.weight_lanes = bool(precise)
        # (the 8 masked weight copies from one read of the weight)
        self.weight_lane_split = weight_lanes if precise else None
        # and their batched attention products on the full core grid (the vision token permutations take two dense
        # limb products: a one-hot row selection is exact without lanes)
        self.bmm_config = _te_attention.bmm_program_config if precise else None
        if precise:
            lanes_ttl.prepare(device)
            lanes_ttl.prepare4(device)
            lanes_ttl.prepare4m(device)
            # (and the 4-lane QK^T mask tiles of the denoiser (head dim 128) and the vision tower (96, padded from 80),
            # made here so neither stage's first call allocates them in the middle of the run's DRAM layout)
            for k in (128, 96):
                _te_attention._qk_masks4(device, k, ttnn.bfloat16)
            # (and the 4-lane column masks of the C++ masked products, made here rather than by a stage's first call)
            _col_masks(device, 4)
            _col_masks(device, 1)  # (the plain C++ linear's one all-ones lane, made at build)
        # likewise the VAE encoder's exact-conv vote tail (~8 float32 passes per conv) while it encodes
        self.vote_tail = vote_tail if precise else None
        # and its hi limbs' bf16 rounding, one pass instead of two typecasts
        self.round_bf16 = _round_bf16 if precise else None
        if precise:
            round_ttl.prepare(device)
        pick = lambda v: layers if v is None else v  # noqa: E731
        self.text_encoder = TtQwenTextEncoder(
            device,
            self.hf.text_encoder,
            vision_layers=pick(vision_encode_layers),
            text_layers=pick(text_encode_layers),
            tracker=tracker,
        )
        self.transformer = TtQwenImageTransformer(
            device, self.hf.transformer, layers=pick(denoise_layers), tracker=tracker, precise=precise
        )
        # The VAE encoder / decoder are not homogeneous repeats (every level changes channels and
        # resolution), so a depth cap leaves them whole.
        # (their conv3d weights laid out on the host -- the same bytes as prepare_conv3d_weights, no device ops at load)
        with self._hook(_wan_vae, "HOST_WEIGHT_PREP", True):
            self.vae = TtQwenVAE(device, self.hf.vae, tracker=tracker, image_hw=image_hw)
        self._trace = {}
        self._active_stage = None
        self.stage_times = {}

    # ---- encoded inputs -> device (outside the forward) --------------------------------------------
    def upload_inputs(self, enc: I.EncodedInputs):
        d = self.device
        up = Uploaded()
        up.enc = enc
        up.B = enc.batch
        up.te = self.text_encoder.prepare(enc.vl)
        up.vae_image = _replicated(d, enc.vae_image)
        up.latents = _replicated(d, enc.latents)
        up.latent_hw = enc.latent_hw
        up.img_shapes = enc.img_shapes
        up.timesteps = enc.timesteps.tolist()  # host floats for the step log (iterating a tensor is aten.unbind)
        # FlowMatchEulerDiscreteScheduler.step: x += (sigma_next - sigma) * v, all float32; the
        # transformer gets t / 1000 (QwenImageEditPipeline passes timestep / 1000)
        n = len(enc.timesteps)
        sched = torch.zeros(n, _SCHED_COLS, dtype=torch.float32)
        sched[:, 0] = enc.timesteps / 1000
        sched[:, 1] = enc.sigmas[1 : n + 1] - enc.sigmas[:n]
        up.sched = sched
        return up

    # ---- stages (device only) ----------------------------------------------------------------------
    @staticmethod
    @contextlib.contextmanager
    def _hook(module, name, fn):
        """module.name = fn for the duration (a port's optional fused-kernel hook)."""
        prev = getattr(module, name)
        setattr(module, name, fn)
        try:
            yield
        finally:
            setattr(module, name, prev)

    @contextlib.contextmanager
    def _fused_tail(self, exact_only=False):
        """The text encoder's precise-product hooks (fused kernels, the lo limb's fidelity, the batched products'
        program configs) for the vision tower and the LM. exact_only: just the bit-identical ones (the VAE's
        shortcut linears run the same split_linear)."""
        hooks = {
            "GUARD_TAIL": self.fused_tail,
            "LANE_SPLIT": self.lane_split,
            "LO_FIDELITY": self.lo_fidelity,
            "NN_FIDELITY": self.lo_fidelity,
            "SUM_PARTS": self.sum_parts,
            "LANE_SUM": self.lane_sum,
            "WEIGHT_LANES": self.weight_lanes,
            "WEIGHT_LANE_SPLIT": self.weight_lane_split,
            "SPLIT_LIMBS": self.split_limbs,
            "BMM_CONFIG": self.bmm_config,
            # (the batched products' shared lead b limb read from L1; the LM's 32-entry batches M-split onto the grid)
            "B_LIMB_L1": bool(self.bmm_config),
        }
        if exact_only:
            # (the one-pass limb split stays: the VAE's float32 inputs split by one C++ pass, not 4 ttnn ops each)
            for name in ("LO_FIDELITY", "NN_FIDELITY"):
                del hooks[name]
        with contextlib.ExitStack() as stack:
            for name, fn in hooks.items():
                stack.enter_context(self._hook(_te_attention, name, fn))
            yield

    @contextlib.contextmanager
    def _encoder_extras(self):
        """The denoiser's exact-linear levers for the text encoder's stages too: the guard bound's row sums of squares
        in one C++ pass (row_sumsq) and the weight-side lanes as one K-stacked product (repeat_k)."""
        with self._hook(_te_attention, "NORM_SUMSQ", row_sumsq if self.weight_lane_split else None), self._hook(
            _te_attention, "LANE_STACK", repeat_k if self.weight_lane_split else None
        ), self._hook(
            # (and the attention products' 8 exact lanes as ONE K-stacked product, as the denoiser's QK^T)
            _te_attention,
            "LANE_KSTACK",
            lanes_ttl.lanes8_stacked if self.lane_split else None,
        ), self._hook(
            # (and the non-transposed products' 8 a-side lanes + their sum by one C++ masked batched matmul)
            _te_attention,
            "LANE_MASKED_BMM",
            functools.partial(masked_lane_bmm, lanes=ENCODER_BMM_LANES) if self.weight_lane_split else None,
        ), self._hook(
            # (and the exact linears unguarded: lane sum + trailing limbs, no dense / negated check products)
            _te_attention,
            "LINEAR_NO_GUARD",
            True,
        ), self._hook(
            # (and their input-side lanes as 4, as the denoiser's: half the lane products)
            _te_attention,
            "INPUT_LANES4",
            True,
        ), self._hook(
            # (formed directly as 4 by one tt-lang pass, as the denoiser's)
            _te_attention,
            "LANE_SPLIT",
            lanes_ttl.lanes4 if self.lane_split else None,
        ), self._hook(
            # (and with the lo limb stacked along M: one product per weight, its row blocks summed in one pass)
            _te_attention,
            "INPUT_LANES_MSTACK",
            sum_parts if self.sum_parts else None,
        ), self._hook(
            # (its stacked input written by one tt-lang pass, as the denoiser's)
            _te_attention,
            "LANES4_MSTACK",
            lanes_ttl.lanes4_mstack if self.lane_split else None,
        ), self._hook(
            # (and a batched product's shared b entries not repeated: a's entries per b entry as one taller entry)
            _te_attention,
            "B_REP_FOLD",
            True,
        ), self._hook(
            # (and the precise RMS norms' + eps, rsqrt and two multiplies after the mean square in one C++ pass)
            _te_stack,
            "NORM_MS",
            _guard_kernel.norm_ms if self.linear_kernel else None,
        ), self._hook(
            # (and the hand 2D linear configs' odd per-core tile counts rounded to even ones: the LM's 245 row tiles
            # as 32 per core, not 31 -- a prime per_core_M forced 1-row output blocks that re-streamed the weight)
            _te_attention,
            "LINEAR_SMOOTH_PER_CORE",
            True,
        ):
            yield

    def vision_encode(self, up):
        # (the attention P @ V products' exact lanes on V's rows: the C++ weight-lane split of the smaller operand)
        # (and the merged rows' unpermutation as an exact row gather, not one-hot products)
        # (and those lanes as ONE K-stacked product: the probs repeated along K against the lanes stacked along K)
        with self._hook(_te_attention, "B_LANE_SPLIT", self.weight_lane_split), self._hook(
            _te_attention, "B_LANE_KSTACK", True
        ), self._hook(_vision_tower, "ROW_GATHER", row_gather if self.linear_kernel else None), self._hook(
            _te_attention, "HEADS_KERNEL", head_split if self.linear_kernel else None
        ), self._fused_tail(), self._encoder_extras(), self._hook(
            # (and its QK^T as the denoiser's ONE unguarded K-stacked product -- trailing limbs along K, no dense check
            # product, no guard tail -- at the encoders' HiFi4; the LM's stays guarded: with it the e2e PCC is 0.9858)
            _te_attention,
            "QK_NO_GUARD",
            True,
        ), self._hook(
            _te_attention, "REST_KCAT", True
        ), self._hook(
            _te_attention, "QK_NO_GUARD_HIFI4", True
        ), self._hook(
            # (with 4 exact lanes, as the denoiser's: K = 4 x 96 + the rest limbs, not 8 x 96 + them)
            _te_attention,
            "QK_LANES4",
            True,
        ), self._hook(
            # (the all_to_all reduces' slice sums written to L1 when small: the residual add reads them back)
            _guard_kernel,
            "SUM_PARTS_L1_MAX_BYTES",
            8 * 1024 * 1024,
        ), self._hook(
            # (and the MLP's bias + residual adds on that slice as one C++ pass, the bias row blocks kept in L1)
            _te_stack,
            "BIAS_RESID_ADD",
            bias_resid_add if self.linear_kernel else None,
        ), self._hook(
            # (and the vision linears' lead limb as ONE plain product, as the LM's and the denoiser's -- in place of
            # their weight-side lanes too; with the tower's 3 limbs, lead, mid and lo as three dense products) ...
            _te_attention,
            "INPUT_LANES1",
            True,
        ), self._hook(
            _te_attention,
            "PLAIN_OVER_WEIGHT_LANES",
            True,
        ), self._hook(
            # (... except in the ill-conditioned blocks, which keep their lanes: the whole tower plain was PCC .989882)
            _vision_tower,
            "PLAIN_EXCLUDE_BLOCKS",
            frozenset(),
        ), self._hook(
            # (the attention P @ V guarded tail's tolerance a_norm x b_norm formed inside the C++ tail, as the denoiser's,
            # with its two trailing limb products: no output-sized tol pass, one fewer output-sized read: cpp rung)
            _te_attention,
            "GUARD_TAIL_NORMS",
            guard_tail_norms if self.fused_tail else None,
        ), self._hook(
            _te_attention, "GUARD_NORMS_LO2", True
        ), self._hook(
            # (the q / k padded rotary embedding -- rotate_half_padded's slices / neg / concat and the products -- one pass)
            _te_attention,
            "ROPE_PAD",
            _guard_kernel.rope_pad if self.linear_kernel else None,
        ):
            return self.text_encoder.encode_vision(up.te)

    def text_encode(self, up, image_embeds):
        # (the LM's per-head attention products: each entry's block in L1, all entries' rows over the whole grid)
        # (and its MLP's gate / up as ONE column-parallel exact linear: _stubs/layer.py MLP_GATE_UP_FOLD)
        # (slots 4-13's input-lane products at HiFi3: _stubs/v_l_text_model.py LOW_LANE_SLOTS)
        # (and every layer's MLP down projection's input-lane products at HiFi3: _stubs/layer.py DOWN_LANE_FIDELITY)
        with self._hook(
            _te_attention, "BMM_KERNEL", self.bmm_kernel
        ), self._fused_tail(), self._encoder_extras(), self._hook(
            # (the all_to_all reduces' slice sums written to L1 when small, as the vision tower's)
            _guard_kernel,
            "SUM_PARTS_L1_MAX_BYTES",
            8 * 1024 * 1024,
        ), self._hook(
            _te_layer, "DOWN_LANE_FIDELITY", ttnn.MathFidelity.HiFi3
        ), self._hook(
            # (and the LM linears' lead limb as ONE plain product, as the denoiser's: [lead; lo], 2 row blocks, not 5)
            _te_attention,
            "INPUT_LANES1",
            True,
        ), self._hook(
            # (and without the lo limb, as the denoiser's: the input rounded to bf16, one product per weight)
            _te_attention,
            "INPUT_DROP_LO",
            True,
        ), self._hook(
            # (so o_proj's input is gathered as its lead limb alone: half the gather bytes)
            _te_layer,
            "LEAD_ONLY_GATHER",
            True,
        ), self._hook(
            # (the q / k rotary embedding -- rotate_half's slices / neg / concat and the three products -- one pass)
            _te_layer,
            "ROPE_ROT",
            _guard_kernel.rope_rot if self.linear_kernel else None,
        ):
            return self.text_encoder.encode_text(up.te, image_embeds)

    def vae_encode(self, up):
        # (its 1x1 shortcut linears run the text encoder's exact split_linear: their narrow 96 -> 192 products
        # take linear_program_config's 1D full-grid config, and the bit-identical fused hooks apply to them too)
        # (and the precise convs' exact-lane sums without their vote: no plain / negated conv runs, no vote tail)
        with self._hook(_vae_resident, "VOTE_TAIL", self.vote_tail), self._hook(
            _vae_resident, "ROUND_BF16", self.round_bf16
        ), self._hook(
            # (and the convs' row-major padded input rounded in place of layout: no tilize / untilize around it)
            _vae_resident,
            "ROUND_BF16_RM",
            _guard_kernel.round_bf16_rm if self.round_bf16 else None,
        ), self._hook(
            # (and the precise RMS norms' tail -- x * r, * scale, silu -- as one C++ pass)
            _vae_rms,
            "NORM_TAIL",
            _guard_kernel.norm_tail if self.round_bf16 else None,
        ), self._hook(
            # (and the single-frame feature cache holding the activation itself, not a whole-tensor copy of it)
            _wan_vae,
            "CACHE_TAIL_ALIAS",
            True,
        ), self._hook(_vae_resident, "EXACT_NO_VOTE", True), self._hook(
            _te_attention, "LINEAR_KERNEL", self.linear_kernel
        ), self._hook(
            # (the mid-block attention's QK^T limb terms as one K-concatenated product; the stub's default too)
            _vae_attention,
            "QK_KCAT",
            True,
        ), self._hook(
            # (that product by the C++ 2-D split linear: cpp rung try)
            _vae_attention,
            "QK_KCAT_KERNEL",
            kcat_qk_cpp if self.lane_split else None,
        ), self._fused_tail(
            exact_only=True
        ):
            return self.vae.encode(up.vae_image)

    def denoise_setup_state(self, up, prompt_embeds, image_latents):
        """Persistent buffers: latents (updated in place), image latents, prompt embeddings, RoPE tables,
        and the schedule table (rolled on device by one row per step)."""
        d = self.device
        st = DenoiseState()
        st.B = up.B
        st.lat = ttnn.clone(up.latents)
        st.image_latents = image_latents
        st.prompt = prompt_embeds
        st.sched = _replicated(d, up.sched)
        st.n = up.sched.shape[0]
        st.rotary = self.transformer.rotary(up.img_shapes, prompt_embeds.shape[1])
        return st

    # (the encoders' float32 softmax fuses its exp into the max-subtract too: _te_attention.SOFTMAX_FUSED_EXP)
    @contextlib.contextmanager
    def _denoise_extras(self):
        """Denoise-only hooks entered after _fused_tail (so they override its BMM_CONFIG): the few-entry QK^T limb
        products' 2D full-grid config, and score chunks a whole number of grid rows (768 query rows, not 864) so that
        config fills all 8 rows."""
        hooks = (
            (_te_attention, "BMM_CONFIG", bmm_config_2d if self.bmm_config else None),
            (_dit_precise, "SCORE_ROW_ALIGN", 32 * self.device.compute_with_storage_grid_size().y),
            # (the QK^T's five trailing limb terms as ONE K-concatenated product: one fp32 output, not five)
            (_te_attention, "REST_KCAT", True),
            (_te_attention, "NORMS_L1", True),
            # (the keys' side of the exact QK^T -- limbs, norms, K-repeated / K-concatenated limbs -- and the values'
            # limbs and norms formed once per attention, not once per query-row chunk)
            (_dit_precise, "B_SIDE_REUSE", True),
            # (the K-stacked exact-lane QK^T at HiFi3, the fidelity of the linears' K-stacked lane products)
            (_te_attention, "QK_STACK_FIDELITY", ttnn.MathFidelity.HiFi3),
            # (the softmax's exp(s - max) fused into the subtract: one pass over the float32 scores, not two)
            (_dit_precise, "SOFTMAX_FUSED_EXP", True),
            # (and its division by the row sum applied to the [.., Sq, D] P @ V output instead of the scores)
            (_dit_precise, "SOFTMAX_DEFER_DIV", True),
            # (and that exp in the SFPU's fast approximate mode)
            (_dit_precise, "SOFTMAX_EXP_APPROX", True),
            # (the guarded tail's tolerance a_norm x b_norm formed inside the C++ tail: no output-sized tol pass; norms in L1)
            (_te_attention, "GUARD_TAIL_NORMS", guard_tail_norms if self.fused_tail else None),
            # (and no negated-input product for its vote: dn where the guard trips)
            (_te_attention, "GUARD_NO_NN", True),
            # (the K-stacked QK^T as one unguarded product: trailing limbs along K, no dense product, no guard tail.)
            (_te_attention, "QK_NO_GUARD", True),
            # (with 4 exact lanes, the linears' count: K = 4 x 128 + the rest limbs, not 8 x 128 + them)
            (_te_attention, "QK_LANES4", True),
            # (and its lead term as one plain product, no exact lanes: K 768 -> 384)
            (_te_attention, "QK_LANES1", True),
            # (and without its a1 x b0 limb term: q rounded to bf16 against the 2-limb k, K 384 -> 256)
            (_te_attention, "QK1_DROP_REST", 1),
            # (and as a 2-limb split: without its three ~2^-16 order-2 limb terms a1 x b1, a0 x b2, a2 x b0 -- K 1152 ->
            # 768 -- and without forming q's and k's third limbs. a1 x b1 alone was -15 ms/step for 0.0002 PCC; the
            # other two -3 ms/step for 0.0023: restore them (QK_DROP_TERMS ((1, 1),) at 3 limbs) to buy PCC back)
            (_dit_precise, "QK_LIMBS", 2),
            # (and the exact linears unguarded too: lane sum + trailing limbs, no dense / negated check products)
            (_te_attention, "LINEAR_NO_GUARD", True),
            # (and their input-side lanes as 4, the masked-lane kernel's count: half the lane products)
            (_te_attention, "INPUT_LANES4", True),
            # (and the lead limb as ONE plain product, no exact lanes: [lead; lo] stacked, 2 row blocks, not 5 -- as the QK^T)
            (_te_attention, "INPUT_LANES1", True),
            # (and without the lo limb: the linears' input rounded to bf16, one product per weight)
            (_te_attention, "INPUT_DROP_LO", True),
            # (so the out-projection's input is gathered as bf16: the same values, half the link bytes)
            (_dit_attention, "OUT_GATHER_BF16", True),
            # (the q / k norms' tail + rotary embedding -- x * r, * w, the half products, sub / add, concat -- one pass)
            (_dit_attention, "RMS_ROPE", _guard_kernel.rms_rope if self.linear_kernel else None),
            # (the joint k / v concat -- text length off a tile boundary -- spliced in one pass, not untilize x2 +
            # concat + tilize)
            (_dit_attention, "ROW_CONCAT", _guard_kernel.row_concat if self.linear_kernel else None),
            # (the modulate kernel fed its raw operands: broadcasts and 1 + scale inside it, no ones multiplies / staging)
            (_dit_stack, "MODULATE_RAW", _guard_kernel.modulate_raw if self.weight_lane_split else None),
            # (with shift / scale read in place from the modulation vector: no slices for them; its float32 output is
            # not re-cast to float32 -- encoder_stack skips a same-dtype typecast)
            (_dit_stack, "MOD_PARAMS_DIRECT", True),
            # (the scattered residual updates' bias column slices cut once per weight, not per call)
            (_dit_attention, "BIAS_SLICE_CACHE", True),
            # (the scattered gated residual updates -- the bias add + addcmul -- as one C++ pass reading the residual and
            # the gate in place at the chip's columns: no gate slices, no gate / residual mesh_partitions)
            (_dit_attention, "GATED_RESID", _guard_kernel.gated_resid if self.linear_kernel else None),
            # (the P @ V tail -- the shared product's two column halves summed, + the lo product, / the row sums -- as one
            # C++ pass reading the halves in place: no slices, two adds and the divide fewer)
            (_dit_precise, "PV_TAIL", _guard_kernel.pv_tail if self.linear_kernel else None),
            # (the image and text attentions' shared keys: their exact QK^T's keys side formed once per block, its
            # column norms only if a guarded path reads them)
            (_dit_attention, "KEY_SIDE_SHARED", True),
            (_te_attention, "LAZY_B_NORMS", True),
            # (the one-product QK^T's [q hi | q hi] and [k hi | k lo] written by the limb split itself: no concats)
            (_te_attention, "QK1_KCAT", _guard_kernel.kcat_split if self.linear_kernel else None),
            # (the q / k norms' mean square -- x * x, its mean -- as one C++ pass: the mean's own SFPU sequence)
            (_dit_attention, "MEAN_SQ", _guard_kernel.mean_sq if self.linear_kernel else None),
            # (the softmax's row max with the scores' padding read as -inf in the same pass: no FillPad op)
            (_dit_attention, "ROW_MAX", _guard_kernel.row_max if self.linear_kernel else None),
            # (formed directly as 4 by one tt-lang pass, not as 8 + their pairwise sums, and without the negation)
            (_te_attention, "LANE_SPLIT", lanes_ttl.lanes4 if self.lane_split else None),
            # (and the 4 lanes + the lo limb stacked along M: one product per weight, its row blocks summed in one pass)
            (_te_attention, "INPUT_LANES_MSTACK", sum_parts if self.sum_parts else None),
            # (its stacked input -- the 4 lanes and the lo limb as 5 row blocks -- written by one tt-lang pass)
            (_te_attention, "LANES4_MSTACK", lanes_ttl.lanes4_mstack if self.lane_split else None),
            # (and the hi/lo input's lo product folded into the single-weight masked-lane kernel as one more lane)
            (_te_attention, "LANE_MASKED_LO", True),
            # (and the single-weight linears' bias as the kernel's starting output value: no float32 bias add pass;
            # inputs too small for the weight-lane path keep the separate add)
            (_te_attention, "LANE_MASKED_BIAS", True),
            # (the softmax's exp(s - max) and the P @ V limb split of it in one C++ pass; v's limbs once per attention)
            (_dit_precise, "EXP_SPLIT", exp_split if self.fused_tail else None),
            # (and the P @ V lo product's B, v's hi limb, staged in L1 per product when <= 3 MB: shard rung try)
            (_dit_precise, "PV_LO_B_L1_MAX_BYTES", 3 * 1024 * 1024),
            # (and its P @ V's two products of the hi limb as one against [v hi | v lo]: the probabilities read once)
            (_dit_precise, "PV_SHARE", True),
            # (and the softmax's row sum formed inside that pass as per-chunk partial sums: e itself never written)
            (_dit_precise, "EXP_ROWSUM", bool(self.fused_tail)),
            # (the out-projections' gathers run axis 0 first: _stubs/attention.py OUT_GATHER_COL_MAJOR)
            # (the exact all-reduces' 4-device axis as all_to_all + 1/4-sized sum + all_gather: half the link bytes)
            # (and the 2-device axis reduced on that 1/4 slice before the one all_gather back)
            (_dit_ccl, "A2A_REDUCE", bool(self.sum_parts)),
            # (the lanes-free K-stacked QK^T as one tt-lang pass at long key counts: full-K (7 x 3)-tile blocks, no float32
            # partial spill)
            (_te_attention, "QK_TTL", qk_ttl.qk if self.lane_split else None),
            # (and its row maxima formed by that kernel as it writes the scores: the softmax's max reads no scores back)
            (qk_ttl, "ROW_MAX", bool(self.lane_split)),
            (_dit_precise, "QK_ROW_MAX", qk_ttl.take_row_max if self.lane_split else None),
            # (the out-projection's gathered input in L1 when small: the traced 512-row case)
            (_dit_ccl, "GATHER_L1_MAX_BYTES", 4 * 1024 * 1024),
            # (and the other gathers -- the all_reduce's final gather of the updated residual -- when <= 8 MB)
            (_dit_ccl, "GATHER_ALL_L1_MAX_BYTES", 8 * 1024 * 1024),
            # (and the all_to_all reduces' slice sums written to L1 when small, as the vision tower's)
            (_guard_kernel, "SUM_PARTS_L1_MAX_BYTES", 8 * 1024 * 1024),
        )
        with contextlib.ExitStack() as stack:
            for module, name, fn in hooks:
                stack.enter_context(self._hook(module, name, fn))
            yield

    def denoise_step(self, st):
        """One denoising step on the persistent buffers: transformer forward + Euler update."""
        B, S, C = st.lat.shape[0], st.lat.shape[1], st.lat.shape[2]
        t = ttnn.repeat(ttnn.slice(st.sched, [0, 0], [1, 1]), (B, 1))  # [B, 1] = timestep / 1000
        dt = ttnn.reshape(ttnn.slice(st.sched, [0, 1], [1, 2]), (1, 1, 1))
        x_in = ttnn.concat([st.lat, st.image_latents], dim=1)
        # (the exact all-reduces' gathered partials summed in one fused pass, bit-identical to the slice + add chain;
        # and its exact linears -- the text encoder's split_linear -- with the encoders' fused hooks: the trailing
        # limbs' products at HiFi2 and the limb split in one pass too)
        # (its weight-lane linears' 8 lane copies formed once per linear, not once per row chunk; 96 MB output
        # chunks, so the FF down's 8192-row chunks take weight lanes too: 2 x 3072 <= 8192)
        # (and the 8 weight lanes as one K-stacked product: the input repeated 8x along K by the C++ repeat_k)
        # (and the guard's input row norms squared from the bf16 lead limb straight into float32)
        # (and those row norms' squares summed in the same C++ pass that squares them: row_sumsq)
        # (and the blocks' LayerNorm variance as the same one-read row sum of squares)
        # (and the QK^T's 8 lane products as one K-stacked product: q's lanes side by side along K by tt-lang)
        # (and its exact all-reduces gathered in 128 MB-per-partial row chunks: 2 per stream and axis, not 6)
        # (and the QK^T's lead k limb read from L1 by its lane / dense / negated products at 16-entry groups too)
        # (and the K-stacked lanes' products by the C++ masked-lane linear: x's lanes masked in L1, no 8x input copy)
        # (and the lanes the K-stack skips (the narrow out-proj) as ONE N-stacked full-grid product, summed by the C++
        # lane_cols_sum in one pass over its column blocks)
        # (and the guard's dense lead-limb product, which only checks the exact-lane sum and breaks a glitch's tie, at
        # HiFi3, the exact lane products' fidelity: HiFi2 trips the guard's 2^-12 slack and takes PCC to 0.898)
        # (and 128 MB score chunks: 1024-row x 3-head QK^T / softmax / P@V chunks, ~10 per layer instead of 21 at
        # 96 MB; 192 MB was slower then -- its larger float32 transients cost more than the dispatches saved; with the
        # QK^T at K=384 (QK_LANES1) 210 MB / 1792-row chunks -- 6 per head group, not 7 at 1536 -- are faster eager
        # and trace-neutral)
        with self._hook(_dit_ccl, "SUM_PARTS", self.sum_parts), self._hook(
            _te_attention, "DN_FIDELITY", ttnn.MathFidelity.HiFi3 if self.weight_lane_split else ttnn.MathFidelity.HiFi4
        ), self._hook(_dit_precise, "LANE_REUSE", bool(self.weight_lane_split)), self._hook(
            _dit_precise, "CHUNK_ROWS_BYTES", 210 * 1024 * 1024
        ), self._hook(
            _te_attention, "NORM_BF16_SQUARE", True
        ), self._hook(
            _te_attention, "NORM_SQUARE", square_ttl.square if self.weight_lane_split else None
        ), self._hook(
            _te_attention, "NORM_SUMSQ", row_sumsq if self.weight_lane_split else None
        ), self._hook(
            _dit_stack, "SUMSQ", row_sumsq if self.weight_lane_split else None
        ), self._hook(
            _dit_stack, "MODULATE", modulate_tail if self.weight_lane_split else None
        ), self._hook(
            _te_attention, "LANE_STACK_FIDELITY", ttnn.MathFidelity.HiFi3
        ), self._hook(
            _te_attention, "LANE_KSTACK", lanes_ttl.lanes8_stacked if self.lane_split else None
        ), self._hook(
            _te_attention, "LANE_STACK_MAX_K_PER_N", 4
        ), self._hook(
            _dit_ccl, "_CHUNK_BYTES", 128 * 1024 * 1024
        ), self._hook(
            _te_attention, "B_LIMB_L1_MIN_BATCH", 16
        ), self._hook(
            _te_attention, "LANE_STACK", repeat_k if self.weight_lane_split else None
        ), self._hook(
            _te_attention, "LANE_NSTACK", lane_cols_sum if self.weight_lane_split else None
        ), self._hook(
            _te_attention,
            "LANE_MASKED_MM",
            functools.partial(masked_lane_linear, lanes=DENOISE_MM_LANES) if self.weight_lane_split else None,
        ), self._hook(
            # (and two weights sharing the input in one pass over it)
            _te_attention,
            "LANE_MASKED_MM2",
            functools.partial(masked_lane_linear2, lanes=DENOISE_MM_LANES) if self.weight_lane_split else None,
        ), self._hook(
            _dit_attention, "HEAD_SPLIT", head_split if self.linear_kernel else None
        ), self._fused_tail(), self._denoise_extras():
            v = self.transformer(x_in, t, st.prompt, st.rotary)
        v = ttnn.slice(v, [0, 0, 0], [B, S, C])  # noise_pred[:, : latents.size(1)]
        ttnn.copy(ttnn.add(st.lat, ttnn.multiply(v, dt)), st.lat)
        n, w = st.n, _SCHED_COLS
        ttnn.copy(
            ttnn.concat([ttnn.slice(st.sched, [1, 0], [n, w]), ttnn.slice(st.sched, [0, 0], [1, w])], dim=0), st.sched
        )
        return st.lat

    def vae_decode(self, up, latents):
        h, w = up.latent_hw
        # (the encoder's bit-identical hooks: the precise convs' bf16 rounding in one pass, the shortcut linears'
        # small-weight kernel and fused product hooks)
        # (and the precise convs' exact-lane sums without their vote: no plain / negated conv runs, no vote tail)
        with self._hook(_vae_resident, "VOTE_TAIL", self.vote_tail), self._hook(
            _vae_resident, "ROUND_BF16", self.round_bf16
        ), self._hook(
            # (and the convs' row-major padded input rounded in place of layout: no tilize / untilize around it)
            _vae_resident,
            "ROUND_BF16_RM",
            _guard_kernel.round_bf16_rm if self.round_bf16 else None,
        ), self._hook(
            # (and the precise RMS norms' tail -- x * r, * scale, silu -- as one C++ pass)
            _vae_rms,
            "NORM_TAIL",
            _guard_kernel.norm_tail if self.round_bf16 else None,
        ), self._hook(
            # (and the single-frame feature cache holding the activation itself, not a whole-tensor copy of it)
            _wan_vae,
            "CACHE_TAIL_ALIAS",
            True,
        ), self._hook(_vae_resident, "EXACT_NO_VOTE", True), self._hook(
            _te_attention, "LINEAR_KERNEL", self.linear_kernel
        ), self._hook(
            # (the decoded image's spatial mesh gathers with one image row per CCL page, not one 3-channel pixel)
            _vae_batch_split,
            "SPATIAL_WIDE_GATHER",
            True,
        ), self._hook(
            _vae_attention,
            "QK_KCAT",
            True,
        ), self._hook(
            # (that product by the C++ 2-D split linear: cpp rung try)
            _vae_attention,
            "QK_KCAT_KERNEL",
            kcat_qk_cpp if self.lane_split else None,
        ), self._hook(
            # (its attention in 128 MB score chunks: 2048 query rows per pass over k's 512 tiles, 8 passes, not 22 --
            # the C++ QK^T re-reads k's limbs once per pass and row group, so the passes are its DRAM cost)
            _dit_precise,
            "CHUNK_ROWS_BYTES",
            128 * 1024 * 1024,
        ), self._fused_tail(
            exact_only=True
        ):
            return self.vae.decode(latents, h, w)

    # ---- the chained forward -------------------------------------------------------------------------
    def _sync_print(self, msg, t0=None):
        ttnn.synchronize_device(self.device)
        dt = "" if t0 is None else f" ({time.time() - t0:.1f} s)"
        print(f"[qwen_image_edit] {msg}{dt}", flush=True)

    def denoise(self, st, timesteps, use_trace=False, on_step=None):
        """The scheduler's loop: one step per timestep, all B samples in one program per step. Each step
        is synchronised and reported as it completes (a silent run looks hung)."""
        tid = None
        n = len(timesteps)
        t0 = time.time()
        try:
            for i, t in enumerate(timesteps):
                if tid is None:
                    self.denoise_step(st)
                    if use_trace and i + 1 < n:
                        tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                        self.denoise_step(st)
                        ttnn.end_trace_capture(self.device, tid, cq_id=0)
                        # the capture recorded the step without running it
                else:
                    ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
                self._sync_print(f"denoise step {i + 1}/{n} t={float(t):.2f}", t0)
                if on_step is not None:
                    on_step(i, st)
        finally:
            if tid is not None:
                ttnn.release_trace(self.device, tid)
        return st.lat

    def forward(self, up, use_trace=False, on_step=None):
        """encoded inputs (on device) -> dict(image [B, 3, H, W] in [0, 1], latents, prompt_embeds, image_latents)."""
        t0 = time.time()
        img_emb = self.vision_encode(up)
        self._sync_print("vision_encode done", t0)
        prompt = self.text_encode(up, img_emb)
        self._sync_print("text_encode done", t0)
        image_latents = self.vae_encode(up)
        self.vae.release_buffers()
        self._sync_print("vae_encode done", t0)
        st = self.denoise_setup_state(up, prompt, image_latents)
        latents = self.denoise(st, up.timesteps, use_trace=use_trace, on_step=on_step)
        image = self.vae_decode(up, latents)
        self.vae.release_buffers()
        self._sync_print("vae_decode done", t0)
        return {"image": image, "latents": latents, "prompt_embeds": prompt, "image_latents": image_latents}

    # ---- trace contract (per stage) --------------------------------------------------------------------
    def _stage_inputs(self, B=None):
        """Host inputs of every stage for the published example at batch B, from the HF golden's recorded
        stage tensors (reference/golden.py) when they are cached for these seeds."""
        from models.demos.qwen_image_edit.reference import golden as G

        B = I.batch_size_from_env() if B is None else B
        enc = I.encode_inputs(B)
        try:
            g = G.load_golden(enc, build=False)
        except FileNotFoundError:
            g = None
        return enc, g

    def _stage_reference(self, name):
        enc, g = self._stage_inputs()
        if g is not None:
            return enc, g
        # no cached golden for these seeds: run the upstream TT stages once on the same encoded inputs
        up = self.upload_inputs(enc)
        img = self.vision_encode(up)
        prompt = self.text_encode(up, img)
        lat = self.vae_encode(up)
        self.vae.release_buffers()
        return enc, {
            "image_embeds": to_host(img, self.device),
            "prompt_embeds": to_host(prompt, self.device),
            "image_latents": to_host(lat, self.device),
            "latents_final": enc.latents,
        }

    def _stage_upload(self, enc):
        """ONE device upload of an encoded input, shared by every stage's setup. The perf harness runs
        every <stage>_trace_setup before capturing any stage; with one upload per setup the five copies
        (~130 MB per chip at B=32) left denoise and vae_decode short of DRAM (bank_manager TT_FATAL).
        Each stage gets a shallow copy, so the tensors a setup attaches stay that stage's own."""
        import copy

        cache = self.__dict__.setdefault("_uploads", {})
        k = enc.key()
        if k not in cache:
            cache[k] = self.upload_inputs(enc)
        return copy.copy(cache[k])

    def _enter_stage(self, name):
        """Free the previous stage's per-shape scratch (the VAE's halo buffers) when a DIFFERENT stage's
        step starts. The perf harness captures + replays the stages back to back with no hook between
        them, so the halo buffers vae_encode cached stayed resident and at B=32 denoise / vae_decode then
        failed allocating (bank_manager TT_FATAL). The previous stage's trace is already released by
        then; repeated calls of the SAME stage keep them (its trace replays against them)."""
        if self._active_stage != name:
            self.vae.release_buffers()
            self._active_stage = name

    # vision_encode
    def vision_encode_trace_inputs(self):
        return self._stage_inputs()[0]

    def vision_encode_trace_setup(self, inputs):
        self._trace["vision_encode"] = self._stage_upload(inputs)

    def vision_encode_trace_step(self):
        self._enter_stage("vision_encode")
        return self.vision_encode(self._trace["vision_encode"])

    def vision_encode_trace_items(self):
        enc = (
            self._trace["vision_encode"].enc
            if "vision_encode" in self._trace
            else I.encode_inputs(I.batch_size_from_env())
        )
        return int(enc.vl["pixel_values"].shape[0])  # patch tokens over all B images

    # text_encode
    def text_encode_trace_inputs(self):
        enc, g = self._stage_reference("text_encode")
        emb = g.get("image_embeds")
        return {"enc": enc, "image_embeds": emb}

    def text_encode_trace_setup(self, inputs):
        up = self._stage_upload(inputs["enc"])
        emb = inputs.get("image_embeds")
        up.image_embeds = self.vision_encode(up) if emb is None else _replicated(self.device, emb.to(torch.float32))
        self._trace["text_encode"] = up

    def text_encode_trace_step(self):
        self._enter_stage("text_encode")
        up = self._trace["text_encode"]
        return self.text_encode(up, up.image_embeds)

    def text_encode_trace_items(self):
        up = self._trace.get("text_encode")
        ids = up.enc.vl["input_ids"] if up is not None else I.encode_inputs(I.batch_size_from_env()).vl["input_ids"]
        return int(ids.numel())  # B x sequence tokens through the 28 layers

    # vae_encode
    def vae_encode_trace_inputs(self):
        return self._stage_inputs()[0]

    def vae_encode_trace_setup(self, inputs):
        self._trace["vae_encode"] = self._stage_upload(inputs)

    def vae_encode_trace_step(self):
        self._enter_stage("vae_encode")
        return self.vae_encode(self._trace["vae_encode"])

    def vae_encode_trace_items(self):
        up = self._trace.get("vae_encode")
        enc = up.enc if up is not None else I.encode_inputs(I.batch_size_from_env())
        return enc.batch * self._conv_items("encoder", (1, 3, 1, enc.height, enc.width))

    # denoise
    def denoise_trace_inputs(self):
        enc, g = self._stage_reference("denoise")
        return {"enc": enc, "prompt_embeds": g["prompt_embeds"], "image_latents": g["image_latents"]}

    def denoise_trace_setup(self, inputs):
        enc = inputs["enc"]
        up = self._stage_upload(enc)
        il = inputs["image_latents"].to(torch.float32)
        if il.dim() == 5:  # golden records the unpacked [B, C, 1, h, w] image latents
            from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit import QwenImageEditPipeline

            b, c, _, h, w = il.shape
            il = QwenImageEditPipeline._pack_latents(il, b, c, h, w)
        st = self.denoise_setup_state(
            up, _replicated(self.device, inputs["prompt_embeds"].to(torch.float32)), _replicated(self.device, il)
        )
        self._trace["denoise"] = (up, st)

    def denoise_trace_step(self):
        self._enter_stage("denoise")
        return self.denoise_step(self._trace["denoise"][1])

    def denoise_trace_items(self):
        if "denoise" in self._trace:
            st = self._trace["denoise"][1]
            return int(st.B * (st.lat.shape[1] + st.image_latents.shape[1] + st.prompt.shape[1]))
        enc = I.encode_inputs(I.batch_size_from_env())
        s_img = enc.latents.shape[1] * len(enc.img_shapes)
        return int(enc.batch * (s_img + enc.vl["input_ids"].shape[1] - I.PROMPT_TEMPLATE_DROP))

    def denoise_trace_repeats(self):
        """How many times ONE EDIT runs denoise_trace_step: the schedule's own length.

        Every other stage runs once per edit; this one runs once per timestep, and the traced pass
        times each stage exactly once. Unstated, a millisecond saved in the step that runs 50 times
        is ranked like one saved in a stage that runs once -- and this stage is ~99% of a request.
        The rows of the table the step rolls ARE the schedule (upload: sched = zeros(len(timesteps),
        _SCHED_COLS)), so the count is the scheduler's, not a number written here: a run with
        --steps 20 states 20.
        """
        if "denoise" in self._trace:
            return int(self._trace["denoise"][1].n)
        return int(I.encode_inputs(I.batch_size_from_env()).num_inference_steps)

    # vae_decode
    def vae_decode_trace_inputs(self):
        enc, g = self._stage_reference("vae_decode")
        lat = g["step_latents"][-1] if "step_latents" in g else g["latents_final"]
        return {"enc": enc, "latents": lat}

    def vae_decode_trace_setup(self, inputs):
        up = self._stage_upload(inputs["enc"])
        up.final_latents = _replicated(self.device, inputs["latents"].to(torch.float32))
        self._trace["vae_decode"] = up

    def vae_decode_trace_step(self):
        self._enter_stage("vae_decode")
        up = self._trace["vae_decode"]
        return self.vae_decode(up, up.final_latents)

    def vae_decode_trace_items(self):
        up = self._trace.get("vae_decode")
        enc = up.enc if up is not None else I.encode_inputs(I.batch_size_from_env())
        h, w = enc.latent_hw
        return enc.batch * self._conv_items("decoder", (1, int(self.hf.vae.config.z_dim), 1, h, w))

    def _conv_items(self, part, shape):
        """Items one image retires in a conv stack, in the 2 x params x items sense: each conv applies its
        weights once per output voxel, so items = sum(weights x output voxels) / sum(weights). Read from
        the HF module's own conv output shapes (one hook pass on a zero input, cached)."""
        key = (part, tuple(shape))
        cache = self.__dict__.setdefault("_items_cache", {})
        if key not in cache:
            mod = getattr(self.hf.vae, part)
            convs = [m for m in mod.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Conv3d))]
            work, hooks = [], []
            for m in convs:
                hooks.append(
                    m.register_forward_hook(lambda m, i, o: work.append((m.weight.numel(), o.numel() // o.shape[1])))
                )
            try:
                with torch.no_grad():
                    mod(torch.zeros(shape))
            finally:
                for h in hooks:
                    h.remove()
            params = sum(m.weight.numel() for m in convs)
            cache[key] = max(1, int(round(sum(p * v for p, v in work) / params)))
        return cache[key]


def build_pipeline(
    device,
    model=None,
    layers=None,
    vision_encode_layers=None,
    text_encode_layers=None,
    denoise_layers=None,
    tracker=None,
    precise=True,
    image_hw=None,
    **_demo_kwargs,
):
    """Construct and RETURN the resident pipeline object (it is not run here).

    layers caps every repeated stack (None = full depth); <stage>_layers overrides it for that stage's
    stack (vision tower, LM, transformer). model: an HF QwenImageEditPipeline to build from (default:
    the checkpoint, float32). image_hw: the (height, width) the condition images will be encoded at, which
    is what the VAE lays its stacks out for -- None keeps the layout that fits the default area. Demo kwargs
    (prompt, image, ...) are accepted and ignored."""
    return TtQwenImageEditPipeline(
        device,
        hf=model,
        layers=layers,
        vision_encode_layers=vision_encode_layers,
        text_encode_layers=text_encode_layers,
        denoise_layers=denoise_layers,
        tracker=tracker,
        precise=precise,
        image_hw=image_hw,
    )


def run_image_edit(pipe, enc: I.EncodedInputs, use_trace=False, on_step=None, observe_host_ops=False):
    """THE chained forward shared by demo and test: encoded inputs -> edited images (device tensor).

    observe_host_ops: run the forward (everything after the input upload) under the host-op observer and
    return its verdict as out["host_ops"]."""
    up = pipe.upload_inputs(enc)
    if not observe_host_ops:
        return pipe.forward(up, use_trace=use_trace, on_step=on_step)
    from scripts.tt_hw_planner import host_op_observer

    with host_op_observer.observe_host_ops() as ops:
        out = pipe.forward(up, use_trace=use_trace, on_step=on_step)
    out["host_ops"] = host_op_observer.verdict(list(ops))
    return out


# ---- self-tests (zero-arg entry points for the harness probes) ---------------------------------------
def _open_default_mesh():
    from models.demos.qwen_image_edit.demo.mesh import open_mesh

    return open_mesh()


def _close_default_mesh(device):
    from models.demos.qwen_image_edit.demo.mesh import close_mesh

    close_mesh(device)


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def trace_capture_selftest(device=None, layers=2, batch=2):
    """For EACH stage: set up, run it eagerly (compile + reference), capture ONE step, replay it, compare,
    release the trace before the next stage. True only if every stage captured and matched.

    batch: whether a stage captures does not depend on B, and at the e2e batch (32) the VAE stages alone
    run ~4 min per pass (x3 passes here). 2 keeps the VAE's 2-row batch split; the stage inputs are
    built at the batch the env names, so it is pinned for the duration of the selftest."""
    import os

    from models.experimental.perf_automation.agent.perf_adapter import BATCH_ENV

    own = device is None
    device = _open_default_mesh() if own else device
    ok = True
    prev_batch = os.environ.get(BATCH_ENV)
    os.environ[BATCH_ENV] = str(int(batch))
    try:
        pipe = build_pipeline(device, layers=layers)
        for stage in PIPELINE_STAGES:
            setup = getattr(pipe, f"{stage}_trace_setup")
            step = getattr(pipe, f"{stage}_trace_step")
            setup(getattr(pipe, f"{stage}_trace_inputs")())
            snap = None
            if stage == "denoise":
                st = pipe._trace["denoise"][1]
                snap = (ttnn.clone(st.lat), ttnn.clone(st.sched))
            ref = to_host(step(), device)
            if snap is not None:  # rewind the in-place state so the replay starts where the eager step did
                ttnn.copy(snap[0], st.lat)
                ttnn.copy(snap[1], st.sched)
            tid = ttnn.begin_trace_capture(device, cq_id=0)
            out = step()
            ttnn.end_trace_capture(device, tid, cq_id=0)
            ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
            got = to_host(out, device)
            ttnn.release_trace(device, tid)
            pcc = _pcc(got, ref)
            print(f"[trace_selftest] {stage}: captured + replayed, trace-vs-eager pcc {pcc:.6f}", flush=True)
            ok = ok and pcc >= 0.9999
            pipe.vae.release_buffers()
            pipe._trace.pop(stage, None)
    finally:
        if prev_batch is None:
            os.environ.pop(BATCH_ENV, None)
        else:
            os.environ[BATCH_ENV] = prev_batch
        if own:
            _close_default_mesh(device)
    return bool(ok)


def host_op_selftest(device=None, layers=2, batch=2, on_step=None):
    """Run the whole forward (encoded inputs -> image) under the host-op observer. Input encoding,
    weight build and the input upload happen OUTSIDE the observed region; every stage runs inside it."""
    from scripts.tt_hw_planner import host_op_observer

    own = device is None
    device = _open_default_mesh() if own else device
    try:
        pipe = build_pipeline(device, layers=layers)
        enc = I.encode_inputs(batch)
        pipe.forward(pipe.upload_inputs(enc))  # warm-up: program compile + per-shape device buffers
        up = pipe.upload_inputs(enc)
        with host_op_observer.observe_host_ops() as ops:
            out = pipe.forward(up, on_step=on_step)
        ttnn.synchronize_device(device)
        v = host_op_observer.verdict(list(ops))
        v["output_shape"] = list(out["image"].shape)
        return v
    finally:
        if own:
            _close_default_mesh(device)
