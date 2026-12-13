# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Native TTNN, tensor-parallel port of the QwenImage block stack (`transformer_blocks`, all 60
`QwenImageTransformerBlock`s applied in order). Per block (diffusers QwenImageTransformerBlock):

    img_mod = Linear(SiLU(temb)) -> (shift1, scale1, gate1, shift2, scale2, gate2)   (txt likewise)
    img_m   = LN(img) * (1 + scale1) + shift1                                        (txt likewise)
    a_img, a_txt = joint_attention(img_m, txt_m)
    img    += gate1 * a_img ;  img += gate2 * MLP(LN(img) * (1 + scale2) + shift2)   (txt likewise)

Returns cat([txt, img], dim=1), matching the test's stack reference.

Tensor parallel (TP = mesh size, or one mesh axis via _ccl.tp_axis):
  * img_mod / txt_mod: COLUMN-parallel (output features split) + all_gather, so every chip holds the
    full modulation vector.
  * attention: the graduated TP attention stub (heads split, row-parallel out + all_reduce).
  * FeedForward: proj (3072 -> 12288) COLUMN-parallel, GELU(tanh) local, out (12288 -> 3072)
    ROW-parallel + all_reduce, bias added once after the reduce.
  * LayerNorm (no affine), biases of row-parallel layers and the residual streams are replicated.

Numerics: the residual streams, LayerNorm and modulation stay in float32; matmul inputs are bf16
with float32 accumulation.
"""
from __future__ import annotations

import torch

import ttnn
from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import _ccl, _precise
from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs.attention import TtQwenJointAttention
from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs.feed_forward import TtQwenFeedForward


def _is_mesh(device):
    return isinstance(device, ttnn.MeshDevice) and device.get_num_devices() > 1


def _replicated(t, device, dtype=ttnn.float32):
    kw = {"mesh_mapper": ttnn.ReplicateTensorToMesh(device)} if isinstance(device, ttnn.MeshDevice) else {}
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, **kw)


def _sharded(t, device, dim, dtype=ttnn.bfloat16):
    if _is_mesh(device):
        return _ccl.from_torch(t.contiguous(), dtype, device, _ccl.shard_mapper(device, dim))  # TP axis: _ccl.tp_axis
    return _replicated(t, device, dtype=dtype)


def _as_tt(t, device, dtype=ttnn.float32):
    if t is None or isinstance(t, ttnn.Tensor):
        return t
    if t.is_complex():
        t = torch.cat([t.real, t.imag], dim=-1)
    return _replicated(t.to(torch.float32), device, dtype=dtype)


# the blocks of one forward share temb's SiLU and its bf16 limbs (split once into L1) for their modulation linears
SHARE_TEMB_LIMBS = False
_TEMB_CACHE = {}
# skip the modulated activations' typecast when they already have the target dtype (precise: float32 ->
# float32, a full copy)
SKIP_SAME_CAST = False
# fn(x, 1 + scale, shift, eps) -> LN(x) * (1 + scale) + shift in one call (e.g. a fused kernel), or None to run the
# ops; None: the stock LayerNorm + modulation chain
MODULATE_FN = None
# MODULATE_FN(..., split=True) -> (y, (hi, lo)): the modulated activation's bf16 limbs made in the same pass and
# registered with _precise.register_split (y itself is then not written: its consumers only split it)
MODULATE_SPLIT = False
# the six modulation tables as [B, dim] (B <= 32: item b in row b of one tile row) instead of reshaped to [B, 1, dim];
# the fused LayerNorm and gated-sum kernels read row b, the stock fallbacks reshape (False: [B, 1, dim])
TABLE_ROWS = False
# with TABLE_ROWS: the modulation's all_gather lands in L1 and only the six sliced tables are written to DRAM
MOD_GATHER_L1 = False
# MODULATE_FN(..., hi_only=True) where only the hi limb is read (a hi-only gather; the text stream's hi-only q/k/v
# and FF up): the lo limb is not written
MODULATE_HI_ONLY = False
# a sliced stream's MODULATE_FN(..., split=True, packed=True) writes its limbs stacked in one tensor, gathered by one
# all_gather and read from there by the fused limb linears (_precise.PackedLimbs); False: two limb tensors, two gathers
GATHER_PACKED = False
# a sliced stream's modulated activation gathered as its bf16 hi limb only (half the fabric bytes); the lo limb read
# by the limb linears is a persistent zero tensor (bf16 activation precision); False: both limbs gathered
GATHER_HI_ONLY = False
_ZERO_LO = {}
# with SHARE_TEMB_LIMBS: temb's limbs stacked as row blocks (_precise.StackedLimbs): each modulation linear one matmul
STACK_TEMB_LIMBS = False


def _t3(t):
    """A [B, dim] modulation table (TABLE_ROWS) as [B, 1, dim] for ttnn broadcasting; 3-D tables as they are."""
    return ttnn.reshape(t, (int(t.shape[0]), 1, int(t.shape[1]))) if len(t.shape) == 2 else t


class _TtBlock:
    def __init__(self, device, block, hifi, tp):
        self.device = device
        self.tp_axis = _ccl.get_tp_axis()
        self.hifi = hifi
        self.tp = tp
        self.dim = block.dim
        self.eps = float(block.img_norm1.eps)
        self.attn = TtQwenJointAttention(device, block.attn)

        def col(lin, dtype_b=ttnn.float32):
            w = lin.weight.detach().to(torch.float32)
            b = lin.bias.detach().to(torch.float32)
            return _sharded(w.t(), device, dim=-1), _sharded(b.reshape(1, -1), device, dim=-1, dtype=dtype_b)

        self.img_mod = col(block.img_mod[1])
        self.txt_mod = col(block.txt_mod[1])
        # The graduated FeedForward port (column/row-parallel + all_reduce, bias once) for both streams.
        self.img_ff = TtQwenFeedForward(device, block.img_mlp)
        self.txt_ff = TtQwenFeedForward(device, block.txt_mlp, txt=True)

    def _gather(self, y):
        if self.tp > 1:
            y = _ccl.all_gather(y, self.device, dim=-1, axis=self.tp_axis)
        return y

    def _mod_params(self, silu_temb, wb, parts=None):
        """[B, 6*dim] float32 -> six [B, 1, dim] tensors (shift1, scale1, gate1, shift2, scale2, gate2)."""
        w, b = wb
        if _precise.ENABLED:
            y = _precise.linear(silu_temb, w, bias=b, parts=parts)
        else:
            y = ttnn.linear(silu_temb, w, bias=b, dtype=ttnn.float32, compute_kernel_config=self.hifi)
        if MOD_GATHER_L1 and self.tp > 1 and TABLE_ROWS and y.shape[0] <= 32:
            # the gathered [B, 6*dim] in L1 only while the six tables are sliced out of it into DRAM
            for ax in _ccl.mesh_axes(self.device, self.tp_axis):
                y = ttnn.all_gather(
                    y,
                    dim=1,
                    cluster_axis=ax,
                    num_links=1,
                    topology=ttnn.Topology.Linear,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )
            B, d = y.shape[0], self.dim
            dram = ttnn.DRAM_MEMORY_CONFIG
            out = [ttnn.slice(y, (0, i * d), (B, (i + 1) * d), memory_config=dram) for i in range(6)]
            ttnn.deallocate(y)
            return out
        y = self._gather(y)  # [B, 6*dim] (column shards concatenate in order)
        B = y.shape[0]
        d = self.dim
        if TABLE_ROWS and B <= 32:  # [B, dim] tables (item b in row b of one tile row), no [B, 1, dim] reshape
            return [ttnn.slice(y, (0, i * d), (B, (i + 1) * d)) for i in range(6)]
        return [ttnn.reshape(ttnn.slice(y, (0, i * d), (B, (i + 1) * d)), (B, 1, d)) for i in range(6)]

    def _ln(self, x):  # LayerNorm without affine, float32
        mu = ttnn.mean(x, dim=-1, keepdim=True, compute_kernel_config=self.hifi)
        xc = ttnn.subtract(x, mu)
        var = ttnn.mean(ttnn.multiply(xc, xc), dim=-1, keepdim=True, compute_kernel_config=self.hifi)
        return ttnn.multiply(xc, ttnn.rsqrt(ttnn.add(var, self.eps)))

    def _modulate_slice(self, x, shift, scale):
        """x a _ccl.Sliced slice (its tokens or its batch items): LN + modulation of this device's rows only
        (LayerNorm is per token, the tables per batch item), then all_gather of the result's bf16 limbs -> a stand-in
        of the full stream's shape whose limbs are registered (nothing reads its values); None when it does not fit."""
        if not (MODULATE_FN is not None and MODULATE_SPLIT and _precise.ENABLED and SKIP_SAME_CAST):
            return None
        scale1 = ttnn.add(scale, 1.0)
        kw = {"packed": True} if GATHER_PACKED and not GATHER_HI_ONLY else {}
        if GATHER_HI_ONLY and MODULATE_HI_ONLY:  # only hi is gathered: lo need not be written
            kw["hi_only"] = True
        if x.dim == 0 and int(shift.shape[0]) > 1:  # a slice of the batch items: their own modulation rows
            if len(shift.shape) == 2:  # whole [B, dim] tables, each device reading its own items' rows
                kw["batch_split"] = (int(x.shape[0]) // int(x.t.shape[0]), x.axis)
            else:
                scale1 = ttnn.mesh_partition(scale1, dim=0, cluster_axis=x.axis)
                shift = ttnn.mesh_partition(shift, dim=0, cluster_axis=x.axis)
        r = MODULATE_FN(x.t, scale1, shift, self.eps, split=True, **kw)
        if r is None:
            return None
        y, limbs = r
        ttnn.deallocate(y)
        if GATHER_HI_ONLY:
            hi, lo = limbs
            hi_full = x.gather_part(hi)
            ttnn.deallocate(hi)
            ttnn.deallocate(lo)
            key = (tuple(hi_full.padded_shape), hi_full.dtype)
            if key not in _ZERO_LO:
                _ZERO_LO[key] = ttnn.zeros(
                    hi_full.shape,
                    dtype=hi_full.dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                _precise.ZERO_LO.add(id(_ZERO_LO[key]))
            parts = (hi_full, _ZERO_LO[key])
        elif GATHER_PACKED:
            # stacked [2, ...] limbs gather along the slice dim one further in; paired ones are laid out like x
            parts = _precise.PackedLimbs(x.gather_part(limbs, lead=0 if limbs.dtype == ttnn.float32 else 1))
            ttnn.deallocate(limbs)
        else:
            hi, lo = limbs
            parts = (x.gather_part(hi), x.gather_part(lo))
            ttnn.deallocate(hi)
            ttnn.deallocate(lo)
        full = ttnn.allocate_tensor_on_device(
            ttnn.Shape(x.shape), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
        )
        _precise.register_split(full, parts)
        return full

    def _modulate(self, x, shift, scale, hi_only=False):
        """hi_only: every reader of the result's limbs takes the hi limb alone (MODULATE_HI_ONLY: lo not written)."""
        if isinstance(x, _ccl.Sliced):
            y = self._modulate_slice(x, shift, scale)
            if y is not None:
                return y
            x = x.gather()
        if MODULATE_FN is not None:
            if MODULATE_SPLIT and _precise.ENABLED and SKIP_SAME_CAST:
                # the modulated activation is only ever split into its bf16 limbs (q/k/v, FF up): make them here
                kw = {"hi_only": True} if hi_only and MODULATE_HI_ONLY else {}
                r = MODULATE_FN(x, ttnn.add(scale, 1.0), shift, self.eps, split=True, **kw)
                if r is not None:
                    _precise.register_split(r[0], r[1])
                    return r[0]
            y = MODULATE_FN(x, ttnn.add(scale, 1.0), shift, self.eps)
            if y is not None:
                return y
        shift, scale = _t3(shift), _t3(scale)
        return ttnn.add(ttnn.multiply(self._ln(x), ttnn.add(scale, 1.0)), shift)

    def attn_txt_hi_only(self):
        from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import attention as _attention

        return bool(_attention.TXT_QKV_HI_ONLY) and bool(getattr(self.attn, "fused_qkv", False))

    def ff_txt_hi_only(self):
        from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import feed_forward as _ff

        return bool(_ff.TXT_UP_HI_ONLY) and bool(getattr(self.txt_ff, "txt", False))

    def __call__(self, img, txt, silu_temb, rotary, mask, temb_parts=None):
        i_sh1, i_sc1, i_g1, i_sh2, i_sc2, i_g2 = self._mod_params(silu_temb, self.img_mod, temb_parts)
        t_sh1, t_sc1, t_g1, t_sh2, t_sc2, t_g2 = self._mod_params(silu_temb, self.txt_mod, temb_parts)

        mdt = ttnn.float32 if _precise.ENABLED else ttnn.bfloat16
        cast = lambda t: t if SKIP_SAME_CAST and t.dtype == mdt else ttnn.typecast(t, mdt)  # noqa: E731
        img_m = cast(self._modulate(img, i_sh1, i_sc1))
        txt_m = cast(self._modulate(txt, t_sh1, t_sc1, hi_only=self.attn_txt_hi_only()))

        # residual += gate * branch; a TP reduce may apply it on its own slice (_ccl.gated_residual), else here
        def gated(r, g, branch, entry):
            if entry is not None and entry.out is not None:
                return entry.out
            return ttnn.add(_ccl.unslice(r), ttnn.multiply(_t3(g), branch))

        # need_txt False (set on the last block by its caller): the text stream's outputs are not used after this
        # block, so its attention output projection, FF and residual updates are skipped (txt is returned as is).
        # Both streams may stay each device's slice between their updates (_ccl.KEEP_SLICES: the image's tokens, the
        # text's batch items): only their modulated activations' limbs are gathered.
        need_txt = getattr(self, "need_txt", True)
        with _ccl.gated_residual((i_g1, img), keep=True) as e_img, _ccl.gated_residual(
            *(((t_g1, txt),) if need_txt else ()), keep=True
        ) as e_txt:
            a_img, a_txt = self.attn(img_m, txt_m, attention_mask=mask, image_rotary_emb=rotary, need_txt=need_txt)
        img = gated(img, i_g1, a_img, e_img[0] if e_img else None)
        if need_txt:
            txt = gated(txt, t_g1, a_txt, e_txt[0] if e_txt else None)

        with _ccl.gated_residual((i_g2, img), keep=True) as e:
            f = self.img_ff(self._modulate(img, i_sh2, i_sc2))
        img = gated(img, i_g2, f, e[0] if e else None)
        if need_txt:
            with _ccl.gated_residual((t_g2, txt), keep=True) as e:
                f = self.txt_ff(self._modulate(txt, t_sh2, t_sc2, hi_only=self.ff_txt_hi_only()))
            txt = gated(txt, t_g2, f, e[0] if e else None)
        return img, txt


class TtQwenBlockStack:
    def __init__(self, device, torch_module):
        self.device = device
        blocks = torch_module.blocks if hasattr(torch_module, "blocks") else torch_module
        self.tp_axis = _ccl.get_tp_axis()  # mesh axis of the TP split (None = every device)
        self.tp = _ccl.tp_size(device, self.tp_axis)
        self.hifi = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        for blk in blocks:
            assert not getattr(blk, "zero_cond_t", False), "zero_cond_t (modulate_index) path not ported"
        self.blocks = [_TtBlock(device, blk, self.hifi, self.tp) for blk in blocks]

    def __call__(self, *args, **kwargs):
        img, txt = self.run_streams(*args, **kwargs)
        return ttnn.concat([_ccl.unslice(txt), _ccl.unslice(img)], dim=1)

    def run_streams(
        self,
        hidden_states,
        encoder_hidden_states=None,
        encoder_hidden_states_mask=None,
        temb=None,
        image_rotary_emb=None,
        joint_attention_kwargs=None,
        modulate_index=None,
    ):
        """Apply every block; returns the (img, txt) float32 streams without concatenating them (img may be a
        _ccl.Sliced token slice with _ccl.KEEP_SLICES; _ccl.unslice gathers it)."""
        assert modulate_index is None, "modulate_index path not ported"
        d = self.device

        def stream(t):
            if isinstance(t, _ccl.Sliced):
                return t
            t = _as_tt(t, d)
            return t if t.dtype == ttnn.float32 else ttnn.typecast(t, ttnn.float32)

        img = stream(hidden_states)
        txt = stream(encoder_hidden_states)

        temb_arg = temb
        temb = _as_tt(temb, d)
        if temb.dtype != ttnn.float32:
            temb = ttnn.typecast(temb, ttnn.float32)
        temb_parts = None
        share = SHARE_TEMB_LIMBS and _precise.ENABLED and _precise.SPLIT_FN is not None
        if share and isinstance(temb_arg, ttnn.Tensor):
            # every block of a forward gets the same temb: its SiLU and bf16 limbs (in L1) once, not per block
            if _TEMB_CACHE.get("temb") is not temb_arg:
                _TEMB_CACHE.clear()
                silu = ttnn.silu(temb)
                parts = _precise.SPLIT_FN(silu, ttnn.L1_MEMORY_CONFIG)
                if STACK_TEMB_LIMBS and len(silu.shape) == 2:
                    # hi and lo as the row blocks of one [2 * mp, dim] tensor (each zero-padded to whole tiles):
                    # one matmul per modulation linear, reading its weight once for both limbs (in DRAM: a tensor
                    # held in L1 through the forward clashes with the fused limb kernels' static CBs)
                    dram, rows = ttnn.DRAM_MEMORY_CONFIG, int(silu.shape[0])
                    # <= 16 rows: both limbs in ONE tile row (hi rows 0..15, lo rows 16..31) with a face-sum epilogue
                    mp = 16 if rows <= 16 and _precise.FACE_SUM_BIAS_FN is not None else -(-rows // 32) * 32
                    pad = lambda t: ttnn.pad(t, [(0, mp - rows), (0, 0)], 0.0, memory_config=dram)
                    padded = [pad(t) for t in parts]
                    stacked = ttnn.concat(padded, dim=0, memory_config=dram)
                    for t in padded:
                        ttnn.deallocate(t)
                    parts = _precise.StackedLimbs(stacked, rows, mp, parts)
                _TEMB_CACHE.update(temb=temb_arg, silu=silu, parts=parts)
            silu_temb, temb_parts = _TEMB_CACHE["silu"], _TEMB_CACHE["parts"]
        else:
            silu_temb = ttnn.silu(temb) if _precise.ENABLED else ttnn.typecast(ttnn.silu(temb), ttnn.bfloat16)

        rotary = None
        if image_rotary_emb is not None:
            rotary = tuple(_as_tt(f, d) for f in image_rotary_emb)

        mask = (joint_attention_kwargs or {}).get("attention_mask")
        mask = _as_tt(mask, d)
        if mask is None and encoder_hidden_states_mask is not None:
            # Same joint mask QwenImageTransformer2DModel builds: [text_mask, ones for image].
            m = encoder_hidden_states_mask
            if isinstance(m, ttnn.Tensor):
                m = ttnn.to_torch(m, mesh_composer=ttnn.ConcatMeshToTensor(d, dim=0))[: m.shape[0]]
            B, S_img = hidden_states.shape[0], hidden_states.shape[1]
            m = torch.cat([m.to(torch.float32), torch.ones(B, S_img)], dim=1)[:, None, None, :]
            mask = _as_tt(m, d)

        for blk in self.blocks:
            img, txt = blk(img, txt, silu_temb, rotary, mask, temb_parts)
        return img, txt


def build(device, torch_module=None):
    return TtQwenBlockStack(device, torch_module)


def encoder_stack(device, torch_module=None):
    return TtQwenBlockStack(device, torch_module)
