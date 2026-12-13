# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Native TTNN, tensor-parallel port of the QwenImage FeedForward (`transformer_blocks.N.img_mlp` /
`txt_mlp`, diffusers FeedForward with activation_fn="gelu-approximate"):

    out = net[2](GELU_tanh(net[0].proj(x)))        3072 -> 12288 -> 3072

Tensor parallel (TP = mesh size, or one mesh axis via _ccl.tp_axis): net[0].proj is COLUMN-parallel (hidden features split, bias split
with it), GELU is local, net[2] is ROW-parallel followed by all_reduce; its bias is replicated and
added once after the reduce. Matmul inputs are bf16 with float32 accumulation.
"""
from __future__ import annotations

import torch

import ttnn
from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs import _ccl, _precise


def _is_mesh(device):
    return isinstance(device, ttnn.MeshDevice) and device.get_num_devices() > 1


def _replicated(t, device, dtype=ttnn.float32):
    kw = {"mesh_mapper": ttnn.ReplicateTensorToMesh(device)} if isinstance(device, ttnn.MeshDevice) else {}
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, **kw)


def _sharded(t, device, dim, dtype=ttnn.bfloat16):
    if _is_mesh(device):
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            mesh_mapper=_ccl.shard_mapper(device, dim),  # TP axis: see _ccl.tp_axis
        )
    return _replicated(t, device, dtype=dtype)


# the text stream's FF (txt_mlp): its up projection from the input's bf16 hi limb only (a known-zero lo: no lo @ w
# product), and its weights' dtype (None: bfloat16)
TXT_UP_HI_ONLY = False
TXT_DTYPE = None
# the text FF up / down projections' math fidelity on the stock path (None: HiFi4)
TXT_UP_FIDELITY = None
TXT_DOWN_FIDELITY = None


class TtQwenFeedForward:
    def __init__(self, device, torch_module, txt=False):
        self.device = device
        self.txt = txt
        wdt = (TXT_DTYPE if txt else None) or ttnn.bfloat16
        self.tp_axis = _ccl.get_tp_axis()  # mesh axis of the TP split (None = every device)
        self.tp = _ccl.tp_size(device, self.tp_axis)
        proj, out = torch_module.net[0].proj, torch_module.net[2]
        approx = getattr(torch_module.net[0], "approximate", "tanh")
        self.variant = ttnn.GeluVariant.Tanh if approx == "tanh" else ttnn.GeluVariant.Accurate

        w1 = proj.weight.detach().to(torch.float32)
        b1 = proj.bias.detach().to(torch.float32)
        self.w1 = _sharded(w1.t(), device, dim=-1, dtype=wdt)
        self.b1 = _sharded(b1.reshape(1, -1), device, dim=-1, dtype=ttnn.float32)
        w2 = out.weight.detach().to(torch.float32)
        b2 = out.bias.detach().to(torch.float32)
        self.w2 = _sharded(w2.t(), device, dim=-2, dtype=wdt)
        self.b2 = _replicated(b2.reshape(1, -1), device)

        self.hifi = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

    def __call__(self, hidden_states, **_unused):
        x = hidden_states
        if not isinstance(x, ttnn.Tensor):
            x = _replicated(x.to(torch.float32), self.device, ttnn.bfloat16)
        if _precise.ENABLED:
            fuse = _precise.FF_UP_GELU and _precise.ZERO_LO_FN is not None and self.variant == ttnn.GeluVariant.Tanh
            _precise.GELU_OUT = fuse
            try:
                parts = None
                if self.txt and TXT_UP_HI_ONLY:
                    from models.tt_dit.pipelines.qwen_image_edit_transformer._stubs.attention import _hi_only

                    parts = _hi_only(_precise.split_bf16(x), self.device)
                cfg = _precise.precise_config(TXT_UP_FIDELITY) if self.txt and TXT_UP_FIDELITY is not None else None
                pre = _precise.linear(x, self.w1, bias=self.b1, parts=parts, compute_kernel_config=cfg)
            finally:
                _precise.GELU_OUT = False
            if fuse and pre.dtype == ttnn.bfloat16:
                # the GELU applied in the up projection's own pass: pre is bf16(gelu(.)), the down projection's hi limb
                y = _precise.linear(None, self.w2, parts=(pre, _precise.ZERO_LO_FN(pre)))
            elif _precise.GELU_SPLIT_FN is not None and self.variant == ttnn.GeluVariant.Tanh:
                # GELU fused into the down projection's limb split (its output never round-trips DRAM)
                cfg2 = (
                    _precise.precise_config(TXT_DOWN_FIDELITY) if self.txt and TXT_DOWN_FIDELITY is not None else None
                )
                y = _precise.linear(None, self.w2, parts=_precise.GELU_SPLIT_FN(pre), compute_kernel_config=cfg2)
            else:
                kw = {"memory_config": ttnn.L1_MEMORY_CONFIG} if _precise.FF_HIDDEN_L1 else {}
                h = ttnn.gelu(pre, variant=self.variant, **kw)
                y = _precise.linear(h, self.w2)
            if self.tp > 1:
                return _ccl.all_reduce(y, self.device, axis=self.tp_axis, bias=self.b2)
            return ttnn.add(y, self.b2)
        if x.dtype != ttnn.bfloat16:
            x = ttnn.typecast(x, ttnn.bfloat16)
        h = ttnn.linear(x, self.w1, bias=self.b1, dtype=ttnn.float32, compute_kernel_config=self.hifi)
        h = ttnn.gelu(h, variant=self.variant)
        y = ttnn.linear(ttnn.typecast(h, ttnn.bfloat16), self.w2, dtype=ttnn.float32, compute_kernel_config=self.hifi)
        if self.tp > 1:
            y = _ccl.all_reduce(y, self.device, axis=self.tp_axis)
        return ttnn.add(y, self.b2)


def build(device, torch_module=None):
    return TtQwenFeedForward(device, torch_module)


def feed_forward(device, torch_module=None):
    return TtQwenFeedForward(device, torch_module)
