# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Native TTNN, tensor-parallel port of QwenImage joint (dual-stream) attention
(`transformer_blocks.N.attn`, diffusers `QwenDoubleStreamAttnProcessor2_0`).

    img: q,k,v = to_q/k/v(hidden_states)            txt: q,k,v = add_q/k/v_proj(encoder_hidden_states)
    q,k        = RMSNorm_head(q,k)  -> RoPE(complex, interleaved pairs)
    joint      = SDPA(cat[txt, img] q/k/v)           (non-causal, optional key mask)
    img_out    = to_out[0](joint[img])               txt_out = to_add_out(joint[txt])

Tensor parallel (TP = mesh size, or the size of the mesh axis chosen with _ccl.tp_axis): heads are
split across chips.
  * q/k/v and add_q/k/v projections are COLUMN-parallel (output features = whole heads per chip).
  * to_out / to_add_out are ROW-parallel (input features = this chip's heads) followed by all_reduce;
    their biases are added once, after the reduce.
  * RMSNorm weights and rotary tables are replicated.

Numerics. The QK-RMSNorm weights of this checkpoint are large (up to ~65), so attention logits reach
~4e4 and softmax is nearly an argmax: rounding normalized q/k to bf16 alone drops PCC to ~0.93 and a
TF32 matmul to ~0.988. So everything from the q/k projection outputs through the logits stays in
float32 on the SFPU (elementwise), and QK^T is computed as a 3-term bf16 hi/lo split with float32
accumulation (qh.kh + qh.kl + ql.kh), which carries ~16 mantissa bits. P@V and the output
projections are insensitive and run as bf16 matmuls with float32 accumulation.

RoPE without a pair-swap: q/k projection output features are permuted per head from interleaved
(x0,x1,x2,x3,...) to half-split (x0,x2,...,x1,x3,...) order at build time (norm weights likewise).
The dot product q.k is invariant under a shared permutation, and in half-split order the complex
rotation is pure slicing + elementwise math. V is not permuted, so the attention output layout is
unchanged.

Rotary input convention (the harness stages complex tensors this way): each freqs tensor is a
float32 ttnn tensor [S, 2*(D/2)] = [cos | sin].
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


def _as_tt(t, device, dtype=ttnn.float32):
    """Inputs normally arrive on device already; stage a host tensor if one does not."""
    if t is None or isinstance(t, ttnn.Tensor):
        return t
    if t.is_complex():
        t = torch.cat([t.real, t.imag], dim=-1)
    return _replicated(t.to(torch.float32), device, dtype=dtype)


class TtQwenJointAttention:
    def __init__(self, device, torch_module):
        self.device = device
        m = torch_module
        self.n_heads = int(m.heads)
        inner = m.to_q.weight.shape[0]
        self.head_dim = inner // self.n_heads
        self.tp_axis = _ccl.get_tp_axis()  # mesh axis of the TP split (None = every device)
        self.tp = _ccl.tp_size(device, self.tp_axis)
        assert self.n_heads % self.tp == 0, f"{self.n_heads} heads not divisible by TP={self.tp}"
        self.local_heads = self.n_heads // self.tp
        self.half = self.head_dim // 2

        hd = self.head_dim
        in_head = torch.cat([torch.arange(0, hd, 2), torch.arange(1, hd, 2)])  # interleaved -> half-split
        perm = torch.cat([h * hd + in_head for h in range(self.n_heads)])

        def w_col(lin, permute):
            w = lin.weight.detach().to(torch.float32)
            b = lin.bias.detach().to(torch.float32) if lin.bias is not None else torch.zeros(w.shape[0])
            if permute:
                w, b = w[perm], b[perm]
            return _sharded(w.t(), device, dim=-1), _sharded(b.reshape(1, -1), device, dim=-1, dtype=ttnn.float32)

        def w_qkv(lq, lk, lv, dtype=ttnn.bfloat16):
            # one column-parallel weight per chip: [this chip's q | k | v] columns, so a single (limb) matmul
            # reads the activation and the three weights once
            ws, bs = [], []
            for lin, permute in ((lq, True), (lk, True), (lv, False)):
                w = lin.weight.detach().to(torch.float32)
                b = lin.bias.detach().to(torch.float32) if lin.bias is not None else torch.zeros(w.shape[0])
                if permute:
                    w, b = w[perm], b[perm]
                ws.append(w.t().reshape(w.shape[1], self.tp, -1))
                bs.append(b.reshape(1, self.tp, -1))
            w = torch.stack(ws, dim=2).reshape(ws[0].shape[0], -1)
            b = torch.stack(bs, dim=2).reshape(1, -1)
            return _sharded(w, device, dim=-1, dtype=dtype), _sharded(b, device, dim=-1, dtype=ttnn.float32)

        self.fused_qkv = FUSED_QKV
        if self.fused_qkv:
            self.img_qkv = w_qkv(m.to_q, m.to_k, m.to_v)
            self.txt_qkv = w_qkv(m.add_q_proj, m.add_k_proj, m.add_v_proj, TXT_QKV_DTYPE or ttnn.bfloat16)
        else:
            self.img_q = w_col(m.to_q, True)
            self.img_k = w_col(m.to_k, True)
            self.img_v = w_col(m.to_v, False)
            self.txt_q = w_col(m.add_q_proj, True)
            self.txt_k = w_col(m.add_k_proj, True)
            self.txt_v = w_col(m.add_v_proj, False)

        def w_row(lin, dtype=ttnn.bfloat16):
            w = lin.weight.detach().to(torch.float32)
            b = lin.bias.detach().to(torch.float32) if lin.bias is not None else torch.zeros(w.shape[0])
            return _sharded(w.t(), device, dim=-2, dtype=dtype), _replicated(b.reshape(1, -1), device)

        self.img_out = w_row(m.to_out[0])
        self.txt_out = w_row(m.to_add_out, TXT_OUT_DTYPE or ttnn.bfloat16)

        scale = 1.0 / (hd**0.5)

        def norm_w(norm, q_scale):
            if norm is None:
                w = torch.ones(hd)
            else:
                w = norm.weight.detach().to(torch.float32) if norm.weight is not None else torch.ones(hd)
            w = w[in_head] * q_scale  # softmax scale folded into the query norm weight
            self._nw_host.append(w)
            return _replicated(w.reshape(1, 1, 1, hd), device)

        self.eps = float(getattr(m.norm_q, "eps", 1e-6) or 1e-6)
        self._nw_host = []  # img q, img k, txt q, txt k: host copies for joint_norm_tables
        self.nw_img_q = norm_w(m.norm_q, scale)
        self.nw_img_k = norm_w(m.norm_k, 1.0)
        self.nw_txt_q = norm_w(m.norm_added_q, scale)
        self.nw_txt_k = norm_w(m.norm_added_k, 1.0)
        # (L, S) -> the joint-row (q, k) norm weights of JOINT_HEADS: on device, and built on host awaiting upload
        self._nw_joint = {}
        self._nw_joint_host = {}

        self.hifi = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

    # ---- helpers -------------------------------------------------------------------------------
    def _txt_cfg(self, wb):
        txt = TXT_FIDELITY is not None and (wb is self.txt_out or wb is getattr(self, "txt_qkv", None))
        return _precise.precise_config(TXT_FIDELITY) if txt else None

    def _proj(self, x, wb, dtype=ttnn.float32, parts=None):
        w, b = wb
        if _precise.ENABLED:
            return _precise.linear(x, w, bias=b, parts=parts, compute_kernel_config=self._txt_cfg(wb))
        return ttnn.linear(x, w, bias=b, dtype=dtype, compute_kernel_config=self.hifi)

    def _heads(self, x, off=0):  # [B, S, Hl*D] (at column off of x) -> [B, Hl, S, D]
        B, S = x.shape[0], x.shape[1]
        if HEADS_BY_SLICES:  # one tile-aligned column block per head, stacked on dim 1 (no padded permute)
            D = self.head_dim
            parts = [
                ttnn.reshape(ttnn.slice(x, (0, 0, off + h * D), (B, S, off + (h + 1) * D)), (B, 1, S, D))
                for h in range(self.local_heads)
            ]
            return parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=1)
        if off or x.shape[-1] != self.local_heads * self.head_dim:
            x = ttnn.slice(x, (0, 0, off), (B, S, off + self.local_heads * self.head_dim))
        if HEADS_INPUT_L1:
            x = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
        x = ttnn.reshape(x, (B, S, self.local_heads, self.head_dim))
        return ttnn.permute(x, (0, 2, 1, 3))

    def _rms(self, x, w, l1_out=False):  # float32, elementwise on SFPU
        if RMS_FN is not None:  # the same chain in one call (None where it does not take the shapes)
            l1 = QK_NORM_L1 and l1_out and QK_ROPE_L1
            out = RMS_FN(x, w, self.eps, ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG)
            if out is not None:
                return out
        if QK_NORM_L1:  # the same ops, x * x and x * r staged in L1 (freed as soon as they are read)
            l1 = ttnn.L1_MEMORY_CONFIG
            xx = ttnn.multiply(x, x, memory_config=l1)
            ms = ttnn.mean(xx, dim=-1, keepdim=True, compute_kernel_config=self.hifi, memory_config=l1)
            ttnn.deallocate(xx)
            r = ttnn.rsqrt(ttnn.add(ms, self.eps, memory_config=l1), memory_config=l1)
            xr = ttnn.multiply(x, r, memory_config=l1)
            # l1_out (QK_ROPE_L1, a caller that hands it straight to _rope): the normalised q / k in L1 too
            out_mem = l1 if l1_out and QK_ROPE_L1 else ttnn.DRAM_MEMORY_CONFIG
            out = ttnn.multiply(xr, w, memory_config=out_mem)
            ttnn.deallocate(xr)
            return out
        ms = ttnn.mean(ttnn.multiply(x, x), dim=-1, keepdim=True, compute_kernel_config=self.hifi)
        r = ttnn.rsqrt(ttnn.add(ms, self.eps))
        return ttnn.multiply(ttnn.multiply(x, r), w)

    def _rms_rope(self, x, w, freqs):
        """RMS_ROPE_SPLIT_FN: _rope(_rms(x, w), freqs, limbs=True) as one call (the norm applied inside the RoPE + limb
        split, no normalised float32 tensor) -> the hi limb registered with its split; None where it does not apply."""
        if RMS_ROPE_SPLIT_FN is None or freqs is None or not (ROPE_SWAP and _precise.ENABLED and _precise.EXACT_QK):
            return None
        mem = ttnn.L1_MEMORY_CONFIG if _precise.EXACT_QK_LIMBS_L1 else ttnn.DRAM_MEMORY_CONFIG
        parts = RMS_ROPE_SPLIT_FN(x, w, self.eps, *_rope_tables(freqs, self.half, rot=True), mem)
        if parts is None:
            return None
        _precise.register_split(parts[0], tuple(parts))
        _LIMB_HANDLES.add(id(parts[0]))
        return parts[0]

    def _norm_rope(self, x, w, freqs):
        """_rope(_rms(x, w), freqs): as one RMS_ROPE_FN program (the norm, its row scale and the RoPE in DEST, no row
        scale or normalised float32 tensor) where it takes the shapes and the two steps would run the same C++ kernels
        (RMS_FN, ROPE_SWAP + ROPE_FN); else the two steps."""
        if RMS_ROPE_FN is not None and freqs is not None and ROPE_SWAP and ROPE_FN is not None and RMS_FN is not None:
            out = RMS_ROPE_FN(x, w, self.eps, *_rope_tables(freqs, self.half, rot=True), ttnn.DRAM_MEMORY_CONFIG)
            if out is not None:
                return out
        return self._rope(self._rms(x, w), freqs)

    def _rope(self, x, freqs, limbs=False):  # x [B, Hl, S, D] half-split; freqs [S, D] = [cos | sin]
        """limbs: the result is only ever split into its bf16 limbs (by the exact QK^T product): ROPE_SPLIT_FN may
        make the limbs instead, the hi limb then returned with both registered as its split (_precise.register_split).
        """
        if freqs is None:
            return x
        if limbs and ROPE_SWAP and ROPE_SPLIT_FN is not None and _precise.ENABLED and _precise.EXACT_QK:
            mem = ttnn.L1_MEMORY_CONFIG if _precise.EXACT_QK_LIMBS_L1 else ttnn.DRAM_MEMORY_CONFIG
            parts = ROPE_SPLIT_FN(x, *_rope_tables(freqs, self.half, rot=True), mem)
            if parts is not None:
                if x.memory_config().buffer_type == ttnn.BufferType.L1:
                    ttnn.deallocate(x)
                _precise.register_split(parts[0], tuple(parts))
                _LIMB_HANDLES.add(id(parts[0]))
                return parts[0]
        if ROPE_SWAP and ROPE_FN is not None:  # the same products and sum in one kernel: x * cc + rot(x) * [sin | sin]
            out = ROPE_FN(x, *_rope_tables(freqs, self.half, rot=True), ttnn.DRAM_MEMORY_CONFIG)
            if out is not None:
                if x.memory_config().buffer_type == ttnn.BufferType.L1:
                    ttnn.deallocate(x)
                return out
        if ROPE_SWAP:  # x * [cos | cos] + [x2 | x1] * [-sin | sin]: the same fp32 products and sums
            cc, ss = _rope_tables(freqs, self.half)
            B, H, S = x.shape[0], x.shape[1], x.shape[2]
            kw = {"memory_config": ttnn.L1_MEMORY_CONFIG} if QK_NORM_L1 else {}
            x1 = ttnn.slice(x, (0, 0, 0, 0), (B, H, S, self.half), **kw)
            x2 = ttnn.slice(x, (0, 0, 0, self.half), (B, H, S, 2 * self.half), **kw)
            sw = ttnn.concat([x2, x1], dim=-1, **kw)
            if QK_NORM_L1:  # the halves and their swap in L1, freed once read
                ttnn.deallocate(x1)
                ttnn.deallocate(x2)
                if QK_ROPE_L1 and x.memory_config().buffer_type == ttnn.BufferType.L1:
                    # x (the L1 normalised q / k) and both products in L1 too; only the result goes to DRAM
                    l1 = ttnn.L1_MEMORY_CONFIG
                    xc = ttnn.multiply(x, cc, memory_config=l1)
                    ttnn.deallocate(x)
                    sws = ttnn.multiply(sw, ss, memory_config=l1)
                    ttnn.deallocate(sw)
                    out = ttnn.add(xc, sws, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate(xc)
                    ttnn.deallocate(sws)
                    return out
                xc = ttnn.multiply(x, cc)
                sws = ttnn.multiply(sw, ss)
                ttnn.deallocate(sw)
                return ttnn.add(xc, sws)
            return ttnn.add(ttnn.multiply(x, cc), ttnn.multiply(sw, ss))
        S = freqs.shape[0]
        f = ttnn.reshape(freqs, (1, 1, S, 2 * self.half))
        cos = ttnn.slice(f, (0, 0, 0, 0), (1, 1, S, self.half))
        sin = ttnn.slice(f, (0, 0, 0, self.half), (1, 1, S, 2 * self.half))
        B, H = x.shape[0], x.shape[1]
        x1 = ttnn.slice(x, (0, 0, 0, 0), (B, H, S, self.half))
        x2 = ttnn.slice(x, (0, 0, 0, self.half), (B, H, S, 2 * self.half))
        o1 = ttnn.subtract(ttnn.multiply(x1, cos), ttnn.multiply(x2, sin))
        o2 = ttnn.add(ttnn.multiply(x1, sin), ttnn.multiply(x2, cos))
        return ttnn.concat([o1, o2], dim=-1)

    def joint_norm_tables(self, L, S):
        """Build (on host) JOINT_HEADS's (q, k) RMSNorm weights per joint row [1, 1, L + S, D] -- the text weight on
        the first L rows, the image weight on the rest -- for a (text, image) length pair known before the forward;
        the forward uploads them on first use."""
        if (L, S) not in self._nw_joint and (L, S) not in self._nw_joint_host:
            iq, ik, tq, tk = self._nw_host
            rows = lambda t, i: torch.cat([t.expand(L, -1), i.expand(S, -1)]).reshape(1, 1, L + S, -1).contiguous()
            self._nw_joint_host[(L, S)] = (rows(tq, iq), rows(tk, ik))

    def _joint_norm_w(self, L, S):
        """(q, k) RMSNorm weights per joint row, once per (L, S): joint_norm_tables' host tables uploaded, else built
        here on device (exact copies: 1.0 * w)."""
        key = (L, S)
        if key not in self._nw_joint and key in self._nw_joint_host:
            self._nw_joint[key] = tuple(_replicated(t, self.device) for t in self._nw_joint_host.pop(key))
        if key not in self._nw_joint:
            d, hd = self.device, self.head_dim
            ones = lambda n: ttnn.full((1, 1, n, hd), 1.0, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=d)
            o_txt, o_img = ones(L), ones(S)
            self._nw_joint[key] = tuple(
                ttnn.concat([ttnn.multiply(o_txt, t), ttnn.multiply(o_img, i)], dim=2)
                for t, i in ((self.nw_txt_q, self.nw_img_q), (self.nw_txt_k, self.nw_img_k))
            )
        return self._nw_joint[key]

    @staticmethod
    def _split(x):  # float32 -> (hi, lo) bf16 with x ~= hi + lo
        hi = ttnn.typecast(x, ttnn.bfloat16)
        lo = ttnn.typecast(ttnn.subtract(x, ttnn.typecast(hi, ttnn.float32)), ttnn.bfloat16)
        return hi, lo

    def _qk(self, q, kh, kl):  # 3-term split QK^T, float32 out
        qh, ql = self._split(q)
        mm = lambda a, b: ttnn.matmul(a, b, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=self.hifi)
        return ttnn.add(ttnn.add(mm(qh, kh), mm(qh, kl)), mm(ql, kh))

    def _qkv_heads(self, hs, ehs, hp, ep):
        """JOINT_HEADS_DIRECT: the two streams' fused q/k/v projections write head-major q / k / v [B, H, L + S, D]
        themselves (the text rows first, _precise.HEADS_OUT), with no [txt; img] join or head split copy. None when the
        linears do not take it (the caller then projects and splits as before)."""
        if not _precise.ENABLED:
            return None
        B, L, S = int(hs.shape[0]), int(ehs.shape[1]), int(hs.shape[1])
        if L % 32 or S % 32 or int(ehs.shape[0]) != B:
            return None
        shape = ttnn.Shape([B, self.local_heads, L + S, self.head_dim])
        q, k, v = (
            ttnn.allocate_tensor_on_device(shape, ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG)
            for _ in range(3)
        )
        done = []
        for x, wb, parts, row_off in ((ehs, self.txt_qkv, ep, 0), (hs, self.img_qkv, hp, L)):
            if done and not done[0]:
                break  # the text stream did not take the heads (e.g. its rows do not tile the grid): both fall back
            _precise.HEADS_OUT = (q, k, v, row_off)
            try:
                y = self._proj(x, wb, parts=parts)
            finally:
                _precise.HEADS_OUT = None
            done.append(y is q)
            if y is not q:
                ttnn.deallocate(y)
        if not all(done):
            if any(done):  # one stream already wrote its heads and the other did not: no way back to its output
                raise RuntimeError("JOINT_HEADS_DIRECT: only one of the two q/k/v projections took the head output")
            for t in (q, k, v):
                ttnn.deallocate(t)
            return None
        return q, k, v

    def _attend(self, q, kh, kl, v, mask_add, shared=None, out_mem=None, merge=True):
        """shared (precise + SHARE_SPLIT): (K's folded operand or None, V's (hi, lo)), built once for
        the image and text queries that attend to the same joint K / V. Logits over ATTEND_LOGITS_BYTES: the
        queries' rows attend in row blocks (softmax is per row: the same rows, products and sums)."""
        B, H, Sq, D = (int(x) for x in q.shape)
        step = Sq
        if ATTEND_LOGITS_BYTES:
            row_bytes = 4 * B * H * int(kh.shape[2])
            step = max(32, ATTEND_LOGITS_BYTES // row_bytes // 32 * 32)
        if step >= Sq:
            o = self._attend_rows(q, kh, kl, v, mask_add, shared)
            if ROW_BLOCKS_END_FN is not None:
                ROW_BLOCKS_END_FN()
        else:
            # the registered limbs of q / K (ROPE_SPLIT_FN hi limbs) are taken once here: every block's product
            # reads K's and its own rows' slice of q's, registered again for it
            qp, kp = (_precise._PRESPLIT.pop(id(t), (None, None)) for t in (q, kh))
            qp = qp[1] if qp[0] is q else None
            kp = kp[1] if kp[0] is kh else None
            handles = {id(t) for t in (q, kh) if id(t) in _LIMB_HANDLES}
            _LIMB_HANDLES.difference_update(handles)
            outs = []
            # ROW_OUT_FN: each block's attention output written in place into its rows of one [B, H, Sq, D] tensor
            o_rows = None
            if ROW_OUT_FN is not None and _precise.ENABLED:
                o_rows = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([B, H, Sq, D]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
                )
            in_place = []
            blocks = ROW_BLOCKS_FN(B, H, Sq, D, step) if ROW_BLOCKS_FN is not None else None
            if blocks is None:
                starts = list(range(0, Sq, step))
                if ATTEND_MERGE_TAIL and len(starts) > 1 and Sq % step:
                    starts.pop()  # the last block then runs to Sq
                blocks = [(r0, Sq if i == len(starts) - 1 else r0 + step) for i, r0 in enumerate(starts)]
            for r0, r1 in blocks:
                rows = lambda t: ttnn.slice(t, [0, 0, r0, 0], [B, H, r1, D])  # noqa: E731
                qc = rows(q)
                if qp is not None:
                    qcp = tuple(rows(t) for t in qp)
                    _precise.register_split(qc, qcp)
                if kp is not None:
                    _precise.register_split(kh, kp)
                if o_rows is not None:
                    ROW_OUT_FN((o_rows, r0))
                try:
                    ob = self._attend_rows(qc, kh, kl, v, mask_add, shared)
                finally:
                    if o_rows is not None:
                        ROW_OUT_FN(None)
                in_place.append(ob is o_rows)
                if ob is not o_rows:
                    outs.append(ob)
                ttnn.deallocate(qc)
                if qp is not None:
                    for t in qcp:
                        ttnn.deallocate(t)
            if ROW_BLOCKS_END_FN is not None:  # what the row blocks shared (e.g. a cast of K) freed with them
                ROW_BLOCKS_END_FN()
            if o_rows is not None and all(in_place):
                o = o_rows
            else:
                if any(in_place):
                    raise RuntimeError("ROW_OUT_FN: only some attention row blocks wrote their rows in place")
                if o_rows is not None:
                    ttnn.deallocate(o_rows)
                o = ttnn.concat(outs, dim=2)
                for t in outs:
                    ttnn.deallocate(t)
            for t in (q, kh):
                if id(t) in handles:
                    ttnn.deallocate(t)
        # merge False: the caller takes the head-major [B, Hl, Sq, D] output (MERGE_SPLIT_FN)
        return self._merge_heads(o, out_mem) if merge else o

    def _attend_rows(self, q, kh, kl, v, mask_add, shared=None):
        """QK^T, softmax and P @ V of q's rows -> head-major [B, Hl, Sq, D] (see _attend)."""
        k_rep, v_parts = shared if shared is not None else (None, None)
        if QK_SOFTMAX_FN is not None and SOFTMAX_SPLIT and _precise.ENABLED and _precise.EXACT_QK and k_rep is None:
            # QK^T inside the softmax pass: the float32 logits are never written (None: the separate ops below)
            mem = ttnn.L1_MEMORY_CONFIG if _precise.MATMUL_A_L1 else ttnn.DRAM_MEMORY_CONFIG
            res = QK_SOFTMAX_FN(q, kh, mask_add, mem)
            if res is not None:
                p, parts, r = res  # r: the rows' 1 / den when the softmax left P unnormalised (else None)
                _precise.register_split(p, parts)
                for t in (q, kh):
                    if id(t) in _LIMB_HANDLES:
                        _LIMB_HANDLES.discard(id(t))
                        ttnn.deallocate(t)
                o = _precise.matmul(p, v, b_parts=v_parts)
                if r is not None:
                    o_un = o
                    o = ttnn.multiply(o_un, r, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # (o_un may be in L1)
                    ttnn.deallocate(o_un)
                    ttnn.deallocate(r)
                return o
        if _precise.ENABLED:  # kh = k (float32) in precise mode
            if _precise.EXACT_QK:
                s = _precise.exact_matmul_bt(q, kh, b_rep=k_rep)
            else:
                s = _precise.matmul_bt(q, kh)
        else:
            s = self._qk(q, kh, kl)
        for t in (q, kh):  # a ROPE_SPLIT_FN hi limb (its split consumed by the product): freed now, not at return
            if id(t) in _LIMB_HANDLES:
                _LIMB_HANDLES.discard(id(t))
                ttnn.deallocate(t)
        # Explicit softmax: the fused ttnn.softmax loses ~0.2 abs on these ~1e4 logits when the key
        # length is not tile-aligned; max/exp/sum/divide on float32 stays within ~2e-3.
        p = None  # SOFTMAX_FN returns None where the rows do not fit it: the op chain below then runs
        if SOFTMAX_FN is not None and SOFTMAX_SPLIT and _precise.ENABLED:
            # P is only ever split into its bf16 limbs for P @ V: the softmax kernel writes them (L1 like
            # MATMUL_A_L1's split) instead of P, and hands them to _precise.matmul
            mem = ttnn.L1_MEMORY_CONFIG if _precise.MATMUL_A_L1 else ttnn.DRAM_MEMORY_CONFIG
            res = SOFTMAX_FN(s, mask_add, ttnn.DRAM_MEMORY_CONFIG, split_mem=mem)
            if res is not None:
                p, parts = res
                _precise.register_split(p, parts)
        elif SOFTMAX_FN is not None:  # the same chain as one kernel
            p = SOFTMAX_FN(s, mask_add, ttnn.DRAM_MEMORY_CONFIG)
        if p is not None:
            ttnn.deallocate(s)
        elif SOFTMAX_L1:  # the same ops, the logits staged in L1 and the subtract / exp done in place there
            l1 = ttnn.L1_MEMORY_CONFIG
            s_in = s
            s = ttnn.to_memory_config(s, l1) if mask_add is None else ttnn.add(s, mask_add, memory_config=l1)
            ttnn.deallocate(s_in)
            mx = ttnn.max(s, dim=-1, keepdim=True, memory_config=l1)
            ttnn.subtract(s, mx, output_tensor=s)
            ttnn.deallocate(mx)
            ttnn.exp(s, output_tensor=s)
            den = ttnn.sum(s, dim=-1, keepdim=True, compute_kernel_config=self.hifi, memory_config=l1)
            p = ttnn.divide(s, den, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(den)
            ttnn.deallocate(s)
        else:
            if mask_add is not None:
                s = ttnn.add(s, mask_add)
            mx = ttnn.max(s, dim=-1, keepdim=True)
            e = ttnn.exp(ttnn.subtract(s, mx))
            p = ttnn.divide(e, ttnn.sum(e, dim=-1, keepdim=True, compute_kernel_config=self.hifi))
        if _precise.ENABLED:
            o = _precise.matmul(p, v, b_parts=v_parts)  # float32 [B, Hl, Sq, D]
        else:
            o = ttnn.matmul(
                ttnn.typecast(p, ttnn.bfloat16), v, dtype=ttnn.bfloat16, compute_kernel_config=self.hifi
            )  # [B, Hl, Sq, D]
        return o

    def _merge_heads(self, o, out_mem=None):  # [B, Hl, Sq, D] -> [B, Sq, Hl * D]
        B, Sq = o.shape[0], o.shape[2]
        if NLP_MERGE:  # heads side by side along the width in one tile-copy op
            o = ttnn.experimental.nlp_concat_heads(o, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            return ttnn.reshape(o, (B, Sq, self.local_heads * self.head_dim))
        if HEADS_BY_SLICES:  # heads side by side along the width by slices + concat (no padded permute)
            D = self.head_dim
            l1 = MERGE_L1 and self.local_heads > 1  # the per-head slices in L1, freed once concatenated
            kw = {"memory_config": ttnn.L1_MEMORY_CONFIG} if l1 else {}
            parts = [ttnn.slice(o, (0, h, 0, 0), (B, h + 1, Sq, D), **kw) for h in range(self.local_heads)]
            if len(parts) == 1:
                o = parts[0]
            else:
                o = ttnn.concat(parts, dim=-1, memory_config=out_mem or ttnn.DRAM_MEMORY_CONFIG)
                if l1:
                    for t in parts:
                        ttnn.deallocate(t)
            return ttnn.reshape(o, (B, Sq, self.local_heads * D))
        o = ttnn.permute(o, (0, 2, 1, 3))
        return ttnn.reshape(o, (B, Sq, self.local_heads * self.head_dim))

    def _out_parts(self, parts, wb):  # _out from x's (hi, lo) limbs [B, 1, S, W] (MERGE_SPLIT_FN)
        w, b = wb
        hi, lo = (ttnn.reshape(t, [int(t.shape[0]), int(t.shape[2]), int(t.shape[3])]) for t in parts)
        if (TXT_OUT_HI_ONLY and wb is self.txt_out) or (IMG_OUT_HI_ONLY and wb is self.img_out):
            hi, lo = _hi_only((hi, lo), self.device)
        y = _precise.linear(
            hi, w, parts=(hi, lo), compute_kernel_config=self._txt_cfg(wb), out_mem=self._out_mem(hi, w, wb)
        )
        if self.tp > 1:
            return _ccl.all_reduce(y, self.device, axis=self.tp_axis, bias=b)
        return ttnn.add(y, b)

    def _out_mem(self, x, w, wb):
        """L1 for the text stream's out projection's float32 partial (the all_to_all reduce's input) when it takes
        at most TXT_OUT_L1_BYTES; None: DRAM."""
        if wb is not self.txt_out or self.tp <= 1 or TXT_OUT_L1_BYTES <= 0:
            return None
        rows = 1
        for d in list(x.shape)[:-1]:
            rows *= int(d)
        return ttnn.L1_MEMORY_CONFIG if rows * int(w.shape[-1]) * 4 <= TXT_OUT_L1_BYTES else None

    def _out(self, x, wb):  # row-parallel + all_reduce, bias once
        w, b = wb
        if _precise.ENABLED:
            hi_only = (TXT_OUT_HI_ONLY and wb is self.txt_out) or (IMG_OUT_HI_ONLY and wb is self.img_out)
            y = _precise.linear(
                x,
                w,
                parts=_hi_only(_precise.split_bf16(x), self.device) if hi_only else None,
                compute_kernel_config=self._txt_cfg(wb),
                out_mem=self._out_mem(x, w, wb) if hi_only else None,
            )
        else:
            y = ttnn.linear(x, w, dtype=ttnn.float32, compute_kernel_config=self.hifi)
        if self.tp > 1:
            return _ccl.all_reduce(y, self.device, axis=self.tp_axis, bias=b)
        return ttnn.add(y, b)

    # ---- forward -------------------------------------------------------------------------------
    def __call__(
        self,
        hidden_states,
        encoder_hidden_states=None,
        encoder_hidden_states_mask=None,
        attention_mask=None,
        image_rotary_emb=None,
        need_txt=True,
    ):
        """need_txt False: the text rows' output projection is skipped (txt returned as None)."""
        d = self.device
        hs = _as_tt(hidden_states, d, ttnn.float32 if _precise.ENABLED else ttnn.bfloat16)
        ehs = _as_tt(encoder_hidden_states, d, ttnn.float32 if _precise.ENABLED else ttnn.bfloat16)
        vdt = ttnn.float32 if _precise.ENABLED else ttnn.bfloat16
        img_f, txt_f = (None, None) if image_rotary_emb is None else image_rotary_emb
        img_f, txt_f = _as_tt(img_f, d), _as_tt(txt_f, d)

        share = _precise.ENABLED and _precise.SHARE_SPLIT
        hp = _precise.split_bf16(hs) if share else None  # q/k/v of one stream share its hi/lo split
        ep = _precise.split_bf16(ehs) if share else None
        if TXT_QKV_HI_ONLY and ep is not None:
            ep = _hi_only(ep, self.device)
        joint = None
        if self.fused_qkv and JOINT_HEADS and JOINT_QUERIES:  # one [txt; img] row block, heads / norm / rope once
            n = self.local_heads * self.head_dim
            hd, H = self.head_dim, self.local_heads
            qkv = self._qkv_heads(hs, ehs, hp, ep) if JOINT_HEADS_DIRECT else None
            if qkv is not None:
                yi = yt = None
                L, S_img = int(ehs.shape[1]), int(hs.shape[1])
            else:
                yi = self._proj(hs, self.img_qkv, parts=hp)
                yt = self._proj(ehs, self.txt_qkv, parts=ep)
                L, S_img = yt.shape[1], yi.shape[1]
            if qkv is None and JOINT_HEADS_FN is not None:  # each of q / k / v straight from the two projections
                qkv = [JOINT_HEADS_FN(yt, yi, o, H, hd, ttnn.DRAM_MEMORY_CONFIG) for o in (0, n, 2 * n)]
                qkv = None if any(t is None for t in qkv) else qkv
            y = None if qkv is not None else ttnn.concat([yt, yi], dim=1)
            for t in (yi, yt):
                if t is not None:
                    ttnn.deallocate(t)
            wq, wk = self._joint_norm_w(L, S_img)
            fj = _joint_freqs(txt_f, img_f)
            if qkv is not None:
                q, k, v = qkv
            elif NLP_SPLIT:  # q/k/v heads in one tile-copy op ([q | k | v] column blocks per chip)
                B, Sj = y.shape[0], y.shape[1]
                q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                    ttnn.reshape(y, (B, 1, Sj, 3 * n)),
                    num_heads=self.local_heads,
                    num_kv_heads=self.local_heads,
                    transpose_k_heads=False,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            else:
                q, k, v = self._heads(y), self._heads(y, n), self._heads(y, 2 * n)
            l1n = fj is not None  # the normalised q / k go straight to the rope: they may stay in L1
            # (limbs: q / k are read only by the exact QK^T product's limb split)
            qr, kr = self._rms_rope(q, wq, fj), self._rms_rope(k, wk, fj)
            q = qr if qr is not None else self._rope(self._rms(q, wq, l1_out=l1n), fj, limbs=True)
            k = kr if kr is not None else self._rope(self._rms(k, wk, l1_out=l1n), fj, limbs=True)
            if vdt != ttnn.float32:
                v = ttnn.typecast(v, vdt)
            if y is not None:
                ttnn.deallocate(y)
            joint = q
        elif self.fused_qkv:  # one projection per stream; q/k/v are column blocks of its float32 output
            n = self.local_heads * self.head_dim
            yi = self._proj(hs, self.img_qkv, parts=hp)
            yt = self._proj(ehs, self.txt_qkv, parts=ep)
            qi = self._norm_rope(self._heads(yi), self.nw_img_q, img_f)
            ki = self._norm_rope(self._heads(yi, n), self.nw_img_k, img_f)
            vi = self._heads(yi, 2 * n)
            qt = self._norm_rope(self._heads(yt), self.nw_txt_q, txt_f)
            kt = self._norm_rope(self._heads(yt, n), self.nw_txt_k, txt_f)
            vt = self._heads(yt, 2 * n)
            if vdt != ttnn.float32:
                vi, vt = ttnn.typecast(vi, vdt), ttnn.typecast(vt, vdt)
            ttnn.deallocate(yi)
            ttnn.deallocate(yt)
        else:
            qi = self._rope(self._rms(self._heads(self._proj(hs, self.img_q, parts=hp)), self.nw_img_q), img_f)
            ki = self._rope(self._rms(self._heads(self._proj(hs, self.img_k, parts=hp)), self.nw_img_k), img_f)
            vi = self._heads(self._proj(hs, self.img_v, vdt, parts=hp))
            qt = self._rope(self._rms(self._heads(self._proj(ehs, self.txt_q, parts=ep)), self.nw_txt_q), txt_f)
            kt = self._rope(self._rms(self._heads(self._proj(ehs, self.txt_k, parts=ep)), self.nw_txt_k), txt_f)
            vt = self._heads(self._proj(ehs, self.txt_v, vdt, parts=ep))

        # Joint sequence order is [text, image].
        if joint is None:
            k = ttnn.concat([kt, ki], dim=2)
            v = ttnn.concat([vt, vi], dim=2)
        kh, kl = (k, None) if _precise.ENABLED else self._split(k)

        mask_add = None
        if attention_mask is not None:
            m = _as_tt(attention_mask, d)  # 1 = attend, 0 = masked; [B, 1, 1, S_joint]
            mask_add = ttnn.multiply(ttnn.subtract(m, 1.0), 1e30)

        shared = None
        if share:  # the image and text queries share the joint K's folded operand and V's limbs
            fold = _precise.EXACT_QK and _precise.FOLD_LANES and _precise.EXACT_QK_FN is None
            k_rep = _precise.fold_b(kh) if fold else None
            vb, vh_, vs = (int(v.shape[i]) for i in range(3))
            blocked = bool(ATTEND_LOGITS_BYTES) and 4 * vb * vh_ * vs * vs > ATTEND_LOGITS_BYTES  # row-blocked size
            if V_HI_ONLY and blocked:  # the (multicast) P @ V reads only V's hi limb: one bf16 cast, as (hi, hi)
                vh = ttnn.typecast(v, ttnn.bfloat16)
                shared = (k_rep, (vh, vh))
            else:
                shared = (k_rep, _precise.split_bf16(v))
        if JOINT_QUERIES:  # one attention over the joint [text, image] queries; rows split after P @ V
            if joint is None:
                L = qt.shape[2]
                joint = ttnn.concat([qt, qi], dim=2)
            oh = self._attend(joint, kh, kl, v, mask_add, shared, merge=False)  # [B, Hl, L + S, D]
            pi = pt = None
            if MERGE_SPLIT_FN is not None and _precise.ENABLED:
                # each stream's out projection limbs split straight from the head-major output's rows (no merge, no
                # row slices); None (nothing run) where the shapes do not fit
                # MERGE_SPLIT_HI_ONLY: a stream whose out projection drops the lo limb gets only its hi limb made
                hk = lambda on: {"hi_only": True} if MERGE_SPLIT_HI_ONLY and on else {}
                pi = MERGE_SPLIT_FN(oh, rows=(L, int(oh.shape[2])), **hk(IMG_OUT_HI_ONLY))
                pt = MERGE_SPLIT_FN(oh, rows=(0, L), **hk(TXT_OUT_HI_ONLY)) if need_txt and pi is not None else None
                if pi is not None and need_txt and pt is None:
                    for t in pi:
                        ttnn.deallocate(t)
                    pi = None
            if pi is not None:
                ttnn.deallocate(oh)
                img = self._out_parts(pi, self.img_out)
                txt = self._out_parts(pt, self.txt_out) if need_txt else None
            else:
                # SPLIT_L1: the merged heads in L1 only until the two streams' rows are sliced out into DRAM
                o = self._merge_heads(oh, ttnn.L1_MEMORY_CONFIG if SPLIT_L1 else None)
                B, S, W = o.shape[0], o.shape[1], o.shape[2]
                kw = {"memory_config": ttnn.DRAM_MEMORY_CONFIG} if SPLIT_L1 else {}
                o_txt = ttnn.slice(o, (0, 0, 0), (B, L, W), **kw)
                o_img = ttnn.slice(o, (0, L, 0), (B, S, W), **kw)
                ttnn.deallocate(o)
                img = self._out(o_img, self.img_out)
                txt = self._out(o_txt, self.txt_out) if need_txt else None
                if not need_txt:
                    ttnn.deallocate(o_txt)
        else:
            img = self._out(self._attend(qi, kh, kl, v, mask_add, shared), self.img_out)
            txt = self._out(self._attend(qt, kh, kl, v, mask_add, shared), self.txt_out) if need_txt else None
        if shared is not None and shared[0] is not None:
            ttnn.deallocate(shared[0])
        return img, txt


# the head split's input is moved to L1 before its reshape (False: read from DRAM)
HEADS_INPUT_L1 = False
# heads in/out by per-head slices + concat instead of reshape + permute (which pads the head count to a tile)
HEADS_BY_SLICES = False
# q/k/v (and add_q/k/v) projections as one column-parallel weight per stream (read at build: set before building)
FUSED_QKV = False
# the text stream's fused q/k/v weight dtype (None: bfloat16)
TXT_QKV_DTYPE = None
# the text stream's attention output projection (to_add_out) weight dtype (None: bfloat16)
TXT_OUT_DTYPE = None
# and that projection from its input's bf16 hi limb only (a known-zero lo: no lo @ w product)
TXT_OUT_HI_ONLY = False
# the text stream's hi-only attention out projection's float32 partial written to L1 when it takes at most this many
# bytes (the all_to_all reduce then reads it from there; 0: DRAM)
TXT_OUT_L1_BYTES = 0
# the image stream's attention output projection (to_out) from its input's bf16 hi limb only (no lo @ w product)
IMG_OUT_HI_ONLY = False
# the text stream's q/k/v and attention out projections' math fidelity on the stock path (None: HiFi4)
TXT_FIDELITY = None
# the text stream's fused q/k/v from its activation's bf16 hi limb only (a known-zero lo: no lo @ w product)
TXT_QKV_HI_ONLY = False
_ZERO_LO = {}


def _hi_only(parts, device):
    """(hi, persistent zero) in place of an activation's (hi, lo) limbs, the zero registered in _precise.ZERO_LO so
    linear() skips its product; parts unchanged where the limbs are paired per page (only the fused kernel reads them).
    """
    if isinstance(parts, _precise.PackedLimbs):
        if parts.t.dtype == ttnn.float32:
            return parts
        parts = parts.unpack()
    if isinstance(parts, _precise.StackedLimbs):
        parts = parts.parts
    hi = parts[0]
    key = (tuple(hi.padded_shape), tuple(hi.shape), hi.dtype)
    if key not in _ZERO_LO:
        _ZERO_LO[key] = ttnn.zeros(
            hi.shape, dtype=hi.dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        _precise.ZERO_LO.add(id(_ZERO_LO[key]))
    return hi, _ZERO_LO[key]


# the image and text queries attend as one joint query block (one QK^T / softmax / P @ V) instead of two
JOINT_QUERIES = False
# with FUSED_QKV + JOINT_QUERIES: the two streams' q/k/v outputs joined as [txt; img] rows once, then one head split,
# RMSNorm (per-row weights) and RoPE (joint tables) over the joint rows instead of per stream + three joins
JOINT_HEADS = False
# the joint [txt | img] rotary table of the last (img_f, txt_f) pair (the pair held so its ids stay valid)
_FREQS_JOINT = [None, None, None]


def _joint_freqs(txt_f, img_f):
    if txt_f is None or img_f is None:
        return None
    c = _FREQS_JOINT
    if c[0] is not txt_f or c[1] is not img_f:
        c[:] = [txt_f, img_f, ttnn.concat([txt_f, img_f], dim=0)]
    return c[2]


# heads split (JOINT_HEADS path only) by ttnn.experimental.nlp_create_qkv_heads, merged by nlp_concat_heads (plain
# tile copies) instead of per-head slices + concat
NLP_SPLIT = False
# JOINT_HEADS's q / k / v as fn(txt, img, col_off, heads, head_dim, mem) -> [B, heads, L + S, head_dim] (or None:
# the join + split above), each read straight from the two streams' projections
JOINT_HEADS_FN = None
# the fused q/k/v projections write the joint head-major q / k / v directly (_precise.HEADS_OUT; False: projection
# outputs, then JOINT_HEADS_FN or a join + head split)
JOINT_HEADS_DIRECT = False
NLP_MERGE = False
# HEADS_BY_SLICES merge: the per-head slices in L1 (the concat still writes DRAM)
MERGE_L1 = False
# JOINT_QUERIES: the merged attention output in L1 while its text / image rows are sliced out (into DRAM)
SPLIT_L1 = False
# JOINT_QUERIES: fn(o, rows=(r0, r1)) -> the (hi, lo) bf16 limbs of the merged heads' rows [r0, r1) of the head-major
# attention output o [B, Hl, S, D] (e.g. limb_split.fused_split_merge_heads), or None where it does not apply; each
# stream's out projection then takes them (no merge, no row slices, no split; None: merge + slices + the split)
MERGE_SPLIT_FN = None
# MERGE_SPLIT_FN takes hi_only=True: (hi, hi) with no lo made, for the IMG_ / TXT_OUT_HI_ONLY out projections
MERGE_SPLIT_HI_ONLY = False
# RoPE as x * [cos | cos] + [x2 | x1] * [-sin | sin] on tables built once per rotary tensor (bit-identical: a - b is
# a + (-b), and the second half's sum is the same two products in the other order)
ROPE_SWAP = False
# fn(x, w, eps, mem) -> the q / k RMSNorm (x * rsqrt(mean(x * x, -1) + eps)) * w in one call (w [1, 1, 1, D] or a
# per-row [1, 1, S, D] table), or None where it does not take the shapes (None: the stock chain)
RMS_FN = None
# JOINT_HEADS: fn(x, w, eps, cos, sin, mem) -> the (hi, lo) bf16 limbs of the rotate_half RoPE of RMSNorm(x) * w (w a
# per-row table), or None where it does not apply (then RMS_FN + ROPE_SPLIT_FN as two steps)
RMS_ROPE_SPLIT_FN = None
# fn(x, w, eps, cos, sin, mem) -> the float32 rotate_half RoPE of RMSNorm(x) * w (w a [1, D] row or a per-row table)
# in one program, or None where it does not apply (the streams' own heads: then RMS_FN + ROPE_FN)
RMS_ROPE_FN = None
# with ROPE_SWAP: fn(x, [cos | cos], [sin | sin], mem) -> x * [cos | cos] + rotate_half(x) * [sin | sin] in one pass
# (e.g. rope_rows.fused_rope: -x2 * sin is x2 * -sin exactly), or None where it does not take the shapes
ROPE_FN = None
# with ROPE_SWAP: fn(x, [cos | cos], [sin | sin], mem) -> the bf16 limbs (hi, lo) of ROPE_FN's output in one pass (e.g.
# rope_rows.fused_rope_split), for a q / k only ever split into its limbs; None where it does not take the shapes
ROPE_SPLIT_FN = None
_LIMB_HANDLES = set()  # ids of the hi limbs _rope returned for ROPE_SPLIT_FN (freed by _attend after the QK^T product)
# rotary tensor id -> (the tensor, held so its id stays valid; [cos | cos]; [-sin | sin]; [sin | sin])
_ROPE_TABLES = {}


def _rope_tables(freqs, half, rot=False):
    """([cos | cos], [-sin | sin]) for the swap form, or ([cos | cos], [sin | sin]) for rotate_half (rot)."""
    hit = _ROPE_TABLES.get(id(freqs))
    if hit is None or hit[0] is not freqs:
        if len(_ROPE_TABLES) >= 8:
            _ROPE_TABLES.clear()
        S = freqs.shape[0]
        f = ttnn.reshape(freqs, (1, 1, S, 2 * half))
        cos = ttnn.slice(f, (0, 0, 0, 0), (1, 1, S, half))
        sin = ttnn.slice(f, (0, 0, 0, half), (1, 1, S, 2 * half))
        hit = (
            freqs,
            ttnn.concat([cos, cos], dim=-1),
            ttnn.concat([ttnn.neg(sin), sin], dim=-1),
            ttnn.concat([sin, sin], dim=-1),
        )
        _ROPE_TABLES[id(freqs)] = hit
    return (hit[1], hit[3]) if rot else (hit[1], hit[2])


# float32 logits bytes per device one attention may materialise: past it the queries attend in row blocks
# (None: always whole)
ATTEND_LOGITS_BYTES = None
# the short tail row block (Sq % step rows) merged into the block before it: one call fewer per attention
ATTEND_MERGE_TAIL = False
# ROW_BLOCKS_FN(B, H, Sq, D, step) -> [(r0, r1), ...] covering [0, Sq) in blocks of at most step rows, or None (the
# step blocks above): lets the model pick block sizes its P @ V program can take
ROW_BLOCKS_FN = None
# ROW_BLOCKS_END_FN() -> None, called once _attend's query rows (all its row blocks) are done (None: no call)
ROW_BLOCKS_END_FN = None
# optional fn(target): set (o, row0) before a row block's attention (None after it); a P @ V that honours it writes the
# block's output into rows row0.. of o and returns o (then no concat of the blocks)
ROW_OUT_FN = None
# the shared V (SHARE_SPLIT) as its bf16 hi limb only, (hi, hi): for a P @ V that never reads V's lo limb
V_HI_ONLY = False
# the attention softmax's float32 logits in L1 (subtract / exp in place), only the probabilities written to DRAM
SOFTMAX_L1 = False
# the q / k RMSNorm's x * x and x * r and the RoPE's halves and their swap in L1 (False: DRAM)
QK_NORM_L1 = False
# with QK_NORM_L1, also the normalised q / k and the RoPE's two products in L1 (only the roped q / k in DRAM)
QK_ROPE_L1 = False
# the attention softmax (mask add .. divide) as one bit-identical kernel: f(s, mask_add or None, mem) -> p
SOFTMAX_FN = None
# SOFTMAX_FN(..., split_mem=) -> (p, (hi, lo)): the probabilities' bf16 limbs for the precise P @ V made in the
# softmax pass (P itself is then not written); False: SOFTMAX_FN writes P
SOFTMAX_SPLIT = False
# QK^T fused into the split softmax (precise EXACT_QK + SOFTMAX_SPLIT): f(q, k, mask_add, split_mem) -> (p, (hi, lo), r)
# as SOFTMAX_FN(QK^T(q, k), mask_add, ..., split_mem=) makes them (r: None, or the rows' 1 / den [.., Sq, 1] when the
# limbs are of the unnormalised e: P @ V is then scaled by r), or None (then the separate QK^T and softmax run)
QK_SOFTMAX_FN = None


def build(device, torch_module=None):
    return TtQwenJointAttention(device, torch_module)


def attention(device, torch_module=None):
    return TtQwenJointAttention(device, torch_module)
