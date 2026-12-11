# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The VAE mid-block attention (tt_dit WanAttentionBlock) with its queries split over the mesh.

The stock block gathers the H / W-partitioned activation and, for a single frame (B * T = 1: nothing to split over
T), runs the same full single-head SDPA over all H * W tokens on every chip. Here each chip still forms the whole
norm / q / k / v (K and V are needed whole), but attends only its 1 / n of the query rows; the projected rows are
all-gathered back in order. Each query row's softmax and P @ V read the same K / V rows in the same chunks as in the
whole-sequence SDPA, so the result is the stock block's. Installed per instance (install_query_split), the shared
class is untouched.
"""
from __future__ import annotations

import math
import types

import ttnn
from models.tt_dit.models.vae.vae_wan2_1 import WanAttentionBlock


def _query_split_forward(self, x_BTHWC, logical_h, logical_w=0):
    pc = self.parallel_config
    axes = [
        (p.mesh_axis, p.factor) for p in (pc.height_parallel, pc.width_parallel) if p.factor > 1
    ]  # partitioned in this order, gathered in reverse
    # mesh axes holding identical replicas of this activation (install's replicated_axes): their chips split the query
    # rows too, outermost
    axes = [a for a in getattr(self, "_qs_replicated_axes", ()) if a[0] not in {ax for ax, _ in axes}] + axes
    n = math.prod(f for _, f in axes)
    B, T = int(x_BTHWC.shape[0]), int(x_BTHWC.shape[1])
    if B * T != 1 or n <= 1:
        return WanAttentionBlock.forward(self, x_BTHWC, logical_h, logical_w)
    residual_BTHWC = x_BTHWC
    if pc.height_parallel.factor > 1:
        x_BTHWC = self.ccl_manager.all_gather_persistent_buffer(x_BTHWC, dim=2, mesh_axis=pc.height_parallel.mesh_axis)
    if pc.width_parallel.factor > 1:
        x_BTHWC = self.ccl_manager.all_gather_persistent_buffer(x_BTHWC, dim=3, mesh_axis=pc.width_parallel.mesh_axis)
    x_BTHWC = ttnn.to_layout(x_BTHWC, ttnn.ROW_MAJOR_LAYOUT)
    padded_h, padded_w = int(x_BTHWC.shape[2]), int(x_BTHWC.shape[3])
    if padded_h > logical_h:
        x_BTHWC = x_BTHWC[:, :, :logical_h, :, :]
    if logical_w > 0 and padded_w > logical_w:
        x_BTHWC = x_BTHWC[:, :, :, :logical_w, :]
    _, _, H, W, C = (int(s) for s in x_BTHWC.shape)
    N = H * W
    if N % (32 * n):  # the query rows do not split into whole tiles per chip: the stock block
        x_BTHWC = None
        return WanAttentionBlock.forward(self, residual_BTHWC, logical_h, logical_w)
    x_TNC = ttnn.to_layout(ttnn.reshape(x_BTHWC, (1, N, C)), ttnn.TILE_LAYOUT)
    x_TNC = self.norm(x_TNC, compute_kernel_config=self.hifi4_compute_kernel_config)
    default_block_size = (2, 2, 2) if x_TNC.dtype == ttnn.float32 else (8, 8, 8)
    x_TND = self.to_qkv(
        x_TNC, compute_kernel_config=self.mm_compute_kernel_config, default_block_size=default_block_size
    )
    q, k, v = ttnn.transformer.split_query_key_value_and_split_heads(x_TND, num_heads=1, transpose_key=False)
    dtype = q.dtype
    q, k, v = (t if t.dtype == ttnn.bfloat16 else ttnn.typecast(t, ttnn.bfloat16) for t in (q, k, v))
    for ax, _ in axes:  # this chip's query rows: chunk i_h * f_w + i_w of N
        q = ttnn.mesh_partition(q, dim=2, cluster_axis=ax)
    out = ttnn.transformer.scaled_dot_product_attention(
        q,
        k,
        v,
        is_causal=False,
        program_config=self.sdpa_program_config,
        compute_kernel_config=self.sdpa_compute_kernel_config,
    )
    out = ttnn.typecast(out, dtype) if out.dtype != dtype else out
    out = self.proj(
        ttnn.transformer.concatenate_heads(out),
        compute_kernel_config=self.mm_compute_kernel_config,
        default_block_size=default_block_size,
    )
    for ax, _ in reversed(axes):
        out = self.ccl_manager.all_gather_persistent_buffer(out, dim=1, mesh_axis=ax)
    out = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
    if padded_h > H or (logical_w > 0 and padded_w > W):
        o = ttnn.reshape(out, (1, H, W, C))
        if padded_w > W:
            o = ttnn.pad(o, [(0, 0), (0, 0), (0, padded_w - W), (0, 0)], value=0.0)
        if padded_h > H:
            o = ttnn.pad(o, [(0, 0), (0, padded_h - H), (0, 0), (0, 0)], value=0.0)
        out = ttnn.reshape(o, (1, 1, int(o.shape[1]), int(o.shape[2]), C))
    else:
        out = ttnn.reshape(out, (1, 1, H, W, C))
    if pc.height_parallel.factor > 1:
        out = ttnn.mesh_partition(out, dim=2, cluster_axis=pc.height_parallel.mesh_axis)
    if pc.width_parallel.factor > 1:
        out = ttnn.mesh_partition(out, dim=3, cluster_axis=pc.width_parallel.mesh_axis)
    out = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
    return ttnn.add(out, residual_BTHWC)


def install_query_split(module, ports=(), replicated_axes=()):
    """The query-split forward on every WanAttentionBlock under module (tt_dit Module tree); returns the count.

    A block wrapped by a resident port (ports: the encoder / decoder port list) keeps its port routing -- the port's
    body forward is swapped, so the stack still enters (and the tracker still counts) the port's forward_sharded.
    replicated_axes: [(mesh_axis, size)] along which every chip holds the same activation (e.g. one image run whole on
    every batch row): those chips take distinct query rows as well."""
    by_body = {id(getattr(p, p.BODY_ATTR)): p for p in ports if hasattr(p, "_body_forward")}
    count = 0
    stack = [module]
    while stack:
        m = stack.pop()
        if isinstance(m, WanAttentionBlock):
            m._qs_replicated_axes = tuple((int(ax), int(f)) for ax, f in replicated_axes if int(f) > 1)
            port = by_body.get(id(m))
            if port is not None:
                port._body_forward = _query_split_forward
            else:
                m.forward = types.MethodType(_query_split_forward, m)
            count += 1
        stack.extend(c for _, c in m.named_children())
    return count
