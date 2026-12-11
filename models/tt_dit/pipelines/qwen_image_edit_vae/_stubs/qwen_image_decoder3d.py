"""tt_hw_planner: native TTNN port of the Qwen-Image VAE decoder (`AutoencoderKLQwenImage.decoder`).

Component: qwen_image_decoder3d  (torch reference: diffusers QwenImageDecoder3d)

QwenImageDecoder3d is architecturally identical to the Wan2.1 VAE decoder (causal 3D convs,
RMS norms, mid-block attention, resample up-blocks), so this reuses tt_dit's native
`WanDecoder3d` rather than the LM-head scaffold this stub was seeded with.

Tensor-parallel scheme (TP over the 1xN mesh): a conv VAE has no large matmul to column/row split
-- its cost is the spatial convolutions -- so the parallel axis is SPATIAL. The activation is
partitioned along W across the mesh (each chip convolves its own W-slice; WanCausalConv3d
exchanges halos with its neighbours), conv/norm weights stay replicated, and the output is
all-gathered along W. The math is unchanged: the gathered output equals the single-device decode.

On a Galaxy the 1x32 line is run as an 8x4 grid (see _mesh.py: CCLs along the 32-chip line
deadlock): the activation is zero-padded up to the grid, partitioned H over the 8-axis and W over
the 4-axis, and the gathered output is cropped back to the logical size.
"""

from __future__ import annotations

import ttnn
from models.tt_dit.models.vae.vae_wan2_1 import WanDecoder3d
from models.tt_dit.parallel.config import ParallelFactor, VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.pipelines.qwen_image_edit_vae._stubs._mesh import mesh_shape, pad_to_multiple, physical_grid
from models.tt_dit.utils.conv3d import aligned_channels, count_convs

# Mesh axes carrying the H and W partitions of the (8x4) grid.
_H_AXIS = 0
_W_AXIS = 1
# the gathered [B, T, H, W * C] output to BCTHW without a [.., W, C] view (C = 3: 12-byte rows, which every
# ROW_MAJOR op moves one at a time): tilize + transpose to [W * C, H], whose rows split into (W, C) as a view, a
# whole-row permute to [C, W, H], then tilize + transpose back to [C, H, W]. Data movement only (bit-identical).
CHANNELS_BY_TRANSPOSE = False
# with CHANNELS_BY_TRANSPOSE, H unsplit: the output's W / batch gathers on the tiled [B, 1, H, W * C] rows (bit-identical)
GATHER_TILED = False


class TtQwenImageDecoder3d:
    def __init__(self, device, torch_module, batch_parallel=False, single_frame=False, blocking=None, ccl_links=1):
        """batch_parallel: split the batch over mesh axis 0 (DP) instead of partitioning H there. The
        Wan causal conv fuses its temporal front pad into the H halo exchange, and that fused
        neighbor_pad only takes B=1; with H unsplit the pad is a plain ttnn.pad and B > 1 runs.
        single_frame: the decoder only ever sees T = 1 latents (images), so every causal conv keeps just
        its last temporal tap (see _resident.fold_single_frame_convs); blocking optionally re-blocks those
        folded convs. ccl_links: fabric links per collective (halo exchanges and the output gathers)."""
        self.device = device = physical_grid(device)
        shape = mesh_shape(device)
        self.batch_axis = _H_AXIS if (batch_parallel and shape[_H_AXIS] > 1) else None
        self.parallel_config = VaeHWParallelConfig(
            height_parallel=ParallelFactor(
                factor=1 if self.batch_axis is not None else shape[_H_AXIS], mesh_axis=_H_AXIS
            ),
            width_parallel=ParallelFactor(factor=shape[_W_AXIS], mesh_axis=_W_AXIS),
        )
        self.batch_factor = shape[_H_AXIS] if self.batch_axis is not None else 1
        self.ccl_manager = CCLManager(device, topology=ttnn.Topology.Linear, num_links=ccl_links)
        self.out_channels = torch_module.conv_out.out_channels

        self.decoder = WanDecoder3d(
            dim=torch_module.dim,
            z_dim=torch_module.z_dim,
            dim_mult=list(torch_module.dim_mult),
            num_res_blocks=torch_module.num_res_blocks,
            attn_scales=list(torch_module.attn_scales),
            temperal_upsample=list(torch_module.temperal_upsample),
            out_channels=self.out_channels,
            mesh_device=device,
            ccl_manager=self.ccl_manager,
            parallel_config=self.parallel_config,
            # fp32 end-to-end: the bf16 decode drifts to PCC ~0.982 through the deep conv stack.
            dtype=ttnn.float32,
        )
        self.single_frame = single_frame
        if single_frame:
            from models.tt_dit.pipelines.qwen_image_edit_vae._stubs._resident import fold_single_frame_convs

            fold_single_frame_convs(self.decoder, blocking=blocking)
        self.decoder.load_torch_state_dict(torch_module.state_dict())
        self.num_convs = count_convs(self.decoder)
        # Every child of the Wan stack runs as its graduated port (causal conv, RMS norm, residual /
        # mid / attention / up block, resample with the zero_pad2d / upsample op ports) on the
        # partitioned activation; see _resident.py.
        from models.tt_dit.pipelines.qwen_image_edit_vae._stubs._resident import attach_block_ports, ports_of

        self.ports = attach_block_ports(
            self.decoder, device, self.parallel_config, self.ccl_manager, torch_stack=torch_module
        )
        # the repeated stack of up-block ports, as a plain list
        self.up_blocks = ports_of(self.ports, self.decoder.up_blocks)
        # the mid block's residual blocks (a second repeated stack, HF decoder.mid_block.resnets)
        self.mid_block_resnets = ports_of(self.ports, self.decoder.mid_block.resnets)
        # called after each up block (None: nothing): e.g. free the halo buffers cached for that block's shapes, so a
        # full-resolution decode holds one level's buffers at a time instead of every level's
        self.after_up_block = None
        for port in self.up_blocks:

            def run(*a, _port=port, **k):
                out = type(_port).forward_sharded(_port, *a, **k)  # late-bound (a class swapped in later is honoured)
                if self.after_up_block is not None:
                    self.after_up_block()
                return out

            port.forward_sharded = run

    def __call__(self, x, feat_cache=None, feat_idx=None, **_ignored):
        # x: replicated TILE [B, C=z_dim, T, H, W] (BCTHW, like the torch reference).
        B, C, T, H, W = x.shape
        assert T == 1 or not self.single_frame, f"single_frame decoder got T={T}"
        pc = self.parallel_config

        if x.dtype != ttnn.float32:
            x = ttnn.typecast(x, ttnn.float32)
        x = ttnn.permute(x, (0, 2, 3, 4, 1))  # BTHWC
        c_pad = aligned_channels(C) - C
        if c_pad:
            x = ttnn.pad(x, [(0, 0), (0, 0), (0, 0), (0, 0), (0, c_pad)], value=0.0)
        x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        if self.batch_axis is not None:
            assert B % self.batch_factor == 0, f"batch {B} must divide the {self.batch_factor}-way batch axis"
            x = ttnn.mesh_partition(x, dim=0, cluster_axis=self.batch_axis)
        # zero-pad H/W up to the grid; the Wan body masks the padding via logical_h / logical_w
        x, Hp = pad_to_multiple(x, 2, pc.height_parallel.factor)[0], H + (-H) % pc.height_parallel.factor
        x, Wp = pad_to_multiple(x, 3, pc.width_parallel.factor)[0], W + (-W) % pc.width_parallel.factor
        if pc.height_parallel.factor > 1:
            x = ttnn.mesh_partition(x, dim=2, cluster_axis=pc.height_parallel.mesh_axis)
        if pc.width_parallel.factor > 1:
            x = ttnn.mesh_partition(x, dim=3, cluster_axis=pc.width_parallel.mesh_axis)

        # Fresh causal-conv cache, exactly as the reference's first (and only) chunk sees it.
        tt_feat_cache = [None] * self.num_convs
        tt_feat_idx = [0]
        out, _logical_h, _logical_w = self.decoder(x, H, feat_cache=tt_feat_cache, feat_idx=tt_feat_idx, logical_w=W)

        # gather with W and C merged into one row: the ROW_MAJOR all_gather of this fp32 3-channel output
        # (12-byte rows) corrupts it (row 0 of some W-shards came back zero, other pixels off by up to 1.0)
        ob, ot, oh, ow, oc = out.shape
        out = ttnn.reshape(out, (ob, ot, oh, ow * oc))
        if (
            GATHER_TILED
            and CHANNELS_BY_TRANSPOSE
            and ot == 1
            and pc.height_parallel.factor == 1
            and oh % 32 == 0
            and (ow * oc) % 32 == 0
            and (ow * pc.width_parallel.factor) % 32 == 0
        ):
            # the tilize CHANNELS_BY_TRANSPOSE runs after the gathers, before them: tile-aligned W * C rows gather
            # natively (the row-major form is an all_broadcast + concat per gather)
            out = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
        out = self.ccl_manager.all_gather(out, dim=3, mesh_axis=pc.width_parallel.mesh_axis, use_hyperparams=False)
        if pc.height_parallel.factor > 1:
            out = self.ccl_manager.all_gather(out, dim=2, mesh_axis=pc.height_parallel.mesh_axis, use_hyperparams=False)
        if self.batch_axis is not None:
            out = self.ccl_manager.all_gather(out, dim=0, mesh_axis=self.batch_axis, use_hyperparams=False)
        ob, oh, ow = out.shape[0], out.shape[2], out.shape[3] // oc
        if CHANNELS_BY_TRANSPOSE and ot == 1 and oh % 32 == 0 and ow % 32 == 0:
            out = ttnn.to_layout(ttnn.reshape(out, (ob, oh, ow * oc)), ttnn.TILE_LAYOUT)
            out = ttnn.to_layout(ttnn.transpose(out, -2, -1), ttnn.ROW_MAJOR_LAYOUT)  # [B, W * C, H]
            out = ttnn.permute(ttnn.reshape(out, (ob, ow, oc, oh)), (0, 2, 1, 3))  # [B, C, W, H]
            out = ttnn.transpose(ttnn.to_layout(out, ttnn.TILE_LAYOUT), -2, -1)  # [B, C, H, W]
            out = ttnn.reshape(out, (ob, oc, 1, oh, ow))
            if pc.height_parallel.factor > 1:
                lh, lw = H * oh // Hp, W * ow // Wp
                if (oh, ow) != (lh, lw):
                    out = ttnn.slice(out, (0, 0, 0, 0, 0), (ob, oc, 1, lh, lw))
        else:
            out = ttnn.reshape(out, (ob, ot, oh, ow, oc))
            if pc.height_parallel.factor > 1:
                lh, lw = H * oh // Hp, W * ow // Wp
                if (oh, ow) != (lh, lw):
                    out = ttnn.slice(out, (0, 0, 0, 0, 0), (ob, ot, lh, lw, oc))

            # BCTHW while still ROW_MAJOR: tilizing BTHWC would pad its 3 channels to a 32-wide tile first
            out = ttnn.permute(out, (0, 4, 1, 2, 3))
            out = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
        if out.shape[1] != self.out_channels:
            ob, _, ot, oh, ow = out.shape
            out = ttnn.slice(out, (0, 0, 0, 0, 0), (ob, self.out_channels, ot, oh, ow))
        return out


def build(device, torch_module, **kwargs):
    return TtQwenImageDecoder3d(device, torch_module, **kwargs)
