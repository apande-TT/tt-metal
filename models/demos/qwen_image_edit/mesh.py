# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device opening for the standalone entry points (demo, perf test, the harness selftests).

The pipeline itself (tt/) never opens a device: build_pipeline runs on the device it is handed. The
e2e test gets its mesh from the conftest `mesh_device` fixture with the same parameters as here.
"""
from __future__ import annotations

import ttnn

# Galaxy: 32 Wormhole chips as the physical 8x4 grid (the harness's --mesh 4,8 is the same 32 chips;
# build_pipeline reshapes a 1x32 / 4x8 handle to 8x4 in place).
MESH_SHAPE = (8, 4)
# the 8-chip axis is a ring (wraparound links): the TP all_to_all routes each block the shorter way round
FABRIC_CONFIG = ttnn.FabricConfig.FABRIC_1D_RING

# trace_region_size is sized from the LARGEST stage trace. Measured on T3K at B=32: denoise 760.3 MB (precise
# transformer: 60 blocks x cond + uncond, 2-limb projections, exact-lane QK^T), vision_encode 548.2 MB,
# vae_decode 266.5 MB; 896 MB is ~1.18x the largest. On this 8x4 Galaxy the per-chip denoise trace is
# smaller (DP=4 splits its batch); every stage captured at full depth and B=32 inside 896 MB
# (tests/test_pipeline_contract.py::test_trace_capture, 2026-09-25).
DEVICE_PARAMS = {"l1_small_size": 24576, "trace_region_size": 896 * 1024 * 1024, "num_command_queues": 1}


def open_mesh(device_params=None, mesh_shape=MESH_SHAPE):
    """Open the Galaxy as an 8x4 mesh with 1D ring fabric (what the e2e test's mesh_device fixture opens)."""
    params = dict(DEVICE_PARAMS)
    params.update(device_params or {})
    ttnn.set_fabric_config(FABRIC_CONFIG)
    return ttnn.open_mesh_device(ttnn.MeshShape(*mesh_shape), **params)


def close_mesh(mesh):
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
