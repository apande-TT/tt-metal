# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""On-disk cache of the device-format weights.

Building the model converts every weight on the host (tilizing, and packing the decoder's matmul
weights to bfloat8_b), which takes about 35 s. `cached_weights` saves each converted tensor the
first time and loads it on every later build, so only the first start pays for the conversion.

The cache lives under `$TT_METAL_CACHE` (the kernel cache's root, persisted by `tt serve`), else
`~/.cache/tt-metal-cache`, in a directory keyed by the checkpoint revision and the component's
source, so a new checkpoint or a changed component builds a fresh cache. A build that converts weights
then deletes that component's other caches: each holds a full copy of its weights (4.7 GB for the
decoder).
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import os
import pathlib
import re
import shutil

import torch

import ttnn


def cache_dir(model, component) -> pathlib.Path:
    """The cache directory for `component` (a stub module) built from `model`'s checkpoint."""
    root = os.environ.get("TT_METAL_CACHE") or str(pathlib.Path.home() / ".cache" / "tt-metal-cache")
    revision = (
        getattr(model.config, "_commit_hash", None) or hashlib.sha1(model.config.to_json_string().encode()).hexdigest()
    )
    source = hashlib.sha1(pathlib.Path(inspect.getfile(component)).read_bytes()).hexdigest()
    name = component.__name__.rsplit(".", 1)[-1]
    return pathlib.Path(root) / "voxtral_mini_3b_2507" / "weights" / f"{name}-{revision[:12]}-{source[:12]}"


def _tag(value) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")


@contextlib.contextmanager
def cached_weights(directory: pathlib.Path):
    """While active, every `ttnn.from_torch(tensor, ..., device=...)` is served from `directory`:
    the n-th call loads the n-th saved tensor, or converts and saves it when it is missing."""
    directory.mkdir(parents=True, exist_ok=True)
    original = ttnn.from_torch
    calls, saved = [0], [0]

    def from_torch(tensor, dtype=None, *, layout=None, device=None, memory_config=None, **kwargs):
        if device is None or kwargs or not isinstance(tensor, torch.Tensor):
            return original(tensor, dtype, layout=layout, device=device, memory_config=memory_config, **kwargs)
        index = calls[0]
        calls[0] += 1
        shape = "x".join(str(s) for s in tensor.shape)
        path = directory / f"{index:04d}-{_tag(dtype)}-{_tag(layout)}-{shape}.tensorbin"
        host = None
        if path.exists():
            try:
                host = ttnn.load_tensor(str(path))
            except Exception:  # noqa: BLE001 - an unreadable file is rebuilt below
                host = None
            if host is not None and list(host.shape) != list(tensor.shape):
                host = None
        if host is None:
            host = original(tensor, dtype, layout=layout)
            partial = path.with_name("partial-" + path.name)
            ttnn.dump_tensor(str(partial), host)
            os.replace(partial, path)
            saved[0] += 1
        if memory_config is None:
            return ttnn.to_device(host, device)
        return ttnn.to_device(host, device, memory_config=memory_config)

    ttnn.from_torch = from_torch
    try:
        yield
    finally:
        ttnn.from_torch = original
    if saved[0]:
        component = directory.name.rsplit("-", 2)[0]
        for other in directory.parent.glob(f"{component}-*-*"):
            if other != directory and other.is_dir() and other.name.rsplit("-", 2)[0] == component:
                shutil.rmtree(other, ignore_errors=True)
