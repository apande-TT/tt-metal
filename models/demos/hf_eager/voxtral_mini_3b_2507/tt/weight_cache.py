# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""On-disk cache of the device-format weights.

Building the model converts every weight on the host (tilizing, and packing the decoder's matmul
weights to bfloat8_b, which takes about 25 s one weight at a time). `cached_weights` saves each
converted tensor the first time and loads it on every later build, so only the first start pays for
the conversion, and packs the bfloat8_b weights in worker processes, in parallel with each other and
with the rest of the build: the build gets each of them as an allocated device tensor, which `fill`
writes once the workers are done.

The cache lives under `$TT_METAL_CACHE` (the kernel cache's root, persisted by `tt serve`), else
`~/.cache/tt-metal-cache`, in a directory keyed by the checkpoint revision and the component's
source, so a new checkpoint or a changed component builds a fresh cache. A build that converts weights
then deletes that component's other caches: each holds a full copy of its weights (4.7 GB for the
decoder).
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import inspect
import json
import math
import os
import pathlib
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading

import torch

import ttnn

_PACKERS = None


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


def _save(host, path: pathlib.Path) -> None:
    partial = path.with_name("partial-" + path.name)
    ttnn.dump_tensor(str(partial), host)
    os.replace(partial, path)


# Packing to bfloat8_b reads the L1 alignment from tt-metal's hardware layer, which would otherwise
# discover the real chips from every worker; a mock Blackhole P150 (UMD's example descriptor) gives the
# same alignment, so the same bytes, without touching the hardware.
_MOCK_P150 = """\
arch:
  0: blackhole
chips: {}
chip_unique_ids:
  0: 4476187513037
ethernet_connections: []
ethernet_connections_to_remote_devices: []
chips_with_mmio:
  - 0: 0
io_device_type: PCIe
harvesting:
  0:
    noc_translation: true
    harvest_mask: 192
    dram_harvesting_mask: 0
    eth_harvesting_mask: 288
    pcie_harvesting_mask: 2
    l2cpu_harvesting_mask: 0
chip_to_bus_id:
  0: "0x01"
boards:
  - - board_id: 4402341478400
    - board_type: p150
    - chips:
        - 0
asic_locations:
  0: 0
chip_pci_bdfs:
  0: 0000:01:00.0
"""


class _Packers:
    """Worker processes that pack weights to bfloat8_b and save them. Each runs this module as a script
    (not multiprocessing, which would rerun the caller's main script in every worker), takes jobs on its
    stdin (a JSON header line with the dtype, shape and path, then the tensor's bytes) and answers each
    with a line on the pipe whose descriptor is its argument."""

    def __init__(self):
        try:
            cpus = len(os.sched_getaffinity(0))
        except AttributeError:
            cpus = os.cpu_count() or 2
        self._dir = tempfile.mkdtemp(prefix="voxtral-packers-")
        mock = pathlib.Path(self._dir) / "p150.yaml"
        mock.write_text(_MOCK_P150)
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(p for p in sys.path if p),
            TT_METAL_MOCK_CLUSTER_DESC_PATH=str(mock),
            LOGURU_LEVEL="WARNING",
        )
        self._jobs = queue.Queue()
        self._procs, self._replies = [], []
        for _ in range(max(1, min(8, cpus // 2))):
            read, write = os.pipe()
            self._procs.append(
                subprocess.Popen(
                    [sys.executable, "-m", __name__, str(write)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    env=env,
                    pass_fds=(write,),
                )
            )
            os.close(write)
            self._replies.append(os.fdopen(read, "rb"))
        self._threads = [
            threading.Thread(target=self._feed, args=(p, r), daemon=True) for p, r in zip(self._procs, self._replies)
        ]
        for thread in self._threads:
            thread.start()

    def submit(self, tensor: torch.Tensor, path: pathlib.Path) -> concurrent.futures.Future:
        future = concurrent.futures.Future()
        self._jobs.put((future, tensor.detach().cpu().contiguous(), path))
        return future

    def _feed(self, proc, replies):
        while (job := self._jobs.get()) is not None:
            future, tensor, path = job
            try:
                header = [str(tensor.dtype).removeprefix("torch."), list(tensor.shape), str(path)]
                proc.stdin.write(json.dumps(header).encode() + b"\n")
                proc.stdin.write(tensor.view(-1).view(torch.uint8).numpy().data)
                proc.stdin.flush()
                if replies.readline() != b"ok\n":
                    raise RuntimeError(f"packing {path.name} to bfloat8_b failed (exit code {proc.poll()})")
                future.set_result(None)
            except BaseException as e:  # noqa: BLE001 - raised by the caller's future.result()
                future.set_exception(e)

    def close(self):
        for _ in self._threads:
            self._jobs.put(None)
        for thread, proc, replies in zip(self._threads, self._procs, self._replies):
            thread.join()
            proc.stdin.close()
            proc.wait()
            replies.close()
        shutil.rmtree(self._dir, ignore_errors=True)


def _packers() -> _Packers:
    global _PACKERS
    if _PACKERS is None:
        _PACKERS = _Packers()
    return _PACKERS


def _packer(replies: int) -> None:
    """A `_Packers` worker: packs each job from stdin and answers "ok" on the `replies` descriptor."""
    torch.set_num_threads(1)
    stdin, out = sys.stdin.buffer, os.fdopen(replies, "wb", buffering=0)
    while header := stdin.readline():
        dtype, shape, path = json.loads(header)
        dtype = getattr(torch, dtype)
        data = bytearray(math.prod(shape) * torch.empty(0, dtype=dtype).element_size())
        view, got = memoryview(data), 0
        while got < len(data):
            n = stdin.readinto(view[got:])
            if not n:
                return
            got += n
        tensor = torch.frombuffer(data, dtype=dtype).reshape(shape)
        _save(ttnn.from_torch(tensor, ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT), pathlib.Path(path))
        out.write(b"ok\n")


def fill(pending: list) -> None:
    """Write the weights the workers packed into their device tensors, then stop the workers."""
    global _PACKERS
    for future, path, target in pending:
        future.result()
        ttnn.copy_host_to_device_tensor(ttnn.load_tensor(str(path)), target)
    pending.clear()
    if _PACKERS is not None:
        _PACKERS.close()
        _PACKERS = None


@contextlib.contextmanager
def cached_weights(directory: pathlib.Path, pending: list | None = None):
    """While active, every `ttnn.from_torch(tensor, ..., device=...)` is served from `directory`:
    the n-th call loads the n-th saved tensor, or converts and saves it when it is missing. On Blackhole,
    a missing bfloat8_b tensor is packed in a worker process and its device tensor written on exit, or,
    when the caller passes a `pending` list, by the caller's `fill(pending)`: until then it holds garbage."""
    directory.mkdir(parents=True, exist_ok=True)
    original = ttnn.from_torch
    calls, saved = [0], [0]
    deferred = [] if pending is None else pending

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
        if (
            host is None
            and dtype == ttnn.bfloat8_b
            and layout == ttnn.TILE_LAYOUT
            and device.arch() == ttnn.device.Arch.BLACKHOLE
        ):
            future = _packers().submit(tensor, path)
            saved[0] += 1
            target = ttnn.allocate_tensor_on_device(
                ttnn.Shape(list(tensor.shape)), dtype, layout, device, memory_config or ttnn.DRAM_MEMORY_CONFIG
            )
            deferred.append((future, path, target))
            return target
        if host is None:
            host = original(tensor, dtype, layout=layout)
            _save(host, path)
            saved[0] += 1
        if memory_config is None:
            return ttnn.to_device(host, device)
        return ttnn.to_device(host, device, memory_config=memory_config)

    ttnn.from_torch = from_torch
    try:
        yield
    finally:
        ttnn.from_torch = original
    if pending is None:
        fill(deferred)
    if saved[0]:
        component = directory.name.rsplit("-", 2)[0]
        for other in directory.parent.glob(f"{component}-*-*"):
            if other != directory and other.is_dir() and other.name.rsplit("-", 2)[0] == component:
                shutil.rmtree(other, ignore_errors=True)


if __name__ == "__main__":
    _packer(int(sys.argv[1]))
