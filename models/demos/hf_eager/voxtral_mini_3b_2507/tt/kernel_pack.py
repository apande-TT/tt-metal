# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Compiled device programs shipped with a package: `kernels.zip` beside `serve.py`.

tt-metal compiles a program the first time it runs and keeps it under $TT_METAL_CACHE. The prefill's programs
depend on the prompt's size (a multiple of PREFILL_BUCKET tokens), so a server would compile every program on
its first start and a size's prefill programs on its first prompt of that size. `build` runs the server's
warm-up and then the prefill at every size up to MAX_CONTEXT, and packs the programs each step runs: group
"base" (the warm-up's) and one group per size (the programs of its prefill that the warm-up does not run;
sizes share some). A server unpacks "base" at start and a size's group before its first prompt of that
size. tt-metal checks every program against its recorded sources and compiles any that
differ; the sources are recorded by absolute path, so an archive is valid only in the image it was built in,
with the cache at the same path (/cache in the package's container).

The archive keeps what tt-metal reads to reuse a program: the ELFs without their debug sections, the
dependency hashes, the build states and the generated sources. Object files are stored empty: tt-metal checks
that they exist, and reads them only to relink, after a compile or when the firmware or a linker script it
links against has changed. The index records those files' hashes, and an archive whose files differ from the
image's is not used (the programs are then compiled).

    python -m models.demos.hf_eager.voxtral_mini_3b_2507.tt.kernel_pack /cache/kernels.zip
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import time
import zipfile

ARCHIVE = pathlib.Path(__file__).resolve().parents[1] / "kernels.zip"
INDEX = "index.json"


def _sha256(path) -> str | None:
    try:
        return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


class KernelPack:
    """An archive's programs, unpacked into $TT_METAL_CACHE by group. False when there is no archive, no
    $TT_METAL_CACHE, or the archive was built against other firmware."""

    def __init__(self, archive=ARCHIVE, cache: str | None = None):
        self.cache = cache or os.environ.get("TT_METAL_CACHE")
        self._zip = zipfile.ZipFile(archive) if self.cache and pathlib.Path(archive).is_file() else None
        self._done = set()
        if self._zip is not None:
            index = json.loads(self._zip.read(INDEX))
            changed = [path for path, digest in index["links"].items() if _sha256(path) != digest]
            if changed:
                print(f"[kernel-pack] not using {archive}: built against another {changed[0]}", flush=True)
                self._zip = None
                return
            self._groups = index["groups"]
            self._files = {}
            for name in self._zip.namelist():
                program = "/".join(name.split("/")[:4])  # tt-metal-cache<key>/kernels/<kernel>/<hash>
                if program != name:
                    self._files.setdefault(program, []).append(name)

    def __bool__(self) -> bool:
        return self._zip is not None

    def seed(self, group) -> int:
        """Unpack the programs of `group` ("base" or a prompt size) that the cache lacks; how many."""
        group = str(group)
        if self._zip is None or group in self._done:
            return 0
        self._done.add(group)
        added = 0
        for program in self._groups.get(group, []):
            target = os.path.join(self.cache, program)
            if os.path.lexists(target):
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            # Whole directories appear at once, so tt-metal never sees a program with some of its files.
            staging = tempfile.mkdtemp(prefix=".unpack-", dir=os.path.dirname(target))
            try:
                for name in self._files[program]:
                    self._zip.extract(name, staging)
                os.rename(os.path.join(staging, program), target)
                added += 1
            except OSError:
                if not os.path.isdir(target):  # not simply another process's copy, unpacked or compiled first
                    raise
            finally:
                shutil.rmtree(staging, ignore_errors=True)
        return added


def _programs(cache: pathlib.Path) -> dict:
    """Each program directory's modification time. tt-metal rewrites a program's generated sources whenever
    it builds it, compiling or reusing it, so the directories a run changes are the programs it ran, provided
    that neither the program cache nor the build-once cache already held them."""
    programs = (p for p in cache.glob("tt-metal-cache*/kernels/*/*") if p.is_dir())
    return {str(p.relative_to(cache)): p.stat().st_mtime_ns for p in programs}


def pack(out, cache: pathlib.Path, groups: dict) -> None:
    import ttnn

    strip = pathlib.Path(ttnn.__file__).resolve().parents[2] / "runtime/sfpi/compiler/bin/riscv-tt-elf-strip"
    programs = sorted(set().union(*groups.values()))
    links = {}  # what the ELFs were linked against: lines of `"path"<TAB>hash`
    for program in programs:
        for dephash in (cache / program).glob("*/*.elf.dephash"):
            for line in dephash.read_text().splitlines():
                path = line.rsplit("\t", 1)[0].strip('"')
                links.setdefault(path, _sha256(path))
    partial = pathlib.Path(out).with_name("partial-" + pathlib.Path(out).name)
    archive = zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=9)
    with tempfile.TemporaryDirectory() as tmp, archive as z:
        z.writestr(INDEX, json.dumps({"links": links, "groups": groups}))
        stripped = os.path.join(tmp, "stripped.elf")
        for program in programs:
            for path in sorted((cache / program).rglob("*")):
                if not path.is_file() or path.name.endswith((".log", ".xip.elf")):  # build logs; written at load
                    continue
                name = str(path.relative_to(cache))
                if path.suffix == ".o":
                    z.writestr(name, b"")
                elif path.suffix == ".elf":
                    subprocess.run([str(strip), "--strip-debug", "-o", stripped, str(path)], check=True)
                    z.write(stripped, name)
                else:
                    z.write(path, name)
    os.replace(partial, out)


def build(out, max_tokens: int | None = None) -> None:
    """Compile every program a server runs, in an empty $TT_METAL_CACHE on device 0, and pack them into `out`."""
    import torch

    import ttnn
    from models.demos.hf_eager.voxtral_mini_3b_2507.tt.voxtral_mini import (
        L1_SMALL_SIZE,
        MAX_CONTEXT,
        PREFILL_BUCKET,
        TRACE_REGION_SIZE,
        VoxtralMini,
    )

    cache = pathlib.Path(os.environ["TT_METAL_CACHE"])
    if _programs(cache):
        raise SystemExit(f"{cache} already holds compiled programs; build needs a cache without them")
    device = ttnn.open_device(device_id=0, l1_small_size=L1_SMALL_SIZE, trace_region_size=TRACE_REGION_SIZE)
    try:
        model = VoxtralMini(device)
        model.warm_up()
        groups = {"base": sorted(_programs(cache))}
        base = set(groups["base"])
        print(f"[kernel-pack] warm-up: {len(base)} programs", flush=True)
        model.close()
        layers, model.lm.num_layers = model.lm.num_layers, 1  # every layer runs the same programs
        try:
            for size in range(PREFILL_BUCKET, (max_tokens or MAX_CONTEXT) + 1, PREFILL_BUCKET):
                start = time.time()
                before = _programs(cache)
                device.clear_program_cache()
                ttnn.device.ClearKernelCache()
                logits = model._prefill(model._prompt_embeds(torch.zeros(1, size, dtype=torch.long), None), size)
                ttnn.synchronize_device(device)
                del logits
                after = _programs(cache)
                ran = {p for p, mtime in after.items() if before.get(p) != mtime}
                groups[str(size)] = sorted(ran - base)
                print(
                    f"[kernel-pack] {size} tokens: {len(ran)} programs, {len(after) - len(before)} new, "
                    f"{time.time() - start:.1f} s",
                    flush=True,
                )
        finally:
            model.lm.num_layers = layers
    finally:
        ttnn.close_device(device)
    pack(out, cache, groups)
    total = len(set().union(*groups.values()))
    print(f"[kernel-pack] {total} programs in {out} ({os.path.getsize(out) / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compile and pack every program the Voxtral Mini server runs")
    ap.add_argument("out", help="the archive to write (a package ships it as kernels.zip beside serve.py)")
    ap.add_argument("--max-tokens", type=int, help="the largest prompt size to compile (default: the context)")
    args = ap.parse_args()
    build(args.out, args.max_tokens)
