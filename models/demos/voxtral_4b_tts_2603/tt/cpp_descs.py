# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The cpp_* generic ops' program descriptors, each built once for everything it is built from.

A descriptor is a pure function of its op's shapes, dtypes, memory configs and buffer addresses on one device, and
building one in Python -- a runtime-args list for every core -- costs the host more than the device spends running
the op (~0.1-0.2 ms each, ~180 of them a prefill). `ttnn.generic_op` copies the descriptor it is given, so one
descriptor serves every call with the same key.
"""

from __future__ import annotations

import collections

# Descriptors kept, least recently used dropped first.
KEEP = 2048

_DESCS = collections.OrderedDict()


def cached(key, build):
    """The descriptor `build()` returns for `key`, built the first time `key` is asked for. `key` must name
    everything `build` reads: the device, shapes, dtypes, memory configs and buffer addresses."""
    desc = _DESCS.get(key)
    if desc is None:
        desc = _DESCS[key] = build()
        if len(_DESCS) > KEEP:
            _DESCS.popitem(last=False)
    else:
        _DESCS.move_to_end(key)
    return desc
