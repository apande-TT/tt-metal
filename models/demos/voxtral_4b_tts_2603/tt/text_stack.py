# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The composed, KV-cached 26-layer Voxtral-4B-TTS-2603 text decoder, batched at B=32.

Built from NINE graduated stubs and nothing else: `token_embed`, `mistral_rotary_embedding`,
`mistral_r_m_s_norm`, `attention`, `mistral_attention`, `mlp`, `mistral_m_l_p`, `layer` and
`mistral_decoder_layer`.

ROUTING -- WHY FOUR BLOCK KINDS
`common.alias_pairs()` detects three of those nine as byte-identical twins of three others
(`attention`/`mistral_attention`, `mlp`/`mistral_m_l_p`, `layer`/`mistral_decoder_layer`): the
same graduated work product recorded twice, once under the sibling-registry tag and once under the
model's own class name. Because they are identical, WHICH member runs a given layer cannot change
the numerics -- so nothing is gained by calling both at one position and nothing is lost by
splitting them. The 26 layers are therefore built from FOUR interchangeable kinds, assigned BY
LAYER INDEX (`i % 4`):

    kind 0  `layer`                    -- the fused decoder-layer stub
    kind 1  `mistral_decoder_layer`    -- its twin, the other fused stub
    kind 2  `mistral_r_m_s_norm` -> `attention`          -> + -> `mistral_r_m_s_norm` -> `mlp`  -> +
    kind 3  `mistral_r_m_s_norm` -> `mistral_attention`  -> + -> `mistral_r_m_s_norm` -> `mistral_m_l_p` -> +

Every layer is computed exactly ONCE, and all nine stubs sit in the real forward path with their
output feeding the next layer. There is no coverage sweep anywhere in this file.

SAME-TYPED BLOCKS
`blocks` is a plain Python list whose elements are all the SAME type (`TextBlock`), because the
structural stack walk that finds a repeated stack identifies it that way. The four kinds are four
different sets of closures, so they are carried by one class with a `kind` tag and one `__call__`
rather than by four subclasses -- four subclasses would make the list heterogeneous and hide the
stack from the walk. No `__slots__` anywhere: the walk reads `__dict__`.

NUMERICS
float32 ACTIVATIONS with bfloat16 weights. All-bfloat16 puts this 26-layer stack at PCC 0.9798 --
about 0.4% per residual add over 52 of them. The PREFILL narrows q/k/v to bfloat16 because SDPA
takes nothing wider (`sdpa_device_operation.cpp:43`); the DECODE branch does not call SDPA at all
and stays float32 end to end.

THE KV CACHE
Prefill runs the graduated `is_causal=True` body unchanged and SEEDS each layer's cache from its
own post-RoPE k/v -- the cache is that tensor with a zero tail concatenated onto the sequence
axis, so there is no copy and no second source of truth. `decode_step` then appends ONE slot with
`paged_update_cache` and attends over the resident history with an EXPLICIT masked
matmul/softmax/matmul rather than `scaled_dot_product_attention_decode`, whose output measured
systematically short of the reference's (norm ratio 0.948 at PCC 0.9999). The zero tail past the
current position is masked from a staged `[C, C]` table; a zero key scores ZERO, which is an
ordinary logit rather than a negligible one. Passing no
cache leaves the prefill arithmetic bit-for-bit what the per-component PCC tests graduated on.

This module NEVER opens a device.
"""

from __future__ import annotations

import collections
import copy
import hashlib
import os

import torch

import ttnn
from models.demos.voxtral_4b_tts_2603.tt import common, cpp_fold_rows, cpp_rope_dec, cpp_row_tile


def _keep_none(h):
    """The prefix chain's last-block `trim`: none of its rows are read, only its stashed k/v, so
    the fused stubs skip that block's attention output (`keeps_none`) as well as its FFN."""
    return None


_keep_none.keeps_none = True

# The four interchangeable block kinds, in the order `i % 4` assigns them.
BLOCK_KINDS = ("layer", "mistral_decoder_layer", "composed", "mistral_composed")

# The floor the depth knob clamps UP to: all four kinds must survive a capped build, and the
# structural stack walk needs >= 3 same-typed members to recognise a stack at all.
MIN_LAYERS = 4

# Default resident capacity C for the sequence axis of the KV cache: the prefill's 64 plus 64
# decode slots. `kv_capacity=` overrides it.
DEFAULT_PREFILL_CAPACITY = 64
DEFAULT_DECODE_HEADROOM = 64

# The tallest shared prefix whose stashed k/v stays in L1 across the whole stack. Past it (the
# 208-218-token preset voices tile-round to 224), the 26 layers' stash leaves the fused SwiGLU's
# whole-activation buffer no room, so each layer's stash moves to DRAM right after the layer.
L1_STASH_ROWS = 192

# How many single-voice prompt prefixes keep their stashed k/v across calls (VOXTRAL_PREFIX_KEEP; 0: none).
PREFIX_KEEP = int(os.environ.get("VOXTRAL_PREFIX_KEEP", "32"))

# The nine stubs this module owns, as the section's own contract.
OWNED_STUBS = (
    "token_embed",
    "mistral_rotary_embedding",
    "mistral_r_m_s_norm",
    "attention",
    "mistral_attention",
    "mlp",
    "mistral_m_l_p",
    "layer",
    "mistral_decoder_layer",
)


def _tile_ceil(value: int) -> int:
    return -(-int(value) // ttnn.TILE_SIZE) * ttnn.TILE_SIZE


def decode_shard(device, rows: int, width: int):
    """HEIGHT-sharded over the batch, one user per core -- the decode op set's layout.

    Duplicated from the stubs on purpose: the stubs are the graduated work product and must stay
    importable on their own, and this module needs the same layout for the `(cos, sin)` it stages.
    """
    grid = device.compute_with_storage_grid_size()
    cols = min(int(grid.x), int(rows))
    while rows % cols:
        cols -= 1
    return ttnn.create_sharded_memory_config(
        shape=(ttnn.TILE_SIZE, int(width)),
        core_grid=ttnn.CoreGrid(y=rows // cols, x=cols),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


_ATTN_IN = ("q_proj", "k_proj", "v_proj")
_MLP_IN = ("gate_proj", "up_proj")


def _fold_norm(norm, consumer, names):
    """`(unit_norm, folded_consumer)`: the norm's gamma moved into the consumer's input weights.

    `(x * s * g) @ W.T == (x * s) @ (W * g).T`, so the composed kinds get the same one-pass norm
    the fused layer stubs use. Both are COPIES; the reference model is untouched. The folded
    weights are kept float32 so the stub rounds the product to bfloat16 exactly once.
    """
    g = norm.weight.detach().float()
    unit = copy.deepcopy(norm)
    folded = copy.deepcopy(consumer)
    with torch.no_grad():
        unit.weight = torch.nn.Parameter(torch.ones_like(unit.weight), requires_grad=False)
        for name in names:
            lin = getattr(folded, name)
            lin.weight = torch.nn.Parameter(lin.weight.detach().float() * g, requires_grad=False)
    return unit, folded


def _resid_memory(h):
    """L1 for the residual stream of every stream this stack runs (the prefix, the 640-row compact
    tail, a decode step); anything taller stays in the default (DRAM)."""
    rows = 1
    for d in list(h.shape)[:-1]:
        rows *= int(d)
    return ttnn.L1_MEMORY_CONFIG if rows <= 640 else None


def _norm_memory(h):
    """L1 for a composed block's norm outputs up to the stubs' prefill limit (continuation's 32 x 32 recompute);
    a taller batch-folded prefill writes them to DRAM, as the stubs do its other activations."""
    rows = 1
    for d in list(h.shape)[:-1]:
        rows *= int(d)
    return ttnn.L1_MEMORY_CONFIG if rows <= 1024 else ttnn.DRAM_MEMORY_CONFIG


def _stash_in_dram(block):
    """Move the prefix k/v a block stashed for the tail (`prefix_kv`) from L1 to DRAM."""
    kv = block.kv or {}
    stash = kv.get("prefix_kv")
    if not stash:
        return
    moved = []
    for t in stash:
        if t is not None and t.memory_config().buffer_type == ttnn.BufferType.L1:
            dram = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(t)
            t = dram
        moved.append(t)
    kv["prefix_kv"] = tuple(moved)


def _moved(t, memory_config):
    """A NEW tensor holding `t`'s bytes in `memory_config`, never `t` itself (whoever reads it frees it)."""
    if t.memory_config() != memory_config:
        return ttnn.to_memory_config(t, memory_config)
    out = ttnn.allocate_tensor_on_device(t.shape, t.dtype, t.layout, t.device(), memory_config)
    ttnn.copy(t, out)
    return out


def _row_tile(row):
    """A row-major `[1, 1, 1, W]` row as TILE: tt/cpp_row_tile (the row into row 0 of zeroed tiles, many cores) in
    place of the one-core tilize-with-padding -- the same bits."""
    if cpp_row_tile.supports(row):
        return cpp_row_tile.apply(row)
    return ttnn.to_layout(row, ttnn.TILE_LAYOUT)


class TextBlock:
    """ONE decoder layer, in whichever of the four interchangeable kinds built it.

    A single class, a `kind` tag and one `__call__`. The four kinds differ only in which graduated
    stubs they call, and every element of `TextStack.blocks` is an instance of THIS class so the
    list stays same-typed for a structural walk. A plain class -- no `__slots__`, because the walk
    reads `__dict__`.
    """

    def __init__(self, kind: str, index: int, parts: dict, stubs=()):
        if kind not in BLOCK_KINDS:
            raise ValueError(f"unknown block kind {kind!r}; expected one of {BLOCK_KINDS}")
        self.kind = kind
        self.index = index
        self.parts = dict(parts)
        # Which graduated stubs this block routes. Held beside `parts` rather than inside it, so
        # everything in `parts` is a callable and a structural walk cannot trip over a tuple.
        self.stubs = tuple(stubs) if stubs else tuple(parts)
        # {"k": ..., "v": ..., "capacity": C, "filled": n} -- owned by this block, seeded by its
        # own prefill, read and appended to by its own decode step.
        self.kv = None

    def part(self, name):
        return self.parts[name]

    def stub_names(self) -> tuple:
        return self.stubs

    def __call__(self, hidden_states, position_embeddings=None, position=None, decode=False, trim=None):
        """`trim`, when given, maps the post-attention residual `[1, 1, R, H]` to the rows the caller
        reads (or None for none): the FFN then runs on those rows only, the way a decode step does."""
        if self.kind in ("layer", "mistral_decoder_layer"):
            return self.parts[self.kind](
                hidden_states,
                position_embeddings=position_embeddings,
                kv_cache=self.kv,
                position=position,
                decode=decode,
                trim=trim,
            )
        # The composed kinds spell out what the fused stubs do internally, from the leaf stubs.
        # A prefill norm feeds only a matmul, so it hands over bf16; decode keeps float32.
        xn = self.parts["norm_in"](
            hidden_states,
            dtype=None if decode else ttnn.bfloat16,
            memory_config=_norm_memory(hidden_states),
        )
        attn_out = self.parts["attention"](
            xn,
            position_embeddings=position_embeddings,
            kv_cache=self.kv,
            position=position,
            decode=decode,
        )
        ttnn.deallocate(xn)
        # The float32 residual stream lives in L1 between blocks, like the acoustic stage's -- the
        # prefix's, the 640-row tail's (~72 KB a core) and a decode step's: both residual adds write
        # it there and both norms read it from there, where in DRAM each pass re-streamed it.
        resid = _resid_memory(hidden_states)
        h = ttnn.add(hidden_states, attn_out, memory_config=resid)
        ttnn.deallocate(attn_out)
        if trim is not None:
            kept = trim(h)
            ttnn.deallocate(h)
            if kept is None:
                return None
            h, decode = kept, True
        # ...and the post-attention one feeds only the fused SwiGLU's LoFi matmul: bfloat8_b, in L1
        # like the fused kinds' (the SwiGLU's output then lands in L1 too, where the down
        # projection reads it).
        hn = self.parts["norm_post"](
            h,
            dtype=None if decode else ttnn.bfloat8_b,
            memory_config=_norm_memory(h),
        )
        mlp_out = self.parts["mlp"](hn)
        ttnn.deallocate(hn)
        out = ttnn.add(h, mlp_out, memory_config=_resid_memory(h))
        ttnn.deallocate(h)
        ttnn.deallocate(mlp_out)
        return out

    def __repr__(self) -> str:
        return f"TextBlock(kind={self.kind!r}, index={self.index})"


class TextStack:
    """embed -> rope -> N blocks -> final RMSNorm, with a resident per-layer KV cache."""

    def __init__(self, device, token_embed, rotary, blocks, final_norm, hidden_size, kv_capacity, n_kv_heads=None):
        self.device = device
        self.n_kv_heads = None if n_kv_heads is None else int(n_kv_heads)
        self.token_embed = token_embed
        self.rotary = rotary
        self.blocks = blocks
        self.final_norm = final_norm
        self.hidden_size = int(hidden_size)
        self.n_layers = len(blocks)
        self.kv_capacity = int(kv_capacity)
        self.act_dtype = ttnn.float32
        self.filled = 0
        # A split (shared-prefix) prefill leaves the cache with a `gap` of dead slots between the
        # prefix and the tail; decode then writes position p at slot p + gap through this table.
        self._slot_gap = 0
        self._slot_mask = None
        self._pad_cols = None
        # A decode step's position-dependent inputs, each in ONE buffer the blocks read (`decode_inputs`), so a
        # captured `decode_body` replays at any position of its span. Keyed by name and spec, kept; `_step_sig` is
        # the latest step's buffer addresses.
        self._step_bufs = {}
        self._step_sig = ()
        # (layout, span) pairs an eager decode step has run: every program and constant they need exists.
        self._warm_steps = set()
        # The voice bank mixed-voice batches attend to (`stage_voices`): its layout, and its device k/v once built.
        self._bank = None
        # A single-voice split prefill's stashed prefix k/v, by prefix (`_keep_prefix`), least recently used first.
        self._prefixes = collections.OrderedDict()
        # Positions for the decode gather, staged ONCE at build: row p is `[p] * max_batch`, so a
        # step selects its own row with a `ttnn.slice` and the forward makes no host call at all.
        self.max_batch = int(common.DEFAULT_BATCH)
        self._decode_positions = ttnn.from_torch(
            torch.arange(self.kv_capacity, dtype=torch.int32)
            .reshape(self.kv_capacity, 1)
            .repeat(1, self.max_batch)
            .contiguous(),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
        )
        # THE DECODE ATTENTION MASK, staged once. Row `p` is 0 through column `p` and a large
        # negative after it: the KV cache is allocated to the full capacity and its tail is zeros,
        # and a zero key scores ZERO, which is an ordinary logit rather than a negligible one. The
        # table is built HERE, at construction, because building it per step would put a torch
        # call in the forward and a host write inside a captured trace. `[C, C]` float32 at C=128
        # is 64 KB, shared by reference across all 26 blocks.
        rows = torch.arange(self.kv_capacity).reshape(-1, 1)
        cols = torch.arange(self.kv_capacity).reshape(1, -1)
        self._decode_mask = ttnn.from_torch(
            torch.where(cols <= rows, 0.0, -1e9).to(torch.float32).contiguous(),
            dtype=ttnn.float32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
        )
        # THE IN-PLACE CACHE FILL, staged once. A `[B, n_kv, C, head_dim]` cache is a paged cache of
        # B blocks of C slots, so `paged_fill_cache` with page table row b = [b] and batch indices
        # 0..B-1 writes every row's prefill slots into the resident buffer in ONE op -- instead of
        # rebuilding all C slots around a zero tail each prefill. Built here: a host write inside a
        # captured prefill is not allowed. 16 int32 columns make each table row one 64 B page.
        self._fill_tables = (
            ttnn.from_torch(
                torch.arange(self.max_batch, dtype=torch.int32).reshape(-1, 1).repeat(1, 16).contiguous(),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
            ),
            ttnn.from_torch(
                torch.arange(self.max_batch, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
            ),
        )

    # ---- pieces ------------------------------------------------------------------------

    def embed(self, input_ids_tt):
        """`[B, S]` uint32 ROW_MAJOR -> `[B, 1, S, 3072]` float32."""
        table_out = self.token_embed(input_ids_tt)
        batch, seq = int(table_out.shape[0]), int(table_out.shape[-2])
        wide = ttnn.typecast(table_out, self.act_dtype)
        ttnn.deallocate(table_out)
        return ttnn.reshape(wide, [batch, 1, seq, self.hidden_size])

    def rope(self, position_ids_tt):
        """`[B, S]` uint32 ROW_MAJOR -> `(cos, sin)`, each `[B, 1, S, head_dim]`."""
        cos, sin = self.rotary(None, position_ids=position_ids_tt)
        return tuple(ttnn.reshape(t, [int(t.shape[0]), 1, int(t.shape[-2]), int(t.shape[-1])]) for t in (cos, sin))

    # ---- prefill -----------------------------------------------------------------------

    def stage_voice(self, audio_mask, voice_embedding, input_ids=None):
        """The speaker's voice as two PERSISTENT device constants, built ONCE, outside the forward.

        Voxtral TTS conditions on a speaker embedding carried in the prompt: a contiguous block of
        `[AUDIO]` placeholder ids whose EMBEDDINGS are replaced by that speaker's. This is input
        ENCODING -- the same category as tokenizing -- so it happens here, on the host, before the
        forward runs, and the forward then does the substitution with two device ops:

            voiced = embeds * keep + placed

        `keep` is 1 where the prompt keeps its token embedding and 0 under the placeholders;
        `placed` holds the voice rows under the placeholders and 0 elsewhere. Both are
        `[1, 1, S_pad, 3072]` float32 and broadcast over the batch, which is legal because every
        row carries the placeholder block at the same positions (`common.build_voice_prompt` lays it
        out right after `[BOS] [BEGIN_AUDIO]`). x*1+0 and x*0+v are exact, so this is bit-for-bit the
        reference's `inputs_embeds[mask] = voice`.
        """
        import torch

        if voice_embedding.shape[-1] != self.hidden_size:
            raise ValueError(
                f"voice embedding is {tuple(voice_embedding.shape)}; last dim must be the hidden "
                f"size {self.hidden_size}"
            )
        if not bool((audio_mask == audio_mask[:1]).all()):
            raise ValueError("every row must carry the [AUDIO] placeholders at the same positions")
        row = audio_mask[0]
        slots = int(row.sum())
        if slots != int(voice_embedding.shape[0]):
            raise ValueError(
                f"the prompt has {slots} [AUDIO] placeholders but the voice embedding has "
                f"{voice_embedding.shape[0]} rows"
            )
        seq = int(row.shape[0])
        padded = _tile_ceil(seq)
        keep = torch.ones(1, 1, padded, self.hidden_size, dtype=torch.float32)
        placed = torch.zeros(1, 1, padded, self.hidden_size, dtype=torch.float32)
        where = torch.zeros(padded, dtype=torch.bool)
        where[:seq] = row
        keep[0, 0, where] = 0.0
        placed[0, 0, where] = voice_embedding.to(torch.float32)
        upload = dict(dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        staged = {
            "keep": ttnn.from_torch(keep, **upload),
            "placed": ttnn.from_torch(placed, **upload),
            "seq": seq,
            "slots": slots,
        }
        staged.update(self._stage_prefix(input_ids, keep, placed))
        return staged

    def _stage_prefix(self, input_ids, keep, placed):
        """The SHARED PROMPT PREFIX, measured on the host ids, and everything its split prefill reads.

        Every row carries the same voice, so `[BOS] [BEGIN_AUDIO] [AUDIO]*N [NEXT_AUDIO_TEXT]` is the
        same ~150 tokens on all of them, and a causal stack computes the same hidden state at those
        positions for every row. `prefill_voiced` then runs row 0's first P = tile_ceil(t0) positions
        ONCE, at batch 1, and only the T-row TAIL -- positions [t0, R), exactly the positions the
        rows disagree on -- for every row, packed compact as one `[1, 1, B * T, dim]` sequence. For
        the package's 170-token prompt that is 20 rows per user instead of 192.

        The tail attends to the prefix's k/v through `mask`: prefix columns before t0 open, the
        prefix's own rows past t0 (row 0's tokens, not this row's) closed, the tail's columns causal.
        Every SDPA q chunk streams its head's whole k/v and mask rows, so the stubs' `_compact_sdpa_cfg`
        takes the widest q chunk that still covers half the grid (320 of the 640 rows) and 4-tile k chunks,
        and keeps the rotated q and the joined prefix+tail k/v it streams in L1 (the mask must stay in DRAM).
        The KV cache is the prefix k/v followed by the tail's, so position p >= t0 lives at slot
        p + gap (gap = P - t0); `slot_mask` is the decode table for that layout, row p opening
        [0, t0) and [P, p + gap]. Nothing is staged when the rows share nothing a split can use.
        """
        if input_ids is None or int(input_ids.shape[0]) < 2:
            return {}
        ids = input_ids
        tile = ttnn.TILE_SIZE
        batch = int(ids.shape[0])
        real = int(ids.shape[-1])
        start = int((ids == ids[:1]).all(dim=0).long().cumprod(0).sum())
        # The tail always holds the text body and what follows it, so rows that repeat one text
        # still split at the tuned shape instead of falling back to the whole-prompt prefill.
        body = (ids[0] == common._NEXT_AUDIO_TEXT_ID).nonzero().flatten()
        if body.numel():
            start = min(start, int(body[0]) + 1)
        tail = real - start
        tail_slots = _tile_ceil(tail)
        rows = _tile_ceil(start)
        if start < tile or tail < 1 or (batch * tail) % tile or rows + tail_slots > self.kv_capacity - 1:
            return {}
        gap = rows - start
        # The tail runs COMPACT: `[1, 1, batch * tail, dim]`, sample b's positions [t0, R) in rows
        # b * tail.., so no row pads its tail out to a tile and nothing recomputes shared positions.
        # Row (b, i) sees prefix columns before t0 and its own sample's tail columns up to i.
        sample = torch.arange(batch * tail) // tail
        step = torch.arange(batch * tail) % tail
        cols = torch.arange(rows + batch * tail).reshape(1, -1)
        own = (cols >= rows) & (((cols - rows) // tail) == sample.reshape(-1, 1))
        own = own & (((cols - rows) % tail) <= step.reshape(-1, 1))
        open_ = (cols < start) | own
        mask = torch.where(open_, 0.0, float("-inf")).reshape(1, 1, batch * tail, rows + batch * tail)
        cap = self.kv_capacity
        pos = torch.arange(cap).reshape(-1, 1)
        slot = torch.arange(cap).reshape(1, -1)
        slot_mask = torch.where((slot < start) | ((slot >= rows) & (slot <= pos + gap)), 0.0, -1e9)

        class _Rows:
            shape = (1, real, 1)

        cos, sin = (ttnn.to_torch(t).float().reshape(-1, int(t.shape[-1])) for t in self.rotary(_Rows()))
        # THE TAIL'S CACHE FILL, staged once. Viewed as `[B * n_kv * C/32, 1, 32, head_dim]` the
        # cache is a paged cache of one-tile-row blocks -- block (b * n_kv + h) * C/32 + j holds
        # sample b, head h, slots [32j, 32j + 32) -- so ONE `paged_fill_cache` sends every
        # (head, sample) tile row of the compact tail straight to its slots after the prefix: page
        # table row h * B + b = that block at j = P/32, batch indices 0..n_kv*B-1 (the stubs'
        # `_seed_split`). Head-major rows, the order the compact tail already has, so no permute.
        tail_fill = None
        if self.n_kv_heads and batch == self.max_batch:
            index = torch.arange(self.n_kv_heads * batch, dtype=torch.int32)
            block = ((index % batch) * self.n_kv_heads + index // batch) * (cap // tile) + rows // tile
            rm = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
            tail_fill = (
                ttnn.from_torch(block.reshape(-1, 1).repeat(1, 16).contiguous(), dtype=ttnn.int32, **rm),
                ttnn.from_torch(index, dtype=ttnn.uint32, **rm),
            )
        bf16 = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        fp32 = dict(dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)

        def _compact(t):
            return t[:, :, start:real].repeat(1, 1, batch, 1).contiguous()

        # What the prefix chain's stash is a function of: its first `start` ids and the rows the voice replaces.
        # Rows `start..rows` hold row 0's own text, which the tail, decode and (causally) the prefix never see.
        voiced = torch.cat([keep[0, 0, :start, :1], placed[0, 0, :start]], dim=-1).contiguous()
        key = (rows, start, tuple(int(i) for i in ids[0, :start]), hashlib.sha256(voiced.numpy().tobytes()).digest())
        return {
            "prefix": {
                "key": key,
                "real": real,
                "rows": rows,
                "start": start,
                "tail": tail,
                "tail_slots": tail_slots,
                "batch": batch,
                "gap": gap,
                "tail_fill": tail_fill,
                "keep_head": ttnn.from_torch(keep[:, :, :rows].contiguous(), **fp32),
                "placed_head": ttnn.from_torch(placed[:, :, :rows].contiguous(), **fp32),
                "keep_tail": ttnn.from_torch(_compact(keep), **fp32),
                "placed_tail": ttnn.from_torch(_compact(placed), **fp32),
                # The fused RoPE re-reads these for every head's tile rows (32x for q), so they sit
                # in L1 like the prefix's tables (~160 KB each) [cpp decode scores all; cpp P@V; k/v and grouped q read in place]. Both chains' q and k are sliced
                # straight into the RoPE's height-sharded layout. (The stubs' `_merge_heads` merges
                # the short prefix's heads straight into o_proj's width-sharded K blocks, the tail's
                # one head per core.)
                "rope_tail": tuple(
                    ttnn.from_torch(
                        t[start:real].repeat(batch, 1).reshape(1, 1, batch * tail, -1).to(torch.bfloat16).contiguous(),
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                        **bf16,
                    )
                    for t in (cos, sin)
                ),
                # The host copy a padded batch closes its pad columns in (`_split_pad_masks`).
                "mask_host": mask,
                # SDPA re-reads the whole mask for every one of the 32 heads; only 0 and -inf are in
                # it, which bfloat4_b holds exactly, at 576 B a tile instead of 2048.
                "mask": ttnn.from_torch(
                    mask.to(torch.bfloat16).contiguous(),
                    dtype=ttnn.bfloat4_b,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.device,
                ),
                # Its rows for each sample's last tail position: the last block's attention runs on
                # those rows alone when only they are read (see `_last_tail_rows`).
                "mask_last": ttnn.from_torch(
                    mask[:, :, tail - 1 :: tail].to(torch.bfloat16).contiguous(),
                    dtype=ttnn.bfloat4_b,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.device,
                ),
                "slot_mask": ttnn.from_torch(
                    slot_mask.to(torch.float32).contiguous(),
                    dtype=ttnn.float32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device,
                ),
            }
        }

    def stage_voices(self, input_ids, row_voices, bank):
        """A batch whose rows carry DIFFERENT voices, staged as persistent device constants.

        `bank` maps EVERY voice a mixed batch may carry to its `[N, 3072]` rows: the voice bank. A
        causal stack computes a voice's prefix `[BOS] [BEGIN_AUDIO] [AUDIO]*N [NEXT_AUDIO_TEXT]` the
        same whatever follows it, so the first mixed batch runs each bank voice's prefix ONCE, at
        batch 1, and keeps its k/v on the device (`_bank_on_device`); every mixed batch then runs only
        its rows' compact tail, against the whole bank back to back: row b's mask opens its own
        voice's prefix columns only. The bank pins each voice to fixed positions -- `input_ids [B, S]`
        has every row FRONT-padded so its text starts right after the longest bank voice's prefix
        (`common.build_mixed_voice_prompt`) -- so every mix of voices runs the same shapes and
        compiles nothing new, and decode keeps one shared position. Each row's cache gets its own
        voice's prefix in its first slots; no prefix is shared by every row, so decode reads each
        row's own copy.
        """
        import torch

        ids = input_ids
        batch, real = (int(s) for s in ids.shape)
        tile = ttnn.TILE_SIZE
        if len(row_voices) != batch:
            raise ValueError(f"{len(row_voices)} row voices for a batch of {batch}")
        if batch != self.max_batch:
            raise ValueError(f"a mixed-voice batch runs at the batch tile {self.max_batch}, not {batch}")
        layout = self._bank_layout(bank)
        start, joined = layout["start"], layout["joined"]
        row_voice, row_first, row_own = [], [], []
        for b, name in enumerate(row_voices):
            v = layout["voices"].get(name)
            if v is None:
                raise ValueError(f"voice {name!r} is not in the voice bank")
            first, own = v["first"], v["own"]
            if layout["bos"] is None:
                layout["bos"] = int(ids[b, first])
            want = torch.tensor(
                [layout["bos"], common._BEGIN_AUDIO_ID] + [common._AUDIO_ID] * v["n"] + [common._NEXT_AUDIO_TEXT_ID],
                dtype=ids.dtype,
            )
            if not bool((ids[b, first:start] == want).all()):
                raise ValueError(
                    f"row {b} ({name!r}) does not carry [BOS] [BEGIN_AUDIO] [AUDIO]*{v['n']} [NEXT_AUDIO_TEXT] "
                    f"ending at column {start}: front-pad it to the voice bank's layout"
                )
            row_voice.append(v["index"])
            row_first.append(first)
            row_own.append(own)
        tail = real - start
        tail_slots = _tile_ceil(tail)
        rows = _tile_ceil(start)
        if tail < 1 or (batch * tail) % tile or rows + tail_slots > self.kv_capacity - 1:
            raise ValueError(f"a {real}-token mixed-voice prompt does not fit the compact tail / KV capacity")
        gap = rows - start

        class _Rows:
            shape = (1, real, 1)

        cos, sin = (ttnn.to_torch(t).float().reshape(-1, int(t.shape[-1])) for t in self.rotary(_Rows()))
        bf16 = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        rm = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
        # Row b's voice is bank columns [lo, hi); its cache slot j holds that voice's prefix position j,
        # so slots [own, P) are not its prompt.
        by_index = {v["index"]: v for v in layout["voices"].values()}
        lo = torch.tensor([by_index[i]["offset"] for i in row_voice])
        hi = lo + torch.tensor(row_own)
        padcol = torch.zeros(batch, int(self.kv_capacity), dtype=torch.float32)
        for b, own in enumerate(row_own):
            padcol[b, own:rows] = -1e9
        # The bank row each (row, kv head, cache slot < P) is filled from: the bank viewed as
        # `[n_kv * joined, D]`, so (b, h) gathers head h's rows from its voice's offset on. Slots past
        # the voice's own prefix take whatever follows it; `padcol` closes them.
        slot = torch.arange(rows).reshape(1, 1, -1)
        head = torch.arange(self.n_kv_heads).reshape(1, -1, 1)
        bank_index = head * joined + torch.clamp(lo.reshape(-1, 1, 1) + slot, max=joined - 1)
        sample = torch.arange(batch * tail) // tail
        step = torch.arange(batch * tail) % tail
        cols = torch.arange(joined + batch * tail).reshape(1, -1)
        own_tail = (cols >= joined) & (((cols - joined) // tail) == sample.reshape(-1, 1))
        own_tail = own_tail & (((cols - joined) % tail) <= step.reshape(-1, 1))
        voice_cols = (cols >= lo[sample].reshape(-1, 1)) & (cols < hi[sample].reshape(-1, 1))
        mask = torch.where(voice_cols | own_tail, 0.0, float("-inf")).reshape(1, 1, batch * tail, joined + batch * tail)
        cap = self.kv_capacity
        pos = torch.arange(cap).reshape(-1, 1)
        slot = torch.arange(cap).reshape(1, -1)
        slot_mask = torch.where((slot < start) | ((slot >= rows) & (slot <= pos + gap)), 0.0, -1e9)
        index = torch.arange(self.n_kv_heads * batch, dtype=torch.int32)
        block = ((index % batch) * self.n_kv_heads + index // batch) * (cap // tile) + rows // tile
        bf4 = dict(dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=self.device)
        return {
            "seq": real,
            "multi": {
                "real": real,
                "rows": rows,
                "start": start,
                "tail": tail,
                "tail_slots": tail_slots,
                "batch": batch,
                "gap": gap,
                "joined": joined,
                "bank": layout["key"],
                "row_voice": row_voice,
                "row_first": row_first,
                "row_own": row_own,
                "bank_index": ttnn.from_torch(
                    bank_index.reshape(batch * self.n_kv_heads, rows).to(torch.int32).contiguous(),
                    dtype=ttnn.uint32,
                    **rm,
                ),
                "tail_fill": (
                    ttnn.from_torch(block.reshape(-1, 1).repeat(1, 16).contiguous(), dtype=ttnn.int32, **rm),
                    ttnn.from_torch(index, dtype=ttnn.uint32, **rm),
                ),
                "rope_tail": tuple(
                    ttnn.from_torch(
                        t[start:real].repeat(batch, 1).reshape(1, 1, batch * tail, -1).to(torch.bfloat16).contiguous(),
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                        **bf16,
                    )
                    for t in (cos, sin)
                ),
                "mask_host": mask,
                "padcol_host": padcol,
                "mask": ttnn.from_torch(mask.to(torch.bfloat16).contiguous(), **bf4),
                "mask_last": ttnn.from_torch(mask[:, :, tail - 1 :: tail].to(torch.bfloat16).contiguous(), **bf4),
                "pad_cols": ttnn.from_torch(padcol, dtype=ttnn.float32, **rm),
                "slot_mask": ttnn.from_torch(slot_mask.to(torch.float32).contiguous(), dtype=ttnn.float32, **rm),
            },
        }

    def _bank_layout(self, bank):
        """The voice bank's host layout: each voice's prefix is `own = N + 3` positions ending where the
        longest voice's does (`start`), run over `span = tile_ceil(own)` rows, its k/v at bank rows
        `[offset, offset + span)`. A bank of other voices replaces the one built."""
        key = tuple((name, int(emb.shape[0])) for name, emb in bank.items())
        if self._bank is not None and self._bank["key"] == key:
            return self._bank
        for name, emb in bank.items():
            if emb.dim() != 2 or int(emb.shape[-1]) != self.hidden_size:
                raise ValueError(f"voice {name!r} embedding is {tuple(emb.shape)}; want [N, {self.hidden_size}]")
        self._free_bank()
        start = max(n for _, n in key) + 3
        voices, offset = {}, 0
        for name, n in key:
            own = n + 3
            voices[name] = {
                "index": len(voices),
                "n": n,
                "own": own,
                "first": start - own,
                "span": _tile_ceil(own),
                "offset": offset,
            }
            offset += voices[name]["span"]
        self._bank = {
            "key": key,
            "voices": voices,
            "start": start,
            "joined": offset,
            "bos": None,
            "embeddings": dict(bank),
            "device": None,
        }
        return self._bank

    def _bank_on_device(self, bank):
        """Every bank voice's prefix through the stack ONCE, at batch 1 at its fixed positions; per layer
        the k/v of all voices back to back (the mixed tail's SDPA reads it whole) and the same as rows
        (what each row's cache prefix is gathered from), plus each voice's final hidden state. ~0.7 GB
        of DRAM for the 20 presets."""
        if bank["device"] is not None:
            return bank["device"]
        import torch

        hidden = self.hidden_size
        tallest = max(v["first"] + v["span"] for v in bank["voices"].values())

        class _Rows:
            shape = (1, tallest, 1)

        cos, sin = (ttnn.to_torch(t).float().reshape(-1, int(t.shape[-1])) for t in self.rotary(_Rows()))
        fp32 = dict(dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        rm = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
        parts = {id(block): [] for block in self.blocks}

        def collect(block):
            _stash_in_dram(block)
            parts[id(block)].append(block.kv.pop("prefix_kv"))

        heads = []
        for block in self.blocks:
            block.kv["prefix_phase"] = "stash"
        try:
            for name, v in bank["voices"].items():
                span, own, first = v["span"], v["own"], v["first"]
                ids = torch.zeros(1, span, dtype=torch.int32)
                ids[0, :own] = torch.tensor(
                    [bank["bos"], common._BEGIN_AUDIO_ID] + [common._AUDIO_ID] * v["n"] + [common._NEXT_AUDIO_TEXT_ID]
                )
                keep = torch.ones(1, 1, span, hidden, dtype=torch.float32)
                placed = torch.zeros(1, 1, span, hidden, dtype=torch.float32)
                keep[0, 0, 2 : own - 1] = 0.0
                placed[0, 0, 2 : own - 1] = bank["embeddings"][name].to(torch.float32)
                staged = [
                    ttnn.from_torch(ids, dtype=ttnn.uint32, **rm),
                    ttnn.from_torch(keep, **fp32),
                    ttnn.from_torch(placed, **fp32),
                ]
                rope = tuple(
                    ttnn.from_torch(
                        t[first : first + span].reshape(1, 1, span, -1).to(torch.bfloat16).contiguous(),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.device,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                    )
                    for t in (cos, sin)
                )
                pre_in = self._voiced(*staged)
                try:
                    out = self._run_chain(pre_in, rope, after=collect)
                finally:
                    for t in (pre_in, *staged, *rope):
                        ttnn.deallocate(t)
                rows_major = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
                ttnn.deallocate(out)
                own_rows = ttnn.slice(rows_major, [0, 0, 0, 0], [1, 1, own, hidden])
                heads.append(ttnn.clone(own_rows, memory_config=ttnn.DRAM_MEMORY_CONFIG))
                ttnn.deallocate(rows_major)
        finally:
            for block in self.blocks:
                block.kv.pop("prefix_phase", None)
                block.kv.pop("prefix_kv", None)
        dram = ttnn.DRAM_MEMORY_CONFIG
        device = {"k": [], "v": [], "k_rows": [], "v_rows": [], "heads": heads}
        for block in self.blocks:
            stash = parts[id(block)]
            for i, key in ((0, "k"), (1, "v")):
                own = [p[i] for p in stash]
                joined = ttnn.concat(own, dim=2, memory_config=dram)
                for t in own:
                    ttnn.deallocate(t)
                device[key].append(joined)
                # The same k/v as `[n_kv * J, D]` rows, head-major: the table each row's cache prefix
                # is gathered out of (`_fill_prefix_groups`).
                n_kv, n_rows, width = (int(joined.shape[d]) for d in (1, 2, 3))
                device[key + "_rows"].append(
                    ttnn.reshape(
                        ttnn.to_layout(joined, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram), [n_kv * n_rows, width]
                    )
                )
        bank["device"] = device
        return device

    def _free_bank(self):
        bank, self._bank = self._bank, None
        device = (bank or {}).get("device") or {}
        for key in ("k", "v", "k_rows", "v_rows", "heads"):
            for t in device.get(key, ()):
                ttnn.deallocate(t)

    def prefill_voiced(
        self,
        input_ids_tt,
        voice,
        position_ids_tt=None,
        real_len=None,
        need_hidden=True,
        pad_mask=None,
        keep_prefix=True,
    ):
        """Prefill with the speaker's voice substituted into the prompt's `[AUDIO]` rows, ON DEVICE.

        Substitution, not concatenation: the ids and therefore the positions and the causal mask
        are the prompt's own, and only the rows under the placeholders change. `voice` is what
        `stage_voice` returned; the forward reads only those resident buffers.
        `real_len` is the real prompt length when the caller already
        padded the ids (a trace pinned at a fixed capacity); it keeps `last` on the real prompt.
        `keep_prefix=False` runs a split prefill's prefix chain even when an earlier call kept its
        stash: a captured prefill must run the same ops whatever earlier calls kept.
        """
        seq = int(input_ids_tt.shape[-1])
        if seq != int(voice["seq"]):
            raise ValueError(f"prompt length {seq} != the staged voice layout's {voice['seq']}")
        real_len = seq if real_len is None else int(real_len)
        multi = voice.get("multi")
        if multi is not None:
            if position_ids_tt is not None or real_len != multi["real"]:
                raise ValueError("a mixed-voice batch prefills its own staged prompt, at its own positions")
            return self._prefill_multi(input_ids_tt, multi, need_hidden, pad_mask=pad_mask)
        split = voice.get("prefix")
        if split is not None and position_ids_tt is None and split["real"] == real_len:
            return self._prefill_split(input_ids_tt, split, need_hidden, pad_mask=pad_mask, keep_prefix=keep_prefix)
        padded = _tile_ceil(seq)
        if padded != seq:
            # The same tile-aligned tail `prefill` adds: causal attention hides it and `real_len`
            # keeps `last` and the first decode write on the real prompt.
            input_ids_tt = ttnn.pad(input_ids_tt, [(0, 0), (0, padded - seq)], value=0)
        embeds = self.embed(input_ids_tt)
        kept = ttnn.multiply(embeds, voice["keep"])
        ttnn.deallocate(embeds)
        voiced = ttnn.add(kept, voice["placed"])
        ttnn.deallocate(kept)
        try:
            return self.prefill_embeds(voiced, position_ids_tt=position_ids_tt, real_len=real_len, pad_mask=pad_mask)
        finally:
            ttnn.deallocate(voiced)

    def prefill(self, input_ids_tt, position_ids_tt=None):
        """ids -> `(hidden [B, 1, S, 3072], last_hidden [B, 3072])`. Seeds the KV cache.

        A REAL PROMPT IS NOT A TILE MULTIPLE. This model's prompt is `[bos] + text +
        [BEGIN_AUDIO]`, which for the package's own 32-token texts is 33 -- and the KV cache
        appends on the sequence axis, so it needs a tile-aligned prefill. The zero tail is added
        HERE, to the ids, where the tensor is ROW_MAJOR and the pad is a plain row extension
        rather than a concat across a tile boundary at row 33.

        The tail is invisible to the answer on both sides of the cache: prefill attention is
        `is_causal=True`, so no real position can see a later padded one, and decode reads
        `[0, position]` off `cur_pos` starting at `real_len`, so the slots the tail filled are
        either overwritten by the first decode step or never read.
        """
        batch, real_len = int(input_ids_tt.shape[0]), int(input_ids_tt.shape[-1])
        padded = _tile_ceil(real_len)
        if padded != real_len:
            tail = padded - real_len
            input_ids_tt = ttnn.pad(input_ids_tt, [(0, 0), (0, tail)], value=0)
            if position_ids_tt is not None:
                # The tail's positions are never read, so any in-range value does; 0 avoids
                # running the rotary table past the capacity it was staged for.
                position_ids_tt = ttnn.pad(position_ids_tt, [(0, 0), (0, tail)], value=0)
        embeds = self.embed(input_ids_tt)
        try:
            return self.prefill_embeds(embeds, position_ids_tt=position_ids_tt, real_len=real_len)
        finally:
            ttnn.deallocate(embeds)

    def prefill_embeds(self, embeds, position_ids_tt=None, real_len=None, pad_mask=None):
        """`[B, 1, S, 3072]` -> `(hidden [B, 1, real, 3072], last_hidden [B, 3072])`.

        The TTS decode feeds audio-token EMBEDDINGS rather than ids, so the embedding table is not
        always the front of this stack; both entry points run the identical block chain.

        `real_len` is the prompt length BEFORE `prefill` padded it to a tile multiple; `S` here is
        the padded length. It drives three things that must follow the real prompt and not the
        pad: which row is `last`, where the first decode step writes, and how much hidden state
        comes back. `None` means the caller's sequence is already its own real length.
        """
        batch, seq = int(embeds.shape[0]), int(embeds.shape[-2])
        real = seq if real_len is None else int(real_len)
        if not 0 < real <= seq:
            raise ValueError(f"real_len {real} must lie in [1, {seq}]")
        if batch > self.max_batch:
            raise ValueError(f"batch {batch} exceeds the staged decode-position width {self.max_batch}")
        self._arm_cache(batch, seq)
        # The rope pair is NOT deallocated by hand: the stub's default branch returns a
        # `ttnn.slice` of its own build-time table, and freeing a view of that would take the
        # table with it.
        rope = self._prefill_rope(embeds, position_ids_tt)
        # RAGGED BATCH: a `pad_mask [B, seq]` (True on padded KEY columns) turns the plain causal
        # prefill into an explicit additive [B, 1, seq, seq] mask -- causal folded in, plus every
        # row's pad columns closed -- so a padded token is never attended even though the body it
        # pads sits mid-prompt. The per-row pad columns are kept for decode too. With no pad_mask
        # this is the untouched is_causal prefill (check_mask_equiv.py: is_causal == additive PCC 1.0).
        self._pad_cols = None
        prefill_mask = None
        if pad_mask is not None:
            pm = pad_mask.to(torch.bool)
            if int(pm.shape[0]) != batch:
                raise ValueError(f"pad_mask batch {int(pm.shape[0])} != {batch}")
            if int(pm.shape[1]) < seq:
                pm = torch.cat([pm, torch.ones(batch, seq - int(pm.shape[1]), dtype=torch.bool)], dim=1)
            elif int(pm.shape[1]) > seq:
                pm = pm[:, :seq]
            add = torch.zeros(batch, 1, seq, seq, dtype=torch.float32)
            add.masked_fill_(torch.ones(seq, seq, dtype=torch.bool).triu(1).reshape(1, 1, seq, seq), float("-inf"))
            add.masked_fill_(pm.reshape(batch, 1, 1, seq), float("-inf"))
            prefill_mask = ttnn.from_torch(add, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
            cap = int(self.kv_capacity)
            padcol = torch.zeros(batch, cap, dtype=torch.float32)
            w = min(seq, cap)
            padcol[:, :w].masked_fill_(pm[:, :w], -1e9)
            self._pad_cols = ttnn.from_torch(
                padcol, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device
            )
            for block in self.blocks:
                block.kv["prefill_mask"] = prefill_mask
        try:
            out = self._run_chain(embeds, rope)
        finally:
            if prefill_mask is not None:
                for block in self.blocks:
                    block.kv.pop("prefill_mask", None)
                ttnn.deallocate(prefill_mask)
        self._slot_gap = 0
        self._slot_mask = None
        # The REAL length, so the first decode step writes slot `real` and flash-decode's
        # `[0, real]` window covers the prompt and nothing the pad wrote.
        self.filled = real
        last = self._last_row(out, real)
        if real != seq:
            # NOT deallocated: `ttnn.slice` hands back a metadata VIEW whenever it can, and
            # `last` was just sliced out of this same buffer -- freeing it here would take
            # `last` with it.
            out = ttnn.slice(out, [0, 0, 0, 0], [batch, 1, real, self.hidden_size])
        return out, last

    def _run_chain(self, embeds, rope, trim=None, after=None):
        """Every block over `embeds`, then the final norm. `embeds` itself is never freed.

        `trim` goes to the LAST block only (see `TextBlock.__call__`): its FFN and the final norm run
        on the rows `trim` keeps, and a `trim` that keeps none returns None without either.
        `after(block)` runs once each block has returned."""
        hidden = embeds
        last = len(self.blocks) - 1
        try:
            for i, block in enumerate(self.blocks):
                nxt = block(hidden, position_embeddings=rope, decode=False, trim=trim if i == last else None)
                if hidden is not embeds:
                    ttnn.deallocate(hidden)
                hidden = nxt
                if after is not None:
                    after(block)
            return None if hidden is None else self.final_norm(hidden)
        finally:
            if hidden is not None and hidden is not embeds:
                ttnn.deallocate(hidden)

    def _last_row(self, out, real):
        """Row `real - 1` of every sample as `[B, H]`, via the tile-aligned 32-row block holding it:
        slicing one row straight out of the whole tiled `[B, 1, S, H]` untilizes all of it."""
        batch = int(out.shape[0])
        top = (real - 1) // ttnn.TILE_SIZE * ttnn.TILE_SIZE
        block = ttnn.slice(out, [0, 0, top, 0], [batch, 1, top + ttnn.TILE_SIZE, self.hidden_size])
        return ttnn.reshape(
            ttnn.slice(block, [0, 0, real - 1 - top, 0], [batch, 1, real - top, self.hidden_size]),
            [batch, self.hidden_size],
        )

    def _last_tail_rows(self, batch, tail, mask_last=None):
        """A `trim` for the compact tail `[1, 1, batch * tail, H]` (sample-major): each sample's last
        row, as `[1, 1, batch, H]`. The rows are `tail` apart and off-tile, so they are picked ROW_MAJOR.

        It also tells the last block WHICH rows it keeps (`every`: the last of each `tail` rows) and
        hands over `mask_last`, those rows of the tail's SDPA mask, so the fused stubs run that
        block's attention on the kept rows only."""
        hidden = self.hidden_size

        def trim(h):
            rm = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT)
            per_sample = ttnn.reshape(rm, [batch, 1, tail, hidden])
            rows = ttnn.slice(per_sample, [0, 0, tail - 1, 0], [batch, 1, tail, hidden])
            ttnn.deallocate(rm)
            return ttnn.to_layout(ttnn.reshape(rows, [1, 1, batch, hidden]), ttnn.TILE_LAYOUT)

        trim.every = tail
        trim.mask = mask_last
        return trim

    def _voiced(self, ids, keep, placed):
        embeds = self.embed(ids)
        kept = ttnn.multiply(embeds, keep)
        ttnn.deallocate(embeds)
        voiced = ttnn.add(kept, placed)
        ttnn.deallocate(kept)
        return voiced

    def _split_pad_masks(self, split, pad_mask, batch):
        """The split prefill's masks with every row's pad columns closed, and decode's pad columns.

        A pad is always in the tail: rows that shared a pad column would be identical up to the
        suffix, and identical rows stage no split. Tail position i of sample b is compact column
        `rows + b * tail + i` of the prefill mask and KV slot `start + i + gap` in decode.
        """
        rows, start, tail, real = split["rows"], split["start"], split["tail"], split["real"]
        pm = pad_mask.to(torch.bool)[:, :real]
        if int(pm.shape[0]) != batch or bool(pm[:, :start].any()):
            raise ValueError(f"pad_mask {tuple(pm.shape)} does not fit the staged split (batch {batch}, start {start})")
        mask = split["mask_host"].clone()
        mask[..., rows + torch.nonzero(pm[:, start:].reshape(-1)).flatten()] = float("-inf")
        bf4 = dict(dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=self.device)
        prefix_mask = ttnn.from_torch(mask.to(torch.bfloat16).contiguous(), **bf4)
        mask_last = ttnn.from_torch(mask[:, :, tail - 1 :: tail].to(torch.bfloat16).contiguous(), **bf4)
        padcol = torch.zeros(batch, int(self.kv_capacity), dtype=torch.float32)
        padcol[:, start + split["gap"] : real + split["gap"]].masked_fill_(pm[:, start:], -1e9)
        pad_cols = ttnn.from_torch(padcol, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
        return prefix_mask, mask_last, pad_cols

    def _split_ids(self, input_ids_tt, split):
        """A split prefill's ids: row 0's first P (the prefix), then every row's tail from t0, packed."""
        rows, start, tail, real = split["rows"], split["start"], split["tail"], split["real"]
        head_ids = ttnn.slice(input_ids_tt, [0, 0], [1, min(rows, real)])
        if rows > real:
            # A short voice's prefix tile-rounds past the prompt's end. Its rows from `start` on are
            # closed to the tail, to decode and (causally) to the prefix itself, so any id fills them.
            head_ids = ttnn.pad(head_ids, [(0, 0), (0, rows - real)], value=0)
        batch = int(input_ids_tt.shape[0])
        return head_ids, ttnn.reshape(ttnn.slice(input_ids_tt, [0, start], [batch, real]), [1, batch * tail])

    def warm_voice_ids(self, input_ids_tt, voice):
        """Run only `_split_ids` for a staged voice: the one part of its prefill whose kernels follow the
        voice's exact prefix length (t0's alignment and the prefix pad), not its tile-rounded layout."""
        split = voice.get("prefix")
        if split is not None:
            self._split_ids(input_ids_tt, split)

    def _keep_prefix(self, key):
        """Every block's stashed prefix k/v moved to DRAM and kept under `key`, each with the memory config the
        tail reads it in: `[(k, v)]` of `(tensor, memory_config)`. The least recently used past PREFIX_KEEP go."""
        held = []
        for block in self.blocks:
            kept = []
            for t in block.kv.pop("prefix_kv"):
                if t is None:
                    kept.append(None)
                    continue
                kept.append((_moved(t, ttnn.DRAM_MEMORY_CONFIG), t.memory_config()))
                ttnn.deallocate(t)
            held.append(tuple(kept))
        self._prefixes[key] = held
        while len(self._prefixes) > PREFIX_KEEP:
            for kept in self._prefixes.popitem(last=False)[1]:
                for item in kept:
                    if item is not None:
                        ttnn.deallocate(item[0])
        return held

    def _prefill_split(self, input_ids_tt, split, need_hidden, pad_mask=None, keep_prefix=True):
        """The voiced prefill with the shared prefix run ONCE -- see `_stage_prefix` for the layout.

        Every attention layer is called twice: "stash" (row 0's P prefix rows at batch 1) keeps its
        post-RoPE k/v, and "extend" (the T tail rows at the full batch) puts that k/v in front of
        its own for every row and seeds the cache with the P + T slots. A `pad_mask` with pads in it
        closes them for the tail's prefill and for every decode step (`_split_pad_masks`).
        """
        batch = int(input_ids_tt.shape[0])
        rows, start, tail, real = split["rows"], split["start"], split["tail"], split["real"]
        if batch > self.max_batch:
            raise ValueError(f"batch {batch} exceeds the staged decode-position width {self.max_batch}")
        if batch != split["batch"]:
            raise ValueError(f"batch {batch} != the staged compact tail's {split['batch']}")
        self._arm_cache(batch, rows + split["tail_slots"])
        prefix_mask, mask_last, self._pad_cols = split["mask"], split.get("mask_last"), None
        padded = pad_mask is not None and bool(pad_mask.any())
        if padded:
            prefix_mask, mask_last, self._pad_cols = self._split_pad_masks(split, pad_mask, batch)
        # The prefix chain's linears are SHORT (5 tile rows): the stubs' `_lin` gives them a 1D
        # in0-multicast config with 16-tile K blocks (`_short_cfg`) at their own HiFi4 + float32
        # DEST, where ttnn's default streamed K two tiles at a time (the wide gate/up keeps it).
        # Both chains split their fused qkv head-parallel over the whole grid (`_split_heads`), q and k into L1.
        # Every norm's row mean of squares is a square (into L1) + mean reduce, at both heights.
        # Both chains' SDPA outputs land in L1 for the head merge, whose output lands in L1 for o_proj;
        # the tail's rotated k and its v land in L1 for the joined SDPA k/v and the cache seed.
        # The input norm's output, the fused qkv and its 48-head split all sit in L1 too.
        # So do o_proj's and the down projection's outputs, read once by their residual adds.
        # The tail's q and k are height-sharded over 80 cores for their fused RoPE (stubs' `_rope_rows_sharded`).
        # A decode step's norms take the FPU reduce path for their row mean (stubs' `_sq_mean`).
        # The prefix's down projection reads its activation width-sharded in its K blocks (stubs' `_down_short`).
        head_ids, tail_ids = self._split_ids(input_ids_tt, split)
        # THE PREFIX RUNS ONCE PER VOICE, not once per call: with no hidden state asked for, its chain is
        # read only for the k/v each block stashes, and those are kept (`_keep_prefix`) for every later
        # call with this same prefix. Every call's tail reads a copy of the kept stash.
        key = split.get("key") if keep_prefix and PREFIX_KEEP > 0 and not need_hidden else None
        stashed = self._prefixes.get(key) if key is not None else None
        pre_in = None if stashed is not None else self._voiced(head_ids, split["keep_head"], split["placed_head"])
        tail_in = self._voiced(tail_ids, split["keep_tail"], split["placed_tail"])
        for block in self.blocks:
            block.kv["prefix_phase"] = "stash"
        # With no hidden state asked for, the prefix's last block is read only for its k/v (its
        # attention stashes them), and the tail's only for each sample's last row.
        pre_trim = None if need_hidden else _keep_none
        tail_trim = None if need_hidden else self._last_tail_rows(batch, tail, mask_last)
        pre_after = _stash_in_dram if rows > L1_STASH_ROWS else None
        pre_out = None
        try:
            if stashed is None:
                pre_out = self._run_chain(pre_in, self._prefill_rope(pre_in, None), trim=pre_trim, after=pre_after)
                if key is not None:
                    stashed = self._keep_prefix(key)
            else:
                self._prefixes.move_to_end(key)
            if key is not None:
                for block, held in zip(self.blocks, stashed):
                    block.kv["prefix_kv"] = tuple(None if item is None else _moved(*item) for item in held)
            for block in self.blocks:
                block.kv["prefix_phase"] = "extend"
                block.kv["prefix_mask"] = prefix_mask
                block.kv["prefix_compact"] = (batch, tail, split["tail_slots"])
                block.kv["tail_fill"] = split["tail_fill"]
            tail_out = self._run_chain(tail_in, split["rope_tail"], trim=tail_trim)
        finally:
            for block in self.blocks:
                block.kv.pop("prefix_phase", None)
                block.kv.pop("prefix_mask", None)
                block.kv.pop("prefix_kv", None)
                block.kv.pop("prefix_compact", None)
                block.kv.pop("tail_fill", None)
                block.kv["slot_offset"] = split["gap"]
            if pre_in is not None:
                ttnn.deallocate(pre_in)
            ttnn.deallocate(tail_in)
            if padded:
                ttnn.deallocate(prefix_mask)
                ttnn.deallocate(mask_last)
        self.filled = real
        self._slot_gap = split["gap"]
        self._slot_mask = split["slot_mask"]
        if not need_hidden:
            return None, ttnn.reshape(tail_out, [batch, self.hidden_size])
        # Compact rows back to `[B, 1, tail, H]`, sample-major, for `last` and the hidden state.
        per_sample = ttnn.reshape(ttnn.to_layout(tail_out, ttnn.ROW_MAJOR_LAYOUT), [batch, 1, tail, self.hidden_size])
        ttnn.deallocate(tail_out)
        last = ttnn.to_layout(
            ttnn.reshape(
                ttnn.slice(per_sample, [0, 0, tail - 1, 0], [batch, 1, tail, self.hidden_size]),
                [batch, self.hidden_size],
            ),
            ttnn.TILE_LAYOUT,
        )
        if not need_hidden:
            ttnn.deallocate(pre_out)
            return None, last
        # The whole prompt's hidden state, positions [0, R): row 0's first t0 prefix rows for every
        # sample, then each sample's own tail. The seam is off-tile, so it is joined ROW_MAJOR.
        head = ttnn.slice(ttnn.to_layout(pre_out, ttnn.ROW_MAJOR_LAYOUT), [0, 0, 0, 0], [1, 1, start, self.hidden_size])
        ttnn.deallocate(pre_out)
        out = ttnn.concat([ttnn.repeat(head, ttnn.Shape([batch, 1, 1, 1])), per_sample], dim=2)
        return ttnn.to_layout(out, ttnn.TILE_LAYOUT), last

    def _multi_pad_masks(self, multi, pad_mask, batch):
        """`_split_pad_masks` for a mixed-voice batch: the staged masks unless a row pads its text,
        in which case those tail columns are closed too. Front pads are the voices' own business."""
        joined, start, tail, real, gap = (multi[k] for k in ("joined", "start", "tail", "real", "gap"))
        if pad_mask is None:
            return multi["mask"], multi["mask_last"], multi["pad_cols"], False
        pm = pad_mask.to(torch.bool)[:, :real]
        if int(pm.shape[0]) != batch:
            raise ValueError(f"pad_mask batch {int(pm.shape[0])} != {batch}")
        for b, (first, own) in enumerate(zip(multi["row_first"], multi["row_own"])):
            if bool(pm[b, first : first + own].any()):
                raise ValueError(f"row {b}: pad_mask pads its voice prefix")
        text = pm[:, start:]
        if not bool(text.any()):
            return multi["mask"], multi["mask_last"], multi["pad_cols"], False
        mask = multi["mask_host"].clone()
        mask[..., joined + torch.nonzero(text.reshape(-1)).flatten()] = float("-inf")
        bf4 = dict(dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=self.device)
        prefix_mask = ttnn.from_torch(mask.to(torch.bfloat16).contiguous(), **bf4)
        mask_last = ttnn.from_torch(mask[:, :, tail - 1 :: tail].to(torch.bfloat16).contiguous(), **bf4)
        padcol = multi["padcol_host"].clone()
        padcol[:, start + gap : real + gap].masked_fill_(text, -1e9)
        pad_cols = ttnn.from_torch(padcol, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
        return prefix_mask, mask_last, pad_cols, True

    def _prefill_multi(self, input_ids_tt, multi, need_hidden, pad_mask=None):
        """`_prefill_split` for rows of different voices -- see `stage_voices`. No prefix runs: every
        layer's tail attention reads the voice bank's k/v whole, and each row's cache is filled with its
        own voice's (the stubs' `_fill_prefix_groups`)."""
        batch = int(input_ids_tt.shape[0])
        rows, start, tail, real = multi["rows"], multi["start"], multi["tail"], multi["real"]
        if batch != multi["batch"]:
            raise ValueError(f"batch {batch} != the staged mixed-voice batch's {multi['batch']}")
        bank = self._bank
        if bank is None or bank["key"] != multi["bank"]:
            raise ValueError("the batch was staged against another voice bank: stage it again")
        self._arm_cache(batch, rows + multi["tail_slots"])
        bank_tt = self._bank_on_device(bank)
        prefix_mask, mask_last, pad_cols, rebuilt = self._multi_pad_masks(multi, pad_mask, batch)
        tail_in = None
        try:
            for i, block in enumerate(self.blocks):
                block.kv["prefix_kv"] = (bank_tt["k"][i], bank_tt["v"][i])
                block.kv["prefix_phase"] = "extend"
                block.kv["prefix_mask"] = prefix_mask
                block.kv["prefix_compact"] = (batch, tail, multi["tail_slots"])
                block.kv["tail_fill"] = multi["tail_fill"]
                block.kv["prefix_groups"] = {
                    "rows": rows,
                    "index": multi["bank_index"],
                    "k": bank_tt["k_rows"][i],
                    "v": bank_tt["v_rows"][i],
                }
            tail_in = self.embed(ttnn.reshape(ttnn.slice(input_ids_tt, [0, start], [batch, real]), [1, batch * tail]))
            tail_trim = None if need_hidden else self._last_tail_rows(batch, tail, mask_last)
            tail_out = self._run_chain(tail_in, multi["rope_tail"], trim=tail_trim)
        finally:
            for block in self.blocks:
                for key in ("prefix_phase", "prefix_mask", "prefix_kv", "prefix_compact", "tail_fill", "prefix_groups"):
                    block.kv.pop(key, None)
                block.kv["slot_offset"] = multi["gap"]
            if tail_in is not None:
                ttnn.deallocate(tail_in)
            if rebuilt:
                ttnn.deallocate(prefix_mask)
                ttnn.deallocate(mask_last)
        self.filled = real
        self._slot_gap = multi["gap"]
        self._slot_mask = multi["slot_mask"]
        self._pad_cols = pad_cols
        if not need_hidden:
            return None, ttnn.reshape(tail_out, [batch, self.hidden_size])
        per_sample = ttnn.reshape(ttnn.to_layout(tail_out, ttnn.ROW_MAJOR_LAYOUT), [batch, 1, tail, self.hidden_size])
        ttnn.deallocate(tail_out)
        last = ttnn.to_layout(
            ttnn.reshape(
                ttnn.slice(per_sample, [0, 0, tail - 1, 0], [batch, 1, tail, self.hidden_size]),
                [batch, self.hidden_size],
            ),
            ttnn.TILE_LAYOUT,
        )
        # Each row's hidden state at [0, start): zeros under its front pad, then its voice's prefix.
        heads = []
        for v, first in zip(multi["row_voice"], multi["row_first"]):
            own = bank_tt["heads"][v]
            if first:
                pad = ttnn.zeros(
                    [1, 1, first, self.hidden_size], dtype=own.dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device
                )
                own = ttnn.concat([pad, own], dim=2)
            heads.append(own)
        head = ttnn.concat(heads, dim=0)
        out = ttnn.concat([head, per_sample], dim=2)
        return ttnn.to_layout(out, ttnn.TILE_LAYOUT), last

    def _prefill_rope(self, embeds, position_ids_tt):
        if position_ids_tt is not None:
            return self.rope(position_ids_tt)
        # The stub's own default: contiguous positions, which are the first rows of its table.
        # Its leading dim is 1, which broadcasts across the batch in the RoPE multiply.
        cos, sin = self.rotary(embeds)
        # Every layer's fused RoPE wants the table in bf16 and re-reads it for each (batch, head)
        # tile: narrow it ONCE here rather than once per layer, and keep the result in L1.
        return tuple(
            ttnn.typecast(
                ttnn.reshape(t, [1, 1, int(t.shape[-2]), int(t.shape[-1])]),
                ttnn.bfloat16,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            for t in (cos, sin)
        )

    # ---- decode ------------------------------------------------------------------------

    def decode_step(self, embeds, position, out=None):
        """ONE token per user: `[B, 1, 1, 3072]` -> `[B, 3072]`, from the RESIDENT cache.

        Nothing recomputes the prefix. Each layer appends this token's k/v to its own cache slot
        `position` and reads positions `[0, position]` back out of it through two batched matmuls
        and a spelled-out softmax, whose float32 score tensors the stubs keep in L1. The grouped
        query's zero pad rows come from its tilize, relabelled logical by a view (no FillPad pass),
        and one nlp_create_qkv_heads_decode splits the fused qkv (in L1) by user and head; the gate,
        up and their product sit in L1 for their one reader each, as do RoPE's terms; the head merge
        untilizes only the real query rows (a zero-cost view drops the pad).

        The position reaches the blocks only through `decode_inputs`, which writes it into fixed
        buffers, so `decode_body` is the same programs on the same buffers at every position of a
        span and replays from a captured trace (`pipeline.run_text_to_speech`). With `out`, the
        hidden state is copied into it.
        """
        batch = int(embeds.shape[0])
        span = self.decode_inputs(batch, position)
        hidden = self.decode_body(embeds, out=out)
        self._warm_steps.add((self.decode_layout(batch), span))
        return hidden

    def decode_layout(self, batch):
        """What, besides the span, picks a decode step's programs: the batch, the capacity, the shared prefix's
        shape, the mask table's and whether pad columns are added."""
        kv = (self.blocks[0].kv or {}) if self.blocks else {}
        prefix = (kv.get("prefix_shared") or {}).get("k")
        table = self._decode_mask if self._slot_mask is None else self._slot_mask
        return (
            int(batch),
            self.kv_capacity,
            None if prefix is None else tuple(int(s) for s in prefix.shape),
            tuple(int(s) for s in table.shape),
            self._pad_cols is not None,
        )

    def decode_span(self, position):
        """The attention span of a decode step at `position`: the tile-rounded run of slots up to its own."""
        return min(int(self.kv_capacity), _tile_ceil(int(position) + self._slot_gap + 1))

    def _fixed(self, name, tensor):
        """`tensor` copied (a byte copy) into the buffer kept for `name` at its spec. One per spec, kept, so a
        trace kept across calls finds each input where it was captured -- the mask row widens with the span."""
        spec = (tuple(int(s) for s in tensor.shape), tensor.dtype, tensor.layout, repr(tensor.memory_config()))
        held = self._step_bufs.get((name, spec))
        if held is None or not held[1].is_allocated():
            buf = ttnn.allocate_tensor_on_device(
                tensor.shape, tensor.dtype, tensor.layout, self.device, tensor.memory_config()
            )
            held = self._step_bufs[(name, spec)] = (spec, buf)
        ttnn.copy(tensor, held[1])
        return held[1]

    def pin_prefix(self):
        """Every layer's shared prompt prefix copied into its kept buffer (`_fixed`), so a decode trace kept from an
        earlier call reads this prefill's prefix where it read that one's."""
        for i, block in enumerate(self.blocks):
            shared = (block.kv or {}).get("prefix_shared")
            for key, tensor in list((shared or {}).items()):
                held = self._fixed(("prefix", i, key), tensor)
                if held is not tensor:
                    ttnn.deallocate(tensor)
                    shared[key] = held

    def decode_signature(self):
        """The addresses a captured `decode_body` reads and writes besides its embeds and output: this step's
        inputs and every layer's cache and shared prefix."""
        sig = list(self._step_sig)
        for block in self.blocks:
            kv = block.kv or {}
            shared = kv.get("prefix_shared") or {}
            for t in (kv.get("k"), kv.get("v"), shared.get("k"), shared.get("v")):
                sig.append(None if t is None else t.buffer_address())
        return tuple(sig)

    def _slots(self, batch, slot):
        """The cache slot every row writes this step, as the int32 `[batch]` DRAM tensor `paged_update_cache`
        reads at run time, written from the host into its one buffer -- only when the slot changes, since a
        host write cannot sit inside a captured step (the perf harness captures one whole `decode_step`)."""
        name = ("slots", int(batch))
        held = self._step_bufs.get(name)
        if held is None:
            buf = ttnn.allocate_tensor_on_device(
                ttnn.Shape([int(batch)]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            )
            held = (None, buf)
        if held[0] != int(slot):
            host = ttnn.from_torch(torch.full((int(batch),), int(slot), dtype=torch.int32), dtype=ttnn.int32)
            ttnn.copy_host_to_device_tensor(host, held[1])
            held = (int(slot), held[1])
        self._step_bufs[name] = held
        return held[1]

    def decode_inputs(self, batch, position):
        """This step's position into the buffers `decode_body` reads: its RoPE rows, mask row and cache slot.
        Returns the attention span, which picks the body's shapes."""
        position = int(position)
        if self.blocks and self.blocks[0].kv is None:
            raise RuntimeError("decode_step needs a seeded KV cache: run prefill first")
        if position + self._slot_gap >= self.kv_capacity:
            raise ValueError(
                f"position {position} (slot {position + self._slot_gap}) exceeds the KV capacity {self.kv_capacity}"
            )
        rope = self._decode_rope(batch, position)
        # The additive mask row for `position` is the same for every layer: cut it off the staged
        # table ONCE per step and hand it to each block, instead of 26 slice + tilize pairs.
        cap = int(self.kv_capacity)
        # THE ATTENTION SPAN: the tile-rounded run of slots up to and including this step's slot.
        # Every slot past it is masked to -1e9, so its exp is exactly 0 and it adds exactly nothing
        # to the max, the row sum or P@V -- attending over `[0, span)` instead of the whole
        # capacity (sized for the 256-frame safety cap) returns the same bits for a fraction of
        # the cache reads and score passes.
        span = min(cap, self.decode_span(position))
        table = self._decode_mask if self._slot_mask is None else self._slot_mask
        mask_row = _row_tile(ttnn.reshape(ttnn.slice(table, [position, 0], [position + 1, span]), [1, 1, 1, span]))
        if getattr(self, "_pad_cols", None) is not None:
            # RAGGED BATCH: add the per-row pad columns so a padded KEY is masked for every decode
            # step too. Broadcasts [1,1,1,span] + [B,1,1,span] -> [B,1,1,span]; the stub's
            # `ttnn.add(scores, mask_row)` then masks per batch row.
            pad_row = ttnn.to_layout(
                ttnn.reshape(ttnn.slice(self._pad_cols, [0, 0], [batch, span]), [batch, 1, 1, span]),
                ttnn.TILE_LAYOUT,
            )
            mask_row = ttnn.add(mask_row, pad_row)
        # `rotate_half(x) * sin == cat(x2, x1) * cat(-sin1, sin2)`: the sign rides on a sin table
        # built once per step, so no layer negates half its q and k.
        sin = rope[1]
        half = int(sin.shape[-1]) // 2
        width = int(sin.shape[-1])
        sin_signed = ttnn.concat(
            [
                ttnn.neg(ttnn.slice(sin, [0, 0, 0, 0], [1, 1, 1, half])),
                ttnn.slice(sin, [0, 0, 0, half], [1, 1, 1, width]),
            ],
            dim=-1,
        )
        rope = (self._fixed("cos", rope[0]), self._fixed("sin", rope[1]))
        mask_row = self._fixed("mask_row", mask_row)
        sin_signed = self._fixed("sin_signed", sin_signed)
        # The C++ RoPE (tt/cpp_rope_dec) reads cos and the signed sin as full tile rows: made ONCE a step here.
        rope_full = None
        if cpp_rope_dec.enabled():
            rope_full = (
                position,
                self._fixed("cos_full", cpp_rope_dec.full_rows(rope[0])),
                self._fixed("sin_full", cpp_rope_dec.full_rows(sin_signed)),
            )
        slots = self._slots(batch, position + self._slot_gap)
        for block in self.blocks:
            block.kv["mask_row"] = (position, mask_row)
            block.kv["span"] = span
            block.kv["rope_signed"] = (position, sin_signed)
            block.kv["rope_full"] = rope_full
            block.kv["slots"] = (position, slots)
        self._step = (position, rope)
        self._step_sig = tuple(
            t.buffer_address() for t in (*rope, mask_row, sin_signed, *(rope_full or (None,))[1:], slots)
        )
        self.filled = max(self.filled, position + 1)
        return span

    def decode_body(self, embeds, out=None):
        """The decode step past `decode_inputs`: `[B, 1, 1, 3072]` -> `[B, 3072]` (copied into `out` if given)."""
        position, rope = self._step
        batch = int(embeds.shape[0])
        # FOLD ONCE, at the stack entry. `[B, 1, 1, H]` is a lie about its size in TILE layout --
        # the middle dims pad 1 -> 32, so every residual add and norm would touch 32x the data the
        # step carries. Everything between here and the exit is elementwise or reduces over the
        # last dim, so neither cares which leading axis holds the batch.
        if cpp_fold_rows.supports(embeds) and int(embeds.shape[0]) == batch:
            # cpp: the fold as ONE gather of the B real rows (tt/cpp_fold_rows), not a re-tile of the padded tensor.
            folded = cpp_fold_rows.apply(embeds)
        else:
            folded = ttnn.reshape(embeds, [1, 1, batch, self.hidden_size])
        hidden = folded
        try:
            for block in self.blocks:
                nxt = block(hidden, position_embeddings=rope, position=position, decode=True)
                if hidden is not folded:
                    ttnn.deallocate(hidden)
                hidden = nxt
            out_norm = self.final_norm(hidden)
        finally:
            if hidden is not folded:
                ttnn.deallocate(hidden)
        result = ttnn.reshape(out_norm, [batch, self.hidden_size])
        if out is None:
            return result
        ttnn.copy(result, out)
        ttnn.deallocate(out_norm)
        return out

    def span_positions(self, position, end=None):
        """A position in each attention span from `position`'s to `end`'s (default: the last the capacity holds), in
        order."""
        last = self.kv_capacity - self._slot_gap - 1
        end = last if end is None else min(int(end), last)
        return list(range(int(position), end, ttnn.TILE_SIZE)) + [end]

    def warm_decode_spans(self, embeds, position, end=None, after=None):
        """One `decode_step` at each attention span from `position` to `end` (default: the capacity), so the
        later frames of a call with this prompt layout compile nothing; `after(position)` runs after each. The
        slots it writes sit past every position decoded so far, and each is written again before any later
        decode reads it."""
        filled = self.filled
        for step_position in self.span_positions(position, end):
            ttnn.deallocate(self.decode_step(embeds, step_position))
            if after is not None:
                after(step_position)
        self.filled = filled

    def _decode_rope(self, batch, position):
        """`(cos, sin)` for `position`, `[1, B, 1, head_dim]` height-sharded one user per core.

        Routed through the SAME graduated rotary stub the prefill uses -- the position index is
        selected on device out of the staged table, so this makes no host call.
        """
        # NOTHING HERE IS DEALLOCATED BY HAND. `ttnn.slice` and `ttnn.reshape` hand back a
        # metadata VIEW whenever they can, and freeing a view frees the buffer it aliases -- here
        # that buffer would be the build-time position table or the rotary stub's own cos/sin
        # table, which every later step reads. These are `[1, B, 1, 128]` tensors; refcounting
        # them is a few tens of KB against a buffer the whole generation depends on.
        # ONE ROW, NOT A GATHER. Every user in a step shares one position, so the stub's
        # single-position branch hands back `[1, 1, head_dim]` float32 straight off its table.
        # The `position_ids` branch would gather instead, and `ttnn.embedding` requires a
        # bfloat16 table -- which put RoPE at bfloat16 for all 26 layers of every decode step
        # while the prefill through the same weights ran it at float32.
        cos, sin = self.rotary(None, position=position)
        # `[1, 1, 1, head_dim]` float32, INTERLEAVED. One position is shared by every user and
        # every head, so the pair broadcasts across the `[B, n_kv, heads, head_dim]` q/k the
        # attention stubs build -- there is nothing to replicate and nothing to shard. The
        # height-sharded `[1, B, 1, head_dim]` form existed for decode-mode
        # `rotary_embedding_hf`, which those stubs no longer call (it typecasts to bfloat16).
        return tuple(
            _row_tile(ttnn.reshape(ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT), [1, 1, 1, int(t.shape[-1])]))
            for t in (cos, sin)
        )

    # ---- the cache ---------------------------------------------------------------------

    def _arm_cache(self, batch, seq):
        """Hand every block an empty slot for the prefill to seed, sized to the pinned capacity."""
        capacity = self.kv_capacity
        if capacity <= seq:
            raise ValueError(f"kv_capacity {capacity} leaves no decode room after a prefill of {seq}")
        if seq % ttnn.TILE_SIZE or capacity % ttnn.TILE_SIZE:
            raise ValueError(
                f"prefill length {seq} and capacity {capacity} must both be tile multiples "
                f"({ttnn.TILE_SIZE}): the zero tail is concatenated on the sequence axis"
            )
        # A block's previous cache is kept when it has this prefill's batch and capacity: the stubs
        # fill its first `seq` slots in place and leave the rest, which decode overwrites before
        # the slot mask ever opens them (a finite stale key under a -1e9 mask weighs nothing).
        resident = []
        for block in self.blocks:
            kv = block.kv or {}
            home = (kv.pop("k", None), kv.pop("v", None))
            if home[0] is None:
                home = kv.pop("resident", None) or (None, None)
            keep = home[0] is not None and kv.get("batch") == batch and kv.get("capacity") == capacity
            keep = keep and batch == self.max_batch
            if not keep:
                kv["k"], kv["v"] = home  # reset_cache frees them
            resident.append(home if keep else None)
        self.reset_cache()
        for block, home in zip(self.blocks, resident):
            block.kv = {
                "k": None,
                "v": None,
                "capacity": capacity,
                "filled": 0,
                "batch": batch,
                # By REFERENCE: one staged table, every block, never rebuilt per step.
                "mask": self._decode_mask,
                "resident": home,
                "fill_tables": self._fill_tables if batch == self.max_batch else None,
            }

    def reset_cache(self):
        """Free every block's resident cache. The next prefill re-seeds them. A pinned prefix stays (`pin_prefix`)."""
        pinned = {id(held[1]) for held in self._step_bufs.values()}
        for block in self.blocks:
            kv = block.kv
            block.kv = None
            if not kv:
                continue
            shared = kv.get("prefix_shared") or {}
            for tensor in (kv.get("k"), kv.get("v"), *(kv.get("resident") or ()), *shared.values()):
                if tensor is None or id(tensor) in pinned:
                    continue
                try:
                    ttnn.deallocate(tensor)
                except Exception:  # noqa: BLE001 - an already-freed buffer is fine to skip
                    pass
        self.filled = 0
        self._pad_cols = None

    # ---- introspection -----------------------------------------------------------------

    def stub_names(self) -> tuple:
        names = {"token_embed", "mistral_rotary_embedding", "mistral_r_m_s_norm"}
        for block in self.blocks:
            if block.kind in ("layer", "mistral_decoder_layer"):
                names.add(block.kind)
            else:
                names.update(block.stubs)
        return tuple(sorted(names))

    def __repr__(self) -> str:
        kinds = ",".join(str(BLOCK_KINDS.index(b.kind)) for b in self.blocks)
        return f"TextStack(n_layers={self.n_layers}, hidden={self.hidden_size}, kinds=[{kinds}])"


# ------------------------------------------------------------------------------------------
# the factory
# ------------------------------------------------------------------------------------------


def build_text_stack(device, hf_model, layers=None, counter=None, kv_capacity=None) -> TextStack:
    """Build the composed text decoder on `device` from `hf_model`'s own weights.

    `layers=None` means EVERY layer (26) -- never 0, which a builder would read as a zero-layer
    model. A smaller number is clamped UP to `MIN_LAYERS` with a printed message, never silently:
    all four interchangeable kinds have to survive a capped build, and the structural stack walk
    needs at least three same-typed members.
    """
    text = hf_model.model
    full_depth = len(text.layers)
    if layers is None:
        depth = full_depth
    else:
        depth = int(layers)
        if depth < MIN_LAYERS:
            print(
                f"[text_stack] layers={layers} raised to {MIN_LAYERS}: all four interchangeable "
                f"block kinds must stay present and the stack walk needs >= 3 same-typed members"
            )
            depth = MIN_LAYERS
        if depth > full_depth:
            print(f"[text_stack] layers={layers} capped to the model's own depth {full_depth}")
            depth = full_depth

    hidden_size = int(text.embed_tokens.embedding_dim)
    if kv_capacity is None:
        kv_capacity = DEFAULT_PREFILL_CAPACITY + DEFAULT_DECODE_HEADROOM
    # One tile of headroom for the dead slots a split (shared-prefix) prefill leaves in the cache.
    kv_capacity = _tile_ceil(kv_capacity) + ttnn.TILE_SIZE

    def stub(name, torch_module):
        return common.build_stub(name, device, torch_module, counter)

    token_embed = stub("token_embed", text.embed_tokens)
    rotary = stub("mistral_rotary_embedding", text.rotary_emb)
    final_norm = stub("mistral_r_m_s_norm", text.norm)

    blocks = []
    for index in range(depth):
        torch_layer = text.layers[index]
        kind = BLOCK_KINDS[index % len(BLOCK_KINDS)]
        if kind in ("layer", "mistral_decoder_layer"):
            parts = {kind: stub(kind, torch_layer)}
        else:
            attn_name = "attention" if kind == "composed" else "mistral_attention"
            mlp_name = "mlp" if kind == "composed" else "mistral_m_l_p"
            norm_in, attn_mod = _fold_norm(torch_layer.input_layernorm, torch_layer.self_attn, _ATTN_IN)
            norm_post, mlp_mod = _fold_norm(torch_layer.post_attention_layernorm, torch_layer.mlp, _MLP_IN)
            parts = {
                "norm_in": stub("mistral_r_m_s_norm", norm_in),
                "attention": stub(attn_name, attn_mod),
                "norm_post": stub("mistral_r_m_s_norm", norm_post),
                "mlp": stub(mlp_name, mlp_mod),
            }
        blocks.append(
            TextBlock(
                kind,
                index,
                parts,
                stubs=(
                    (kind,)
                    if kind in ("layer", "mistral_decoder_layer")
                    else ("mistral_r_m_s_norm", attn_name, mlp_name)
                ),
            )
        )

    stack = TextStack(
        device, token_embed, rotary, blocks, final_norm, hidden_size, kv_capacity, int(text.config.num_key_value_heads)
    )
    if depth >= len(BLOCK_KINDS):
        missing = set(OWNED_STUBS) - set(stack.stub_names())
        if missing:
            raise AssertionError(f"routing left stubs out of the forward path: {sorted(missing)}")
    return stack
