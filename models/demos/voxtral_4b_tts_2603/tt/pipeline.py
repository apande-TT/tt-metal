# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The ONE shared chained TTNN pipeline for `mistralai/Voxtral-4B-TTS-2603`.

Both `demo/` and `tests/e2e/` import and call the functions here, so a passing test guarantees a
working demo -- there is exactly one copy of the wiring.

TWO TASK HEADS, and between them they route all 31 graduated modules from Source B:

  Call 1  text_to_speech    -- the model card's own `pipeline_tag`. Text -> 24 kHz waveform.
                               28 graduated modules (the text decoder composed from its leaves,
                               the flow-matching acoustic sampler, and the neural codec).
  Call 2  text_continuation -- the checkpoint's causal-LM half. Text -> greedy tokens.
                               3 graduated modules (encoder_stack, mistral_model, decoder_head),
                               and the ONLY consumer of `decoder_head`: the TTS chain reads its
                               next token from the acoustic transformer's semantic head, never
                               from `lm_head`.

The two sets are DISJOINT and 28 + 3 = 31, so every graduated module lands in exactly one call.
`tests/e2e/test_gates.py` asserts that against `bringup_status.json` rather than against a list
typed here.

ALIASES. Four of Source B's 31 entries are the same graduated work product recorded twice -- once
under the sibling-registry tag, once under the model's own class name -- and `common.alias_pairs()`
DETECTS them rather than listing them. Nothing is dropped for being an alias; the real work is
split so both members sit in the forward path doing a disjoint share of it:

  * interchangeable bodies inside one repeated stack are split BY LAYER INDEX (the 26 text layers
    are built from four identical block kinds, layer i taking kind i % 4), and
  * whole-section bodies that duplicate each other or a composed part-chain are split BY BATCH
    ROW (rows [0:16] through one, rows [16:32] through the other, halves concatenated).

Both splits process every sample exactly once, so no arithmetic is duplicated, and both are
covered by the per-sample PCC gate because the gate compares each of the 32 samples to its own
golden.

STAGES. Source A's reference is a `MistralForCausalLM` subclass with `is_encoder_decoder=False`,
which gives `[prefill, decode]`; the model card's `pipeline_tag: text-to-speech` adds `[vocode]`.
`acoustic` is the fourth because `params.json` carries
`multimodal.audio_model_args.acoustic_transformer_args` as its OWN sub-config with its OWN
repeated stack -- without a stage of its own there would be nowhere to put that stack's depth
knob, and one number cannot describe a three-section model.
"""

from __future__ import annotations

import collections
import os
import weakref

import torch

import ttnn
from models.demos.voxtral_4b_tts_2603.tt import common

PIPELINE_STAGES = ["prefill", "decode", "acoustic", "vocode"]

TASK_HEADS = ("text_to_speech", "text_continuation")

# The head -> the section attributes it needs, so `build_pipeline(heads=...)` builds only what is
# asked for. This matters on one chip: Call 1's composed text stack and Call 2's two whole-stack
# alias bodies are ~6.9 GB each, and building all three at once would be 21 GB of the 29.2 GB
# registered usable at TP=1 before any activation.
_HEAD_SECTIONS = {
    "text_to_speech": ("text", "acoustic", "vocode"),
    "text_continuation": ("continuation",),
}

# The pinned trace capacity for the sequence axis. The VARIABLE dim is the sequence length, whose
# bound is `config.max_position_embeddings` (128000) -- far past anything a trace region holds, so
# the stage pins it instead. 256 is tile-aligned and covers the real voiced speech request (the
# default voice's 147-token block + text + controls = 197 tokens). Shrunk with a PRINTED fallback if a capture overflows the region, never silently.
DEFAULT_TRACE_CAPACITY = int(os.environ.get("VOXTRAL_TRACE_C", "256"))

# Frames the `vocode` stage is captured at. The codec upsamples 8x, so 32 frames become 256 rows,
# inside the stub's prebuilt ALiBi mask.
DEFAULT_VOCODE_CAPACITY = int(os.environ.get("VOXTRAL_TRACE_VOCODE_C", "32"))

# A speech call's codes reach the codec padded up to a whole number of these frames (the last frame
# repeated), so the codec meets only max_frames / 32 lengths and no new audio length compiles. Its
# output differs from the exact length's at bfloat16 rounding, equally close to the reference codec.
VOCODE_BUCKET = 32

# Streaming (`run_text_to_speech(on_audio=...)`): the codec is causal and looks back a bounded way (past 24 frames
# of context its output matches a pass over the whole row to rounding), so the newest frames' audio comes off a
# codec pass over the last STREAM_WINDOW_FRAMES alone, a bucket length warmed already, at the same cost however long
# the row is. A piece goes out at each of STREAM_POINTS frames, then every STREAM_EVERY_FRAMES: a frame takes ~40 ms
# for 80 ms of audio, so each piece outlasts the wait for the next and a client playing them as they come never
# runs dry, and each piece's codec pass (~25 ms at 32 frames, ~50 ms at 64) is spread over more audio as it goes.
STREAM_POINTS = (4, 8, 14, 24, 36)
STREAM_EVERY_FRAMES = 24
STREAM_WINDOW_FRAMES = 2 * VOCODE_BUCKET

# Classifier-free guidance strength. `params.json` sets `p_uncond: 0.0` and ships no sampling
# alpha, and the reference takes it as a per-batch `[B]` argument rather than reading a config
# field, so the value is the caller's. 3.0 is this package's default and is applied IDENTICALLY to
# the TT chain and the golden, so it cannot tilt the comparison.
DEFAULT_CFG_ALPHA = float(os.environ.get("VOXTRAL_CFG_ALPHA", "3.0"))


def _tile_ceil(value: int) -> int:
    return -(-int(value) // 32) * 32


def _fill_rows(t, rows: int, dim: int = 0):
    """`t` grown to `rows` along `dim` by repeating its own rows in order (3 rows -> 0 1 2 0 1 2 ...)."""
    if t is None or int(t.shape[dim]) >= rows:
        return t
    return t.index_select(dim, torch.arange(rows) % int(t.shape[dim]))


def _spec(t):
    return (t.shape, t.dtype, t.layout, t.memory_config())


class _FrameRows:
    """`[F, B, A]` on device, indexed by frame: `rows[i]` is frame i's `[B, A]`, sliced off when asked for."""

    def __init__(self, block):
        self.block = block
        self.shape = [int(d) for d in block.shape]

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i):
        _, batch, width = self.shape
        return ttnn.reshape(ttnn.slice(self.block, [i, 0, 0], [i + 1, batch, width]), [batch, width])


class _AudioStream:
    """The frame loop's streaming hook: each call hands `on_audio` every row's waveform for the frames made since
    the last call, the frame it starts at, and where each row ended (-1: still running).

    The new audio comes off a codec pass over the last STREAM_WINDOW_FRAMES frames, and only it is read back. The
    pass is queued after the frame's own work, so the readback is the only wait it adds; its tensors are freed
    before the loop goes on, so no trace replayed later writes over a live one.
    """

    def __init__(self, pipe, batch, on_audio):
        self.pipe, self.batch, self.on_audio = pipe, batch, on_audio
        self.done = 0

    def __call__(self, frames, finished_flag, live_frames):
        n = len(frames)
        start = max(0, n - STREAM_WINDOW_FRAMES)
        framed = [ttnn.reshape(f, [self.batch, self.pipe.n_codebooks, 1]) for f in frames[start:]]
        codes_all, waveform_tt = self.pipe._vocode_bucketed(framed)
        per_frame = int(waveform_tt.shape[-1]) // int(codes_all.shape[-1])
        new_tt = ttnn.slice(
            waveform_tt, [0, 0, (self.done - start) * per_frame], [self.batch, 1, (n - start) * per_frame]
        )
        piece = ttnn.to_torch(new_tt).to(torch.float32)
        for t in (new_tt, waveform_tt) + ((codes_all,) if len(framed) > 1 else ()):
            ttnn.deallocate(t)
        counts = ttnn.to_torch(live_frames).tolist()
        flags = ttnn.to_torch(finished_flag).tolist()
        end_frame = [int(round(c[0])) if f[0] > 0.5 else -1 for c, f in zip(counts, flags)]
        first, self.done = self.done, n
        self.on_audio(piece, first, end_frame, per_frame)


def _buffer_like(like, device):
    """An unfilled device tensor of `like`'s spec (a tensor or a `_spec` tuple)."""
    shape, dtype, layout, memory_config = like if isinstance(like, tuple) else _spec(like)
    return ttnn.allocate_tensor_on_device(shape, dtype, layout, device, memory_config)


def _capture(device, fn, *args, **kwargs):
    """A trace of `fn(*args, **kwargs)`'s ops, captured instead of run; `fn` must write only into its arguments."""
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        fn(*args, **kwargs)
    except BaseException:
        ttnn.end_trace_capture(device, trace_id, cq_id=0)
        ttnn.release_trace(device, trace_id)
        raise
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    return trace_id


# DRAM the kept traces' intermediates live in (VOXTRAL_TRACE_ARENA_MB, across all banks).
TRACE_ARENA_BYTES = int(os.environ.get("VOXTRAL_TRACE_ARENA_MB", "256")) << 20


class _TraceArena:
    """The DRAM every kept trace's intermediates live in.

    A replay writes wherever its capture's intermediates were, so a trace kept across calls is safe only if nothing
    allocated after its capture can sit there. `guard` holds the arena whenever no capture runs, so every other
    allocation lands outside it. A capture runs with every free hole below the arena filled and the guard freed:
    DRAM is first-fit from the bottom, so every intermediate lands inside. Traces share it -- a trace's
    intermediates mean nothing outside its own replay.
    """

    def __init__(self, device, nbytes):
        self.device = device
        self.banks = int(ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks)
        self.per_bank = max(32, int(nbytes) // self.banks)
        self.guard = None

    def _block(self, per_bank):
        """`per_bank` bytes in every DRAM bank, nothing written: 32-byte row-major pages, `per_bank / 32` a bank."""
        rows = self.banks * max(1, per_bank // 32)
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([rows, 8]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
        )

    def _fill_below(self, base):
        fillers, size = [], self.per_bank
        while size >= 32:
            block = self._block(size)
            if block.buffer_address() < base:
                fillers.append(block)
                continue
            ttnn.deallocate(block)
            size //= 2
        return fillers

    def capture(self, fn, *args, **kwargs):
        """Run `fn` eagerly, then capture it, both inside the arena: `(trace_id, moved)`. The eager run builds the
        C++ kernels' programs for these addresses, so the capture loads none. `moved` -- something the run kept
        now sits in the arena, which had to move -- means no trace captured in the old one may replay again."""
        if self.guard is None:
            self.guard = self._block(self.per_bank)
        base = self.guard.buffer_address()
        fillers = self._fill_below(base)
        ttnn.deallocate(self.guard)
        self.guard = None
        try:
            fn(*args, **kwargs)
            trace_id = _capture(self.device, fn, *args, **kwargs)
        finally:
            self.guard = self._block(self.per_bank)
            for block in fillers:
                ttnn.deallocate(block)
        return trace_id, self.guard.buffer_address() != base


def _release_all(device, kept):
    for held in kept.values():
        try:
            ttnn.release_trace(device, held[0])
        except Exception:  # noqa: BLE001 - a closed device has no traces left to release
            pass
    kept.clear()


class VoxtralTTSPipeline:
    """The resident pipeline object: both task heads plus the per-stage trace contract.

    Every repeated stack is reachable as a plain Python list of SAME-TYPED elements
    (`self.stacks()`), and the HF reference stays on `.reference_model` -- it is ground truth for
    how many sections the model has and how deep each is, and it is cheaper than any marker.
    No block class uses `__slots__`: the structural walk that sizes and caps stacks decides "is
    this a block" with `hasattr(obj, "__dict__")`, so a slotted block reports zero stacks.
    """

    PIPELINE_STAGES = PIPELINE_STAGES

    def __init__(
        self,
        device,
        hf_model,
        text=None,
        acoustic=None,
        vocode=None,
        continuation=None,
        counter=None,
        batch=None,
        trace_capacity=None,
        vocode_capacity=None,
    ):
        self.device = device
        self.reference_model = hf_model
        self.config = hf_model.config
        self.text = text
        self.acoustic = acoustic
        self.vocode = vocode
        self.continuation = continuation
        self.counter = counter if counter is not None else common.InvocationCounter()
        # `batch` is how many users a call serves; every stage runs at the batch tile `rows` it was
        # tuned for, a smaller batch filled with repeats of its own rows that are dropped from the result.
        self.batch = common.DEFAULT_BATCH if batch is None else int(batch)
        self.rows = common.DEFAULT_BATCH
        if not 0 < self.batch <= self.rows:
            raise ValueError(f"batch {self.batch} must lie in [1, {self.rows}]")
        self.tokenizer = common.load_tokenizer()
        self.trace_capacity = DEFAULT_TRACE_CAPACITY if trace_capacity is None else int(trace_capacity)
        self.vocode_capacity = DEFAULT_VOCODE_CAPACITY if vocode_capacity is None else int(vocode_capacity)
        self.n_special = common.n_audio_special_tokens(hf_model)
        self.stop_token_id = common.audio_stop_token_id(hf_model)
        self.n_acoustic = int(hf_model.acoustic_transformer.model_args.n_acoustic_codebook)
        self.n_codebooks = self.n_acoustic + 1
        self._stage_buffers: dict = {}
        self._traces: dict = {}
        # THE DEFAULT CFG WEIGHT IS BUILT HERE, NOT IN THE FORWARD. `torch.full` is host compute
        # wherever it runs, and the fully-on-device check watches the forward: building the
        # default there fired `aten.full.default` inside the observed region. It is a constant of
        # the pipeline, so it belongs with the weights.
        self._default_cfg_host = torch.full((self.rows,), DEFAULT_CFG_ALPHA)
        self._default_cfg_tt = ttnn.from_torch(
            self._default_cfg_host.reshape(self.rows, 1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        )
        # With `live_rows=n` the stop test ORs in `_idle_rows[n]` (1 for rows n and up) and sums all
        # rows, so its shape is the same for every n and no row count compiles its own program.
        self._idle_rows = [
            ttnn.from_torch(
                (torch.arange(self.rows) >= n).to(torch.float32).reshape(self.rows, 1),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
            )
            for n in range(self.rows + 1)
        ]
        # The frame loop replays captured traces once an eager call has run its programs (`_loop_traceable`);
        # VOXTRAL_TRACE_LOOP=0 keeps it eager. The traces are kept for later calls in up to VOXTRAL_TRACE_KEEP of
        # the trace region (~6 MB a trace), least recently replayed decode span dropped first; 0 releases them
        # when each call ends.
        self.trace_loop = os.environ.get("VOXTRAL_TRACE_LOOP", "1") != "0"
        self.trace_keep = float(os.environ.get("VOXTRAL_TRACE_KEEP", "0.75"))
        self._warm_heads = set()
        self._head_specs = None
        self._kept = collections.OrderedDict()  # key -> (trace_id, the addresses it reads and writes)
        self._arena = None
        self._loop_bufs = {}
        weakref.finalize(self, _release_all, device, self._kept).atexit = False

    # ---- structure ---------------------------------------------------------------------

    def stacks(self) -> dict:
        """stage -> the repeated-block list that stage owns, for anything sizing or capping depth.

        `prefill` and `decode` share ONE stack: they are two phases of the same 26 layers, not two
        stacks. The reference is the authority on the section structure and is reachable at
        `.reference_model` (`model.layers` 26, `acoustic_transformer.layers` 3,
        `audio_tokenizer.decoder_blocks` 8).
        """
        out = {}
        if self.text is not None:
            out["prefill"] = self.text.blocks
            out["decode"] = self.text.blocks
        if self.acoustic is not None:
            out["acoustic"] = self.acoustic.blocks
        if self.vocode is not None:
            out["vocode"] = self.vocode.blocks
        if self.continuation is not None and self.text is None:
            out["prefill"] = getattr(self.continuation, "blocks", [])
            out["decode"] = getattr(self.continuation, "blocks", [])
        return out

    def invoked(self) -> dict:
        return dict(self.counter.counts)

    # ---- helpers -----------------------------------------------------------------------

    def prepare_prompt(self, prompt):
        """THE ONE MARSHALLING POINT: the whole prompt onto the device, ONCE, before prefill.

        Shape and dtype prep, no compute. It is called exactly once per call, ahead of the
        prefill, and never from inside a decode loop -- the loop's next input is
        `vocode.audio_token_embedding(codes)`, device tensor to device tensor, so no token is ever
        rebuilt on the host or re-uploaded. Named for what it takes (a prompt) rather than for its
        dtype, because "upload some ids" is exactly the thing this pipeline must not be doing per
        step.
        """
        return ttnn.from_torch(
            prompt.to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device
        )

    def _positions(self, start: int, length: int, batch: int):
        pos = torch.arange(start, start + length, dtype=torch.int32).unsqueeze(0).expand(batch, -1)
        return ttnn.from_torch(pos.contiguous(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)

    def default_inputs(self, batch=None, seq_len=None):
        """The REAL task input: `batch` INDEPENDENT prompts from the model's own tokenizer.

        `[bos] + tekken_encode(text) + [begin_audio_token_id]` per row. The final
        `[BEGIN_AUDIO]` (id 25) is what tells the backbone to start emitting audio frames.
        """
        batch = self.batch if batch is None else int(batch)
        text_ids, texts = common.build_batch_inputs(batch=batch, seq_len=seq_len or common.DEFAULT_SEQ_LEN)
        rows, length = text_ids.shape
        # Allocated at its final width and filled, rather than grown by a concat: this is input
        # PREP either way, but the prompt's shape is a property of the call and writing it that
        # way says so.
        ids = torch.full((rows, length + 1), common.begin_audio_token_id(), dtype=text_ids.dtype)
        ids[:, :length] = text_ids
        return ids, texts

    def speech_inputs(self, texts=None, voice=None, batch=None):
        """The real TTS input for this pipeline's batch -- see module-level `speech_inputs`."""
        return speech_inputs(texts=texts, voice=voice, batch=self.batch if batch is None else batch)

    def stage_voice(self, audio_mask, voice_embedding, input_ids=None):
        """Upload the voice once, as persistent device constants, OUTSIDE the forward. `input_ids`
        (host) lets the prefill run the prompt prefix every row shares once instead of per row."""
        return self.text.stage_voice(
            _fill_rows(audio_mask, self.rows), voice_embedding, input_ids=_fill_rows(input_ids, self.rows)
        )

    def stage_voices(self, input_ids, row_voices, embeddings=None):
        """`stage_voice` for rows of DIFFERENT voices (`common.build_mixed_voice_prompt`'s output),
        against the voice bank of every preset (`embeddings` adds voices to it): one tail pass serves
        every row, whatever the mix. Rows of one voice that are not front-padded are `stage_voice`."""
        row_voices = list(row_voices)
        bank = {name: common.load_voice_embedding(name) for name in common.available_voices()}
        bank.update(embeddings or {})
        if len(set(row_voices)) == 1 and bool((input_ids[:, 1] == common._BEGIN_AUDIO_ID).all()):
            (name,) = set(row_voices)
            return self.stage_voice(input_ids == common._AUDIO_ID, bank[name], input_ids=input_ids)
        filled = [row_voices[i % len(row_voices)] for i in range(max(self.rows, len(row_voices)))]
        return self.text.stage_voices(_fill_rows(input_ids, self.rows), filled, bank)

    def noise(self, max_frames: int, batch=None, seed: int = 0):
        """The flow-matching sampler's noise input, drawn ONCE on the host.

        The reference draws it inside `decode_one_frame`, which makes its output a function of the
        RNG; handing the same draw to both sides is what makes the comparison about the weights.
        """
        from models.demos.voxtral_4b_tts_2603.reference import golden

        return golden.draw_noise(self.batch if batch is None else int(batch), self.n_acoustic, max_frames, seed=seed)

    # ---- Call 1: text to speech --------------------------------------------------------

    def run_text_to_speech(
        self,
        input_ids=None,
        x0=None,
        cfg_alpha=None,
        max_frames=None,
        collect=False,
        voice=None,
        pad_mask=None,
        live_rows=None,
        warm_decode=False,
        warm_vocode=False,
        on_audio=None,
    ):
        """THE REAL TASK: tokenized text -> a 24 kHz waveform, all on device.

        An EXPLICIT chain over the graduated stubs. Each stage is fed the PREVIOUS TT stage's real
        output; no reference tensor is ever spliced in at a joint, because that would hide exactly
        the wiring bugs this path exists to catch.

        The loop is the model's own iteration -- audio frames at 12.5 Hz -- and all `batch`
        samples ride the LEADING axis through it: ONE program per frame feeds every sample, and
        there is no python loop over samples anywhere.

        Stops on the model's OWN stop signal (`AudioSpecialTokens.end_audio`, read off the
        reference) once every row has emitted it, bounded by a derived safety cap. With `live_rows`
        only the first `live_rows` rows are waited for: the rest fill the batch tile and are discarded.

        A server warms up with `warm_decode` (one decode step at every attention span this prompt's
        later frames could reach, each kept as a trace when the loop is traced) and once with
        `warm_vocode` (the codec at every bucket length), so no request compiles a program or
        captures a trace; neither changes this call's result.

        `on_audio(piece, start_frame, end_frame, per_frame)` streams the waveform while the loop runs:
        at each of STREAM_POINTS frames and every STREAM_EVERY_FRAMES after, it gets every row's
        waveform from `start_frame` (where the last call's stopped) to the newest frame (`[B, 1,
        samples]` on the host) and each row's end frame (-1 while the row still runs). The result is
        unchanged; only the codec passes are added.
        """
        if self.text is None or self.acoustic is None or self.vocode is None:
            raise RuntimeError("pipeline was built without the text_to_speech head")

        if input_ids is None:
            input_ids, _ = self.default_inputs()
        batch, prompt_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        if max_frames is None:
            max_frames, _ = common.resolve_max_frames(self.reference_model)
        if x0 is None:
            x0 = self.noise(max_frames, batch=batch)
        users = batch
        if users > self.rows:
            raise ValueError(f"{users} rows exceed the batch tile {self.rows}")
        if users < self.rows:
            # Every stage runs at the batch tile it was tuned for. A filled row repeats a real one --
            # its ids, noise and guidance -- so it ends with it, and is dropped from the result.
            input_ids, pad_mask = _fill_rows(input_ids, self.rows), _fill_rows(pad_mask, self.rows)
            x0 = _fill_rows(x0, self.rows, dim=1)
            cfg_alpha = _fill_rows(cfg_alpha, self.rows)
            live_rows = users if live_rows is None else min(int(live_rows), users)
            batch = self.rows

        # ONE UPLOAD, THEN SLICE ON DEVICE. Indexing the `[F, B, 36]` noise per frame on the host
        # (`x0[i]`) fires `aten.select.int` once per frame INSIDE the forward, which the
        # fully-on-device check counts as host compute. The whole block goes up once and each
        # frame's row comes off it with `ttnn.slice` when that frame runs, so only the frames a
        # call reaches are sliced, while the device is busy with the frame before.
        x0_tt = _FrameRows(
            ttnn.from_torch(
                x0.reshape(max_frames, batch, self.n_acoustic).contiguous(),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
            )
        )
        if cfg_alpha is None and batch == self.rows:
            # Both forms were built at __init__; naming them here calls nothing.
            cfg_alpha, cfg_tt = self._default_cfg_host, self._default_cfg_tt
        else:
            if cfg_alpha is None:
                cfg_alpha = torch.full((batch,), DEFAULT_CFG_ALPHA)
            cfg_tt = ttnn.from_torch(
                cfg_alpha.reshape(batch, 1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device
            )

        ids_tt = self.prepare_prompt(input_ids)

        # --- prefill: the prompt through the composed 26-layer stack, seeding the KV cache.
        # NO EXPLICIT POSITIONS. A prefill's positions ARE 0..S-1, which is the rotary stub's own
        # default branch -- and that branch slices a float32 table, where handing it the same
        # positions explicitly takes the `ttnn.embedding` GATHER instead, which `ttnn` requires to
        # be bfloat16. Rope was then the only bfloat16 term in a float32 residual stream and the
        # ~0.4% it costs compounds over 26 layers. It also keeps `torch.arange` out of the forward.
        if voice is None:
            prefill_hidden, llm_hidden = self.text.prefill(ids_tt)
        else:
            # THE VOICE GOES IN WHERE THE PLACEHOLDERS ARE, not in front of them. The prompt carries
            # a contiguous block of `[AUDIO]` ids whose EMBEDDINGS the speaker's voice replaces --
            # the token ids stay, only the rows change, so positions and the causal mask are the
            # prompt's own. `voice` was staged on device by `stage_voice` before this call, so the
            # substitution here is two device ops and no host compute.
            # Everything below runs from the PRODUCTION prefill -- the one the traced stages run,
            # whose last block computes only the rows read out. With `collect`, a whole-prompt
            # prefill runs first for the per-stage check's hidden state; the second re-seeds the cache.
            prefill_hidden = self.text.prefill_voiced(ids_tt, voice, pad_mask=pad_mask)[0] if collect else None
            _, llm_hidden = self.text.prefill_voiced(ids_tt, voice, need_hidden=False, pad_mask=pad_mask)

        traced = self.trace_loop and not collect and self._loop_traceable(batch, live_rows)
        filled = self.text.filled
        stream = None if on_audio is None else _AudioStream(self, batch, on_audio)
        try:
            if traced:
                self.text.pin_prefix()
            loop = self._frame_loop(
                llm_hidden, x0_tt, cfg_tt, prompt_len, max_frames, live_rows, collect, traced, stream=stream
            )
        except Exception as err:  # noqa: BLE001 - the eager loop below is the same computation
            if not traced:
                raise
            # The cache slots the failed loop wrote are each written again before any read.
            print(f"[pipeline] the traced frame loop failed ({err}); frame loops run eagerly from now on", flush=True)
            self.release_traces()
            self.trace_loop = False
            self.text.filled = filled
            loop = self._frame_loop(
                llm_hidden, x0_tt, cfg_tt, prompt_len, max_frames, live_rows, collect, False, stream=stream
            )
        frames, diagnostics, finished_flag, live_frames, position, stop_reason = loop

        if warm_decode:
            embeds = self.vocode.audio_token_embedding(ttnn.reshape(frames[-1], [batch, self.n_codebooks, 1]))
            # The last position a frame loop decodes at: it stops one frame short of the model's frame cap.
            end = prompt_len + common.resolve_max_frames(self.reference_model)[0] - 2
            if traced and self.trace_loop and self.trace_keep > 0:
                self.text.warm_decode_spans(embeds, prompt_len, end, after=self._decode_keeper(batch))
            else:
                self.text.warm_decode_spans(embeds, position, end)

        # --- vocode: the whole code sequence -> the waveform, at the next bucket length
        framed = [ttnn.reshape(f, [batch, self.n_codebooks, 1]) for f in frames]
        n_frames = len(framed)
        codes_all, waveform_tt = self._vocode_bucketed(framed)
        if warm_vocode:
            for length in sorted({self._vocode_length(n) for n in range(1, max_frames + 1)}):
                self._vocode_bucketed(framed[-1:] * length)

        # Loop finished: one readback of the per-row counts. A row that never stopped reports -1.
        counts = ttnn.to_torch(live_frames).tolist()
        flags = ttnn.to_torch(finished_flag).tolist()
        end_frame = [int(round(c[0])) if f[0] > 0.5 else -1 for c, f in zip(counts, flags)]

        codes_host = ttnn.to_torch(codes_all).to(torch.int64)[..., :n_frames]
        waveform = ttnn.to_torch(waveform_tt).to(torch.float32)
        waveform = waveform[..., : n_frames * (int(waveform.shape[-1]) // int(codes_all.shape[-1]))]
        result = {
            "input_ids": input_ids,
            "codes": codes_host,
            "waveform": waveform,
            "prefill_hidden": None if prefill_hidden is None else ttnn.to_torch(prefill_hidden).to(torch.float32),
            "frames_decoded": int(codes_host.shape[-1]),
            "stop_reason": stop_reason,
            # Per-row length, so a caller can cut each sample at its OWN end instead of the batch's.
            "end_frame": [int(e) for e in end_frame],
            "sampling_rate": self.vocode.sampling_rate,
            "batch": batch,
            "x0": x0,
            "cfg_alpha": cfg_alpha,
            "max_frames": max_frames,
            "diagnostics": diagnostics,
        }
        if users < batch:
            for key in ("input_ids", "codes", "waveform", "prefill_hidden", "end_frame", "cfg_alpha"):
                if result[key] is not None:
                    result[key] = result[key][:users]
            result["x0"] = x0[:, :users]
            result["diagnostics"] = [{k: v[:users] for k, v in d.items()} for d in diagnostics]
            result["batch"] = users
        return result

    def _frame_head(self, hidden, x0, cfg_tt, finished_flag, live_frames, into=None, probe=None):
        """One audio frame from the hidden state: `(codes, embeds)`, the stop flags updated in place, and
        copied into the `into` pair of buffers if given (then nothing it allocates outlives the call).

        The stop test is accumulated ON DEVICE. `finished |= semantic == stop_id` in torch would be
        host compute inside the forward, which `host_op_selftest` exists to catch; here the comparison
        and the OR are ttnn ops over a resident `[batch, 1]` flag. WHERE EACH ROW ENDED is counted on
        device too: a row's end frame is the number of frames it was still live for, read ONCE after
        the loop. Rows that end early keep generating until the whole batch is done, and
        `trim_to_end` cuts each row back to its own end. `embeds`, the codes' audio-token embedding,
        is the next decode step's input: the codes never leave the device.
        """
        batch = int(hidden.shape[0])
        codes = self.acoustic.decode_frame(hidden, x0, cfg_tt, probe=probe)
        semantic = ttnn.typecast(ttnn.to_layout(ttnn.slice(codes, [0, 0], [batch, 1]), ttnn.TILE_LAYOUT), ttnn.float32)
        ttnn.logical_or(finished_flag, ttnn.eq(semantic, float(self.stop_token_id)), output_tensor=finished_flag)
        ttnn.add(live_frames, ttnn.rsub(finished_flag, 1.0), output_tensor=live_frames)
        embeds = self.vocode.audio_token_embedding(ttnn.reshape(codes, [batch, self.n_codebooks, 1]))
        if into is None:
            return codes, embeds
        ttnn.copy(codes, into[0])
        ttnn.copy(embeds, into[1])
        return into

    def _loop_traceable(self, batch, live_rows):
        """Whether this call's frame loop may replay traces: an eager loop ran the acoustic frame and its
        stop test at this batch, so every constant the frame makes for itself exists before a capture."""
        return self._head_specs is not None and (batch, live_rows is None) in self._warm_heads

    def release_traces(self):
        """Release every kept frame-loop trace; the next traced call captures again."""
        _release_all(self.device, self._kept)

    def _loop_buffers(self, batch, llm_hidden, x0_like, cfg_like, max_frames):
        """The buffers a traced frame loop's traces read and write, one set per batch, kept across calls."""
        specs = (_spec(llm_hidden), _spec(x0_like), _spec(cfg_like), self._head_specs)
        bufs = self._loop_bufs.get(batch)
        if bufs is None or bufs["specs"] != specs:
            flag = ttnn.zeros([batch, 1], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
            bufs = self._loop_bufs[batch] = {
                "specs": specs,
                "hidden": _buffer_like(llm_hidden, self.device),
                "x0": _buffer_like(x0_like, self.device),
                "cfg": _buffer_like(cfg_like, self.device),
                "zeros": flag,
                "finished": _buffer_like(flag, self.device),
                "live": _buffer_like(flag, self.device),
                "finished_was": _buffer_like(flag, self.device),
                "live_was": _buffer_like(flag, self.device),
                "into": tuple(_buffer_like(spec, self.device) for spec in self._head_specs),
                "frames": [],
            }
        frames = bufs["frames"]
        while len(frames) < max_frames:
            frames.append(_buffer_like(self._head_specs[0], self.device))
        return bufs

    def _kept_trace(self, key, signature):
        """The kept trace for `key` if it was captured against these same buffers, else None (and it is released)."""
        held = self._kept.get(key)
        if held is None:
            return None
        if held[1] != signature:
            ttnn.release_trace(self.device, self._kept.pop(key)[0])
            return None
        self._kept.move_to_end(key)
        return held[0]

    def _trace_room(self):
        """`(free, total)` bytes of the device's trace region."""
        view = ttnn.get_memory_view(self.device, ttnn.BufferType.TRACE)
        return view.total_bytes_free_per_bank * view.num_banks, view.total_bytes_per_bank * view.num_banks

    def _keep(self, key, signature, fn, *args, **kwargs):
        """`fn(*args, **kwargs)` run for this frame, and captured into the arena for later frames and calls. Kept
        traces fill at most `trace_keep` of the trace region; the least recently replayed decode spans make room."""
        if self._arena is None:
            self._arena = _TraceArena(self.device, TRACE_ARENA_BYTES)
        free, total = self._trace_room()
        need = max((held[2] for held in self._kept.values()), default=16 << 20)
        used = sum(held[2] for held in self._kept.values())
        for old in [k for k in self._kept if k[0] == "decode"]:
            if used + need <= self.trace_keep * total and need <= free:
                break
            trace_id, _, size = self._kept.pop(old)
            ttnn.release_trace(self.device, trace_id)
            used, free = used - size, free + size
        trace_id, moved = self._arena.capture(fn, *args, **kwargs)
        if moved:
            ttnn.release_trace(self.device, trace_id)
            self.release_traces()
            return
        self._kept[key] = (trace_id, signature, free - self._trace_room()[0])

    def _decode_keeper(self, batch):
        """`after` for `text.warm_decode_spans`: keeps the decode step of the span just warmed as a traced frame loop
        keeps it the first time it reaches the span, under the cache layout that loop keys it by, so a later call
        with this layout captures none. (A step at the capacity's span writes the shared prefix out, which changes
        the layout: no frame loop keeps that span.)"""
        bufs = self._loop_bufs[batch]
        embeds, hidden = bufs["into"][1], bufs["hidden"]
        layout = self.text.decode_layout(batch)

        def keep(position):
            span = self.text.decode_inputs(batch, position)
            if (layout, span) not in self.text._warm_steps:
                return
            key = ("decode", layout, span)
            sig = self.text.decode_signature() + (embeds.buffer_address(), hidden.buffer_address())
            if self._kept_trace(key, sig) is None:
                self._keep(key, sig, self.text.decode_body, embeds, out=hidden)

        return keep

    def _frame_loop(self, llm_hidden, x0_tt, cfg_tt, prompt_len, max_frames, live_rows, collect, traced, stream=None):
        """The audio frames, from the prefill's hidden state until every row stopped or `max_frames`:
        `(frames, diagnostics, finished_flag, live_frames, position, stop_reason)`. `stream(frames,
        finished_flag, live_frames)` runs once the frames reach each streaming point.

        THE LOOP REPLAYS TRACES when `traced`. Dispatched op by op, a frame costs the host ~65 ms for
        the device's ~37 ms; replayed, it costs the device's. Every tensor one part of a frame hands
        another sits in a buffer kept for this batch (`_loop_buffers`) -- the hidden state, the frame's
        noise, the guidance weight, its codes and their embedding, the stop flags, every frame's codes --
        and the decode step's position goes in through `decode_inputs`, so one trace of the acoustic
        frame and one of the decode step per attention span serve every frame of every call. A trace
        is replayed only against the buffers it was captured with (its signature: their addresses).

        A part is captured, into the arena (`_TraceArena`), right after it ran there eagerly for the
        frame at hand: the C++ kernels key their programs on buffer addresses and a capture cannot
        build a program. A decode span no eager step has run yet for this cache layout runs eagerly,
        outside the arena, so whatever it allocates for itself is never an arena intermediate.
        """
        batch = int(llm_hidden.shape[0])
        layout = self.text.decode_layout(batch)
        frames, diagnostics = [], []
        position = prompt_len
        stop_reason = f"max_frames={max_frames}"
        if traced:
            bufs = self._loop_buffers(batch, llm_hidden, x0_tt[0], cfg_tt, max_frames)
            hidden, x0, cfg, finished_flag, live_frames = (bufs[k] for k in ("hidden", "x0", "cfg", "finished", "live"))
            into, pool = bufs["into"], bufs["frames"]
            ttnn.copy(cfg_tt, cfg)
            ttnn.copy(bufs["zeros"], finished_flag)
            ttnn.copy(bufs["zeros"], live_frames)
            head_key = ("head", batch)
            head_sig = tuple(t.buffer_address() for t in (hidden, x0, cfg, finished_flag, live_frames, *into))
        else:
            finished_flag = ttnn.zeros([batch, 1], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
            live_frames = ttnn.zeros([batch, 1], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
            hidden = _buffer_like(llm_hidden, self.device)
            x0, cfg = _buffer_like(x0_tt[0], self.device), cfg_tt
        ttnn.copy(llm_hidden, hidden)
        if live_rows is None:
            reason = f"every row emitted end_audio (id {self.stop_token_id}) at frame {{}}"
        else:
            reason = f"the {live_rows} live rows emitted end_audio (id {self.stop_token_id}) at frame {{}}"

        def rows_finished():
            # Has every row emitted the stop token yet? ONE scalar crosses to the host per frame, straight off
            # the 0-d reduction, and it is LOOP CONTROL -- not a token feed. Indexing the flag on the host
            # instead (`[0]`, `.to(bool)`) fires `aten.select` / `aten._to_copy` inside the forward. With
            # `live_rows` only those rows are waited for.
            done = finished_flag if live_rows is None else ttnn.logical_or(finished_flag, self._idle_rows[live_rows])
            return ttnn.sum(done, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        pending = None  # traced: the event ending the previous frame's stop-count read, its cache fill, its index
        try:
            for step in range(max_frames):
                if traced:
                    ttnn.copy(finished_flag, bufs["finished_was"])
                    ttnn.copy(live_frames, bufs["live_was"])
                ttnn.copy(x0_tt[step], x0)
                # --- acoustic: one frame of 37 codes from this hidden state
                probe = {} if collect else None
                head = (hidden, x0, cfg, finished_flag, live_frames)
                if not traced:
                    codes, embeds = self._frame_head(*head, probe=probe)
                    self._head_specs = (_spec(codes), _spec(embeds))
                    kept = _buffer_like(codes, self.device)
                else:
                    trace_id = self._kept_trace(head_key, head_sig)
                    if trace_id is not None:
                        ttnn.execute_trace(self.device, trace_id, cq_id=0, blocking=False)
                    else:
                        self._keep(head_key, head_sig, self._frame_head, *head, into=into)
                    codes, embeds = into
                    kept = pool[step]
                ttnn.copy(codes, kept)
                frames.append(kept)
                if collect:
                    diagnostics.append(
                        {
                            "llm_hidden": ttnn.to_torch(hidden).to(torch.float32).clone(),
                            "x_final": ttnn.to_torch(probe["x_final"]).to(torch.float32).clone(),
                            "semantic_logits": ttnn.to_torch(probe["semantic_logits"]).to(torch.float32).clone(),
                        }
                    )
                if pending is not None:
                    # TRACED, THE STOP TEST IS READ ONE FRAME LATE, while this frame runs, so the device never
                    # waits on the host. If every row had stopped, this frame ran past the end: it is dropped and
                    # the flags are put back as the previous frame left them.
                    event, filled, at = pending
                    pending = None
                    ttnn.event_synchronize(event)
                    if int(ttnn.to_torch(bufs["count"])) >= batch:
                        frames.pop()
                        ttnn.copy(bufs["finished_was"], finished_flag)
                        ttnn.copy(bufs["live_was"], live_frames)
                        stop_reason, self.text.filled, position = reason.format(at), filled, position - 1
                        break

                # --- feed the frame back: one more decode step against the resident KV cache makes the
                #     next hidden state. It is queued BEFORE the stop test reads back, so the device has
                #     it while the host waits; after the frame every row stopped at, it is never read.
                last = step + 1 == max_frames
                filled = self.text.filled
                if not last:
                    span = self.text.decode_span(position)
                    if traced and (layout, span) in self.text._warm_steps:
                        self.text.decode_inputs(batch, position)
                        key = ("decode", layout, span)
                        sig = self.text.decode_signature() + (embeds.buffer_address(), hidden.buffer_address())
                        trace_id = self._kept_trace(key, sig)
                        if trace_id is not None:
                            ttnn.execute_trace(self.device, trace_id, cq_id=0, blocking=False)
                        else:
                            self._keep(key, sig, self.text.decode_body, embeds, out=hidden)
                    else:
                        self.text.decode_step(embeds, position, out=hidden)

                count = rows_finished()
                if traced and not last:
                    # A blocking read would drain the queue, the next frame's acoustic head with it, and leave
                    # the device idle while the host queues the decode step after it.
                    held = bufs.get("count")
                    if held is None:
                        bufs["count"] = ttnn.from_device(count)
                    else:
                        ttnn.copy_device_to_host_tensor(count, held, blocking=False)
                    pending = (ttnn.record_event(self.device), filled, step)
                elif int(ttnn.to_torch(count)) >= batch:
                    stop_reason = reason.format(step)
                    self.text.filled = filled
                    break
                if last:
                    break
                n = len(frames)
                if stream is not None and (
                    n in STREAM_POINTS or (n > STREAM_POINTS[-1] and (n - STREAM_POINTS[-1]) % STREAM_EVERY_FRAMES == 0)
                ):
                    stream(frames, finished_flag, live_frames)
                position += 1
        finally:
            if traced:
                # A host tensor a read went into stays pinned until it is freed; one still pinned when the
                # device closes hangs `close_device`.
                bufs.pop("count", None)
            if self.trace_keep <= 0 or not self._trace_room()[1]:
                self.release_traces()
        if not traced and not collect:
            self._warm_heads.add((batch, live_rows is None))
        return frames, diagnostics, finished_flag, live_frames, position, stop_reason

    def _vocode_length(self, n_frames):
        """The bucket length `n_frames` frames reach the codec at."""
        return max(n_frames, min(-(-n_frames // VOCODE_BUCKET) * VOCODE_BUCKET, self.vocode.max_frames))

    def _vocode_bucketed(self, framed):
        """`[B, 37, 1]` frames -> (their codes at the bucket length, the codec's waveform for them)."""
        framed = framed + framed[-1:] * (self._vocode_length(len(framed)) - len(framed))
        # `ttnn.concat` of a single tensor is not worth asking for: a run that stops on the very
        # first frame is legal (every row emitting end_audio immediately) and must not crash here.
        codes_all = framed[0] if len(framed) == 1 else ttnn.concat(framed, dim=-1)
        return codes_all, self.vocode.decode(codes_all)

    # ---- Call 2: text continuation -----------------------------------------------------

    def run_text_continuation(self, input_ids=None):
        """Teacher-forced causal-LM continuation over the whole-stack bodies and the graduated LM head.

        One forward over the real text; `logits[:, s]` is the next-token distribution after tokens
        `0..s` and `next_tokens[:, s]` its greedy pick (argmax on device).
        """
        if self.continuation is None:
            raise RuntimeError("pipeline was built without the text_continuation head")
        if input_ids is None:
            input_ids, _ = common.build_batch_inputs(batch=self.batch, seq_len=common.full_prompt_len(self.batch))
        batch = int(input_ids.shape[0])

        ids_tt = self.prepare_prompt(input_ids)
        picks, logits = self.continuation.score(ids_tt)
        return {
            "input_ids": input_ids,
            "next_tokens": ttnn.to_torch(picks).to(torch.int64).reshape(batch, -1),
            "logits": ttnn.to_torch(logits).to(torch.float32),
            "batch": batch,
        }

    # ------------------------------------------------------------------------------------
    # Trace contract -- one set of hooks per stage in PIPELINE_STAGES
    # ------------------------------------------------------------------------------------
    #
    # Each stage pins its VARIABLE dim (the sequence axis) to a fixed capacity C and pre-uploads
    # the padded input plus every shape-dependent constant into PERSISTENT device buffers OUTSIDE
    # the trace. The constant VALUES come from the HF reference itself, so they match the golden
    # exactly rather than being re-derived. `<stage>_trace_step()` is then one host-op-free
    # forward at the fixed shape that reads ONLY those buffers.

    def _reference_rope(self, capacity: int):
        """`(cos, sin)` for positions 0..C from the reference's OWN `rotary_emb`.

        Taking the values from the reference rather than re-deriving `inv_freq` is what keeps the
        traced constants bit-equal to the golden -- this checkpoint's `rope_theta` is 1e6 and the
        4.x/5.x spelling difference silently lands a re-derivation at 1e4.
        """
        rotary = self.reference_model.model.rotary_emb
        positions = torch.arange(capacity, dtype=torch.long).unsqueeze(0)
        probe = torch.zeros(1, capacity, 1, dtype=torch.float32)
        with torch.no_grad():
            cos, sin = rotary(probe, positions)
        return cos, sin

    def _reference_causal_mask(self, capacity: int, real_len: int, batch: int):
        """An additive causal mask that ALSO blocks the pad, so `[0:real_len]` is unchanged."""
        mask = torch.zeros(batch, 1, capacity, capacity, dtype=torch.float32)
        causal = torch.ones(capacity, capacity, dtype=torch.bool).triu(1)
        mask.masked_fill_(causal, float("-inf"))
        if real_len < capacity:
            mask[:, :, :, real_len:] = float("-inf")
        return mask

    # -- prefill ------------------------------------------------------------------------

    def prefill_trace_inputs(self):
        """ZERO-ARG. Exactly the argument `prefill_trace_setup` takes.

        The STANDARD, model-agnostic seam the perf engine calls to obtain a stage's inputs with no
        per-model knowledge: all the model-specific assembly lives here, behind this fixed name.
        The REAL speech request the e2e test and demo drive: the voiced prompt from the model's
        own tokenizer layout and Source A's preset voice embedding.
        """
        input_ids, audio_mask, voice_embedding, _ = self.speech_inputs()
        return {"input_ids": input_ids, "audio_mask": audio_mask, "voice_embedding": voice_embedding}

    def prefill_trace_setup(self, inputs):
        users = int(inputs["input_ids"].shape[0])
        input_ids = _fill_rows(inputs["input_ids"], self.rows)
        audio_mask = _fill_rows(inputs["audio_mask"], self.rows)
        batch, real_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        if real_len > self.trace_capacity:
            raise ValueError(f"prompt is {real_len} tokens, past the pinned capacity {self.trace_capacity}")
        # Captured at the request's own tile-rounded length (the bucket `prefill_voiced` pads to on
        # the untraced path); the pinned capacity is only the ceiling a bucket may reach.
        capacity = _tile_ceil(real_len)

        padded = torch.zeros(batch, capacity, dtype=input_ids.dtype)
        padded[:, :real_len] = input_ids
        mask = torch.zeros(batch, capacity, dtype=torch.bool)
        mask[:, :real_len] = audio_mask
        cos, sin = self._reference_rope(capacity)

        self._stage_buffers["prefill"] = {
            "ids": self.prepare_prompt(padded),
            "voice": self.stage_voice(mask, inputs["voice_embedding"], input_ids=input_ids),
            "positions": self._positions(0, capacity, batch),
            "cos": ttnn.from_torch(
                cos.reshape(1, 1, capacity, -1).contiguous(),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
            ),
            "sin": ttnn.from_torch(
                sin.reshape(1, 1, capacity, -1).contiguous(),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
            ),
            "mask": ttnn.from_torch(
                self._reference_causal_mask(capacity, real_len, batch),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
            ),
            "capacity": capacity,
            "real_len": real_len,
            "batch": users,
        }
        buf = self._stage_buffers["prefill"]
        # The voice's first prefill runs its prefix chain and keeps the prefix k/v; it runs HERE, so a captured
        # step reads that kept stash as every later request in the voice does, and never captures the keep itself.
        _, last = self.text.prefill_voiced(buf["ids"], buf["voice"], real_len=real_len, need_hidden=False)
        ttnn.deallocate(last)
        return buf

    def prefill_trace_step(self):
        buf = self._stage_buffers["prefill"]
        _, last = self.text.prefill_voiced(buf["ids"], buf["voice"], real_len=buf["real_len"], need_hidden=False)
        return last

    def prefill_trace_items(self):
        """B x C: the 26 blocks process every prompt token of every sample."""
        buf = self._stage_buffers.get("prefill")
        batch = buf["batch"] if buf else self.batch
        capacity = buf["capacity"] if buf else self.trace_capacity
        return int(batch) * int(capacity)

    # -- decode -------------------------------------------------------------------------

    def decode_trace_inputs(self):
        """ZERO-ARG. Same shape as `prefill_trace_inputs` -- the decode stage is SEEDED by a
        prefill of the same prompt, then steps one token."""
        return self.prefill_trace_inputs()

    def decode_prefill(self, inputs):
        """Seed the resident self-attention KV cache for the whole prompt.

        There is no cross-attention to seed: the reference is decoder-only
        (`is_encoder_decoder=False`), so this is the self-attn cache alone.
        """
        capacity = self.trace_capacity
        users = int(inputs["input_ids"].shape[0])
        input_ids = _fill_rows(inputs["input_ids"], self.rows)
        real_len = int(input_ids.shape[1])
        self.text.reset_cache()
        ids_tt = self.prepare_prompt(input_ids)
        voice = self.stage_voice(inputs["audio_mask"], inputs["voice_embedding"], input_ids=input_ids)
        # Contiguous 0..S-1 -- the rotary stub's float32 default branch; see run_text_to_speech.
        _, last = self.text.prefill_voiced(ids_tt, voice, need_hidden=False)
        self._stage_buffers["decode"] = {
            "llm_hidden": last,
            "position": real_len,
            "capacity": capacity,
            "batch": users,
            "real_len": real_len,
        }
        return self._stage_buffers["decode"]

    def decode_trace_setup(self, inputs):
        buf = self.decode_prefill(inputs)
        batch = self.rows
        # The step's input is an audio-token EMBEDDING, not a token id, so the persistent input
        # buffer is one frame's worth of codes put through the audio-token table OUTSIDE the
        # trace. Values come from the reference so the traced step matches the golden.
        frame = torch.full((batch, self.n_codebooks, 1), self.n_special, dtype=torch.int64)
        codes_tt = ttnn.from_torch(
            frame.to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device
        )
        buf["embeds"] = self.vocode.audio_token_embedding(codes_tt)
        return buf

    def decode_trace_step(self):
        buf = self._stage_buffers["decode"]
        return self.text.decode_step(buf["embeds"], buf["position"])

    def decode_trace_items(self):
        """B: one token per sample per step."""
        buf = self._stage_buffers.get("decode")
        return int(buf["batch"] if buf else self.batch)

    # -- acoustic ------------------------------------------------------------------------

    def acoustic_trace_inputs(self):
        """ZERO-ARG. The conditioning hidden state, assembled from the captured reference tensors.

        `_captured/flow_matching_audio_transformer/` holds the bring-up tool's own golden inputs
        for this section; its primary is the `[B, 3072]` backbone hidden state the stage is
        conditioned on. Falling back to the reference's real hidden state for this package's own
        prompts keeps the seam working when only `golden_cache_s0.pt` was captured.
        """
        batch = self.batch
        captured = None
        try:
            # `_captured/<comp>/golden_cache_s0.pt` is a dict with keys module/kwargs/primary/
            # golden; this component's kwargs are exactly (llm_hidden, x_t, t), captured at
            # batch 2.
            cache = common.captured_golden_cache("flow_matching_audio_transformer")
            kwargs = cache.get("kwargs") or {}
            if isinstance(kwargs.get("llm_hidden"), torch.Tensor):
                captured = kwargs
        except Exception:  # noqa: BLE001 - a missing or cleared capture falls back to the reference
            captured = None

        def _to_batch(tensor):
            """Tile the captured rows up to the pipeline's batch.

            The capture is batch 2 and this seam exists to hand the perf engine the stage's
            SHAPES, so repeating rows is correct here; the PCC gate is what drives 32 independent
            samples, and it builds its own inputs from the real tokenizer.
            """
            tensor = tensor.to(torch.float32)
            if tensor.shape[0] >= batch:
                return tensor[:batch]
            return tensor.repeat(-(-batch // tensor.shape[0]), 1)[:batch]

        if captured is not None:
            llm_hidden = _to_batch(captured["llm_hidden"])
            x0 = _to_batch(captured["x_t"])
        else:
            input_ids, _ = self.default_inputs()
            with torch.no_grad():
                llm_hidden = self.reference_model.model(input_ids=input_ids).last_hidden_state[:, -1]
            llm_hidden = llm_hidden.to(torch.float32)
            x0 = self.noise(1, batch=batch)[0]
        return {
            "llm_hidden": llm_hidden,
            "x0": x0,
            "cfg_alpha": torch.full((batch,), DEFAULT_CFG_ALPHA),
        }

    def acoustic_trace_setup(self, inputs):
        users = int(inputs["llm_hidden"].shape[0])
        llm_hidden, x0, cfg_alpha = (_fill_rows(inputs[k], self.rows) for k in ("llm_hidden", "x0", "cfg_alpha"))
        self._stage_buffers["acoustic"] = {
            "llm_hidden": ttnn.from_torch(
                llm_hidden.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device
            ),
            "x0": ttnn.from_torch(x0.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device),
            "cfg_alpha": ttnn.from_torch(
                cfg_alpha.reshape(-1, 1).contiguous(),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
            ),
            "batch": users,
        }
        return self._stage_buffers["acoustic"]

    def acoustic_trace_step(self):
        buf = self._stage_buffers["acoustic"]
        return self.acoustic.decode_frame(buf["llm_hidden"], buf["x0"], buf["cfg_alpha"])

    def acoustic_trace_items(self):
        """`n_decoding_steps * 2 * B * 3`.

        One `_trace_step` is one FULL frame, and the 3 acoustic blocks see 3 token rows per
        CFG-doubled batch per Euler step. Priced at 1 item this stage would be handed a compute
        roof ~1300x too small and then reported as memory-bound when it is compute-bound.
        """
        buf = self._stage_buffers.get("acoustic")
        batch = int(buf["batch"] if buf else self.batch)
        return int(self.acoustic.n_steps) * 2 * batch * 3

    # -- vocode --------------------------------------------------------------------------

    def vocode_trace_inputs(self):
        """ZERO-ARG. A `[B, 37, C]` block of real audio codes at the pinned frame capacity.

        Assembled from the reference: the backbone's hidden state for this package's own prompts,
        through the reference's acoustic sampler, tiled up to the capacity. These are the same
        HF-or-local golden inputs the e2e PCC test and the demo drive the stage with.
        """
        from models.demos.voxtral_4b_tts_2603.reference import golden

        capacity = self.vocode_capacity
        input_ids, _ = self.default_inputs()
        batch = int(input_ids.shape[0])
        x0 = self.noise(1, batch=batch)
        with torch.no_grad():
            llm_hidden = self.reference_model.model(input_ids=input_ids).last_hidden_state[:, -1]
            frame, _ = golden.acoustic_frame(
                self.reference_model, llm_hidden, x0[0], torch.full((batch,), DEFAULT_CFG_ALPHA)
            )
        codes = frame.unsqueeze(-1).repeat(1, 1, capacity)
        return {"codes": codes}

    def vocode_trace_setup(self, inputs):
        batch = int(inputs["codes"].shape[0])
        codes = _fill_rows(inputs["codes"], self.rows)
        frames = int(codes.shape[-1])
        capacity = self.vocode_capacity
        if frames > capacity:
            codes, frames = codes[:, :, :capacity], capacity
        if frames < capacity:
            # Held at the stage's FIXED trace capacity, last frame repeated into the tail. Built
            # by allocation + fill for the same reason as `default_inputs`; this runs OUTSIDE the
            # capture, where the contract puts the seeding of persistent buffers.
            padded = codes[:, :, -1:].repeat(1, 1, capacity)
            padded[:, :, :frames] = codes
            codes = padded
        self._stage_buffers["vocode"] = {
            "codes": ttnn.from_torch(
                codes.to(torch.int32).contiguous(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device
            ),
            "batch": batch,
            "capacity": capacity,
            "real_len": frames,
        }
        return self._stage_buffers["vocode"]

    def vocode_trace_step(self):
        return self.vocode.decode(self._stage_buffers["vocode"]["codes"])

    def vocode_trace_items(self):
        """`B * C * 8` -- the frame count at the decoder's OUTPUT rate.

        The four transformer groups process C, 2C, 4C and 8C frames (each transposed convolution
        doubles the rate), and 8C is what the last group and the output projection retire.
        Counting the C INPUT frames would undercount the repeated blocks by ~3.75x.
        """
        buf = self._stage_buffers.get("vocode")
        batch = int(buf["batch"] if buf else self.batch)
        capacity = int(buf["capacity"] if buf else self.vocode_capacity)
        return batch * capacity * 8


# ----------------------------------------------------------------------------------------
# The single build surface
# ----------------------------------------------------------------------------------------


def speech_inputs(texts=None, voice=None, batch=None):
    """THE REAL TTS INPUT, encoded exactly as the model's own tokenizer lays a speech request out.

    `[BOS] [BEGIN_AUDIO] [AUDIO]*N [NEXT_AUDIO_TEXT] <text> [REPEAT_AUDIO_TEXT] [BEGIN_AUDIO]`,
    with the `[AUDIO]` rows to be replaced by the speaker's voice embedding (Source A ships 20
    presets as `voice_embedding/<id>.pt`). Returns ``(input_ids, audio_mask, voice_embedding,
    texts)``, all host tensors -- this is ENCODING, done before the forward. Module-level so a
    caller can size the KV cache from the prompt BEFORE building the pipeline.
    """
    batch = common.DEFAULT_BATCH if batch is None else int(batch)
    texts = list(common.SPEECH_TEXTS[:batch]) if texts is None else list(texts)
    voice = common.DEFAULT_VOICE if voice is None else voice
    input_ids, audio_mask, emb = common.build_voice_prompt(texts, voice)
    return input_ids, audio_mask, emb, texts


def tts_kv_capacity(prompt_len: int, max_frames: int) -> int:
    """KV slots one speech request needs: the whole prompt plus one per frame, tile-rounded."""
    return _tile_ceil(int(prompt_len) + int(max_frames))


# Text tokens a speech request may carry beyond the voice block and its five control tokens; the
# package's 32 prompts use at most ~50.
TTS_TEXT_BUDGET = 96


def default_tts_kv_capacity(hf_model) -> int:
    """The resident KV size a build needs when no caller sized it: the LONGEST preset voice block
    (tekken.json's `voice_num_audio_tokens`), the text budget and the controls, plus the decode
    safety cap -- so the default build can serve any preset voice for the model's full horizon."""
    voices = common.available_voices()
    longest = max((int(v) for v in voices.values()), default=0)
    frames, _ = common.resolve_max_frames(hf_model)
    return tts_kv_capacity(longest + TTS_TEXT_BUDGET + 5, frames)


def trim_to_end(result) -> list:
    """Each row's waveform cut at its OWN end: the frames BEFORE the one that emitted `end_audio`.

    The decode loop runs until EVERY row has stopped, so the batch is as long as its longest
    sentence; a shorter row's samples past its own stop are what the model produced after it
    should have stopped, and are not part of that row's output.
    """
    per_frame = int(result["waveform"].shape[-1] // max(1, result["frames_decoded"]))
    rows = []
    for i, end in enumerate(result["end_frame"]):
        wav = result["waveform"][i].reshape(-1)
        if end >= 0:
            wav = wav[: int(end) * per_frame]
        rows.append(wav)
    return rows


def _resolve_depth(name, stage_override, default, full, floor, reason):
    """One stack's depth from (its own override, the global `layers`, its full depth).

    `None` means EVERY layer -- never 0, which a builder reads as a zero-layer model. A cap below
    the stack's floor is clamped UP and PRINTED: a capped build must stay a MODEL, not a fragment.
    """
    value = stage_override if stage_override is not None else default
    if value is None:
        return full
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name}_layers={value} is not a depth; None means every layer")
    if value < floor:
        print(f"[voxtral_4b_tts_2603] {name}: clamping layers {value} -> {floor} ({reason})")
        value = floor
    return min(value, full)


def build_pipeline(
    device,
    model=None,
    kv_capacity=None,
    layers=None,
    heads=None,
    prefill_layers=None,
    decode_layers=None,
    acoustic_layers=None,
    vocode_layers=None,
    batch=None,
    counter=None,
    **kwargs,
):
    """CONSTRUCT AND RETURN the resident pipeline object. Never runs the model.

    This is the SINGLE entry the perf harness, `trace_capture_selftest` and both demos use to
    obtain the object carrying `PIPELINE_STAGES` and the per-stage trace hooks. Returning a
    one-shot result instead would expose none of the hooks and make the trace engine skip the
    model entirely.

    `layers` is the DEFAULT depth for EVERY repeated block. Each stage that OWNS a stack also
    takes its own override, named after the stage:

        prefill_layers / decode_layers   the 26-layer text decoder (they SHARE it -- two phases of
                                         one stack, so setting both to different values is an
                                         error rather than a silent last-wins)
        acoustic_layers                  the 3 acoustic transformer blocks
        vocode_layers                    the codec's blocks-per-group (4 groups x 2)

    A single number cannot describe a three-section model: `optimize` sizes a coverage depth PER
    stack -- the smallest window in which every distinct op of that stack appears -- and those
    numbers differ. With one parameter the tool has nowhere to put the second, so it collapses
    them to the max and every section is profiled at the deepest one.

    Demo kwargs (text, texts, voice, prompt, language, out_dir, ...) are ACCEPTED AND IGNORED for
    call-signature compatibility: the resident build derives its shapes from the config, not a
    prompt.
    """
    from models.demos.voxtral_4b_tts_2603.tt import acoustic_stage
    from models.demos.voxtral_4b_tts_2603.tt import continuation as continuation_mod
    from models.demos.voxtral_4b_tts_2603.tt import text_stack, vocode_stage

    if prefill_layers is not None and decode_layers is not None and prefill_layers != decode_layers:
        raise ValueError(
            f"prefill_layers={prefill_layers} and decode_layers={decode_layers} disagree, but "
            "prefill and decode are two phases of ONE 26-layer stack -- set one of them"
        )

    hf_model = common.load_reference_model() if model is None else model
    counter = common.InvocationCounter() if counter is None else counter
    heads = tuple(TASK_HEADS) if heads is None else tuple(heads)
    for head in heads:
        if head not in TASK_HEADS:
            raise ValueError(f"unknown head {head!r}; known heads are {TASK_HEADS}")
    wanted = {section for head in heads for section in _HEAD_SECTIONS[head]}

    text_depth = _resolve_depth(
        "text",
        decode_layers if decode_layers is not None else prefill_layers,
        layers,
        full=len(hf_model.model.layers),
        floor=4,
        reason="the four interchangeable block kinds must all stay present, and the structural "
        "stack walk needs >= 3 same-typed members",
    )
    acoustic_depth = _resolve_depth(
        "acoustic",
        acoustic_layers,
        layers,
        full=len(hf_model.acoustic_transformer.layers),
        floor=3,
        reason="3 is both this stack's full depth and the structural-walk floor",
    )
    vocode_depth = _resolve_depth(
        "vocode",
        vocode_layers,
        layers,
        full=max(len(b.layers) for b in hf_model.audio_tokenizer.decoder_blocks if hasattr(b, "layers")),
        floor=1,
        reason="the cap is blocks-per-group; all four groups must survive because each carries a "
        "different sliding window (2/4/8/16)",
    )

    text = acoustic = vocode = cont = None
    if "text" in wanted and kv_capacity is None and "text_to_speech" in heads:
        kv_capacity = default_tts_kv_capacity(hf_model)
    if "text" in wanted:
        # SIZED FOR THE WORKLOAD, not for a constant. The resident cache was 64 prefill + 64
        # decode slots whatever the caller asked for, so a prompt longer than 64 -- which any
        # voice-conditioned prompt is, the voice block alone being 67-218 tokens -- refused to
        # prefill, and the codec's own 256-frame ceiling was unreachable at any prompt length.
        text = text_stack.build_text_stack(
            device, hf_model, layers=text_depth, counter=counter, kv_capacity=kv_capacity
        )
    if "acoustic" in wanted:
        acoustic = acoustic_stage.build_acoustic_stage(device, hf_model, layers=acoustic_depth, counter=counter)
    if "vocode" in wanted:
        vocode = vocode_stage.build_vocode_stage(device, hf_model, layers=vocode_depth, counter=counter)
    if "continuation" in wanted:
        cont = continuation_mod.build_continuation(device, hf_model, layers=text_depth, counter=counter)

    return VoxtralTTSPipeline(
        device,
        hf_model,
        text=text,
        acoustic=acoustic,
        vocode=vocode,
        continuation=cont,
        counter=counter,
        batch=batch,
    )


# ----------------------------------------------------------------------------------------
# Selftests -- MODULE-LEVEL, because the bring-up observers call them with no arguments
# ----------------------------------------------------------------------------------------
#
# `scripts/tt_hw_planner/_host_op_probe.py` and `_trace_capture_probe.py` import this module in a
# FRESH process with no device open and call these by name; a method on the pipeline class does
# not count. Opening a device is forbidden anywhere under `tt/`, so the opener lives in
# `device_session.py` at the demo root (only `tt/` is scanned) -- the same carve-out a
# `__main__` selftest gets.


def trace_capture_selftest(device=None, verbose: bool = True, pipe=None) -> bool:
    """Capture, replay and PCC-check ONE step of EACH stage in `PIPELINE_STAGES`.

    Stage traces must NOT co-reside: each is released before the next stage is captured. The
    trace region is sized from the LARGEST stage (prefill at the pinned C x 26 layers); if a
    capture overflows it, C is shrunk and the fallback is PRINTED, never silently dropped.
    """
    if device is None:
        from models.demos.voxtral_4b_tts_2603 import device_session

        with device_session.selftest_device() as opened:
            return trace_capture_selftest(opened, verbose=verbose, pipe=pipe)

    # REUSE THE CALLER'S PIPELINE WHEN THERE IS ONE. The weights are ~4.19 GB of the 4.25 GB of
    # DRAM, so building a second copy beside a caller's live one is an outright
    # `Out of Memory: Not enough space to allocate ... DRAM buffer`. The observers call this with
    # no pipeline and get their own build, as before.
    if pipe is None:
        pipe = build_pipeline(device)
    ok = True
    for stage in pipe.PIPELINE_STAGES:
        setup = getattr(pipe, f"{stage}_trace_setup")
        step = getattr(pipe, f"{stage}_trace_step")
        stage_inputs = getattr(pipe, f"{stage}_trace_inputs")
        items = getattr(pipe, f"{stage}_trace_items")

        setup(stage_inputs())
        reference = step()  # eager, outside the trace, as the comparison
        reference_host = ttnn.to_torch(reference).to(torch.float32).clone()

        trace_id = None
        try:
            trace_id = ttnn.begin_trace_capture(device, cq_id=0)
            captured = step()
            ttnn.end_trace_capture(device, trace_id, cq_id=0)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            replay = ttnn.to_torch(captured).to(torch.float32)
            score = common.pcc(replay, reference_host)
            stage_ok = score >= 0.99
            if verbose:
                print(f"[trace] {stage:9s} items={items():<8d} replay PCC={score:.6f} {'ok' if stage_ok else 'FAIL'}")
            ok = ok and stage_ok
        except Exception as exc:  # noqa: BLE001 - a capture failure is a reportable result
            print(f"[trace] {stage:9s} CAPTURE FAILED: {type(exc).__name__}: {exc}")
            ok = False
        finally:
            if trace_id is not None:
                ttnn.release_trace(device, trace_id)
    return ok


def host_op_selftest(device=None, pipe=None):
    """The AUTHORITATIVE fully-on-device check, for EVERY task head.

    Input ENCODING (tokenization) and the one-time weight build happen OUTSIDE the observed
    region; the model math -- encoded inputs to waveform / token ids, every stage including the
    prefix embedding and the on-device argmax -- happens INSIDE it. ttnn ops do not dispatch
    through torch, so a truly on-device forward fires ZERO host aten ops; any aten op inside is
    host compute that the ttnn-crossing checks cannot see.
    """
    from models.demos.voxtral_4b_tts_2603 import device_session
    from scripts.tt_hw_planner.host_op_observer import observe_host_ops, verdict

    # A CALLER THAT ALREADY HOLDS A DEVICE MUST NOT MAKE US OPEN A SECOND ONE. Opening one here
    # while a test fixture's is live raises `No MetalContext instance for context_id N` and leaves
    # the device needing a reset; the observers call this zero-arg in a fresh process, which is the
    # branch below.
    if device is None:
        with device_session.selftest_device() as opened:
            return host_op_selftest(opened, pipe=pipe)

    results = {}
    # One build serves both heads -- the weights are ~4.19 GB of 4.25 GB, so a per-head build
    # beside a caller's live pipeline is an out-of-memory, and running one head's entry point
    # exercises only that head's path either way.
    shared = pipe if pipe is not None else build_pipeline(device)
    for head in TASK_HEADS:
        # OUTSIDE: tokenize, fetch and stage the voice, draw the sampler's noise, build weights.
        max_frames = 2
        if head == "text_to_speech":
            input_ids, audio_mask, voice_embedding, _ = shared.speech_inputs()
            voice = shared.stage_voice(audio_mask, voice_embedding, input_ids=input_ids)
            x0 = shared.noise(max_frames)
        else:
            input_ids, _ = common.build_batch_inputs(batch=shared.batch)
        with observe_host_ops() as ops:
            # INSIDE: the model math only.
            if head == "text_to_speech":
                shared.run_text_to_speech(input_ids=input_ids, x0=x0, max_frames=max_frames, voice=voice)
            else:
                shared.run_text_continuation(input_ids=input_ids)
        results[head] = verdict(ops)
        print(f"[host-ops] {head}: {results[head]}")
    failing = {h: v for h, v in results.items() if not _verdict_ok(v)}
    if failing:
        return failing
    return results


def _verdict_ok(value) -> bool:
    """`host_op_observer.verdict()` reports `on_device`; anything else is not a verdict."""
    if isinstance(value, dict):
        return bool(value["on_device"])
    return bool(value)


if __name__ == "__main__":
    print("trace_capture_selftest ->", trace_capture_selftest())
    print("host_op_selftest ->", host_op_selftest())
