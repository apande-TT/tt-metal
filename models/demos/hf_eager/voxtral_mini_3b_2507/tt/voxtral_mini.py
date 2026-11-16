# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Voxtral Mini on one Tenstorrent chip with its weights resident.

`VoxtralMini` builds the audio encoder, the multi-modal projector and the language model on the
device once (`weight_cache` makes later builds load the converted weights from disk), then serves any
number of requests. A request runs the encoder over each 30 s window of its audio, splices the audio
embeddings into the prompt at the audio placeholder tokens, runs the whole prompt through the decoder
into a preallocated KV cache and decodes greedily, one token per step against the cache, until end of
sequence. The decode step is captured as a trace on its first run and replayed for every later token.
Prompts are padded to a multiple of PREFILL_BUCKET tokens, so the prefill's programs are compiled once
per bucket rather than once per prompt length; a package ships them compiled for every bucket
(`kernel_pack`).

The same chain as `pipeline.VoxtralTTPipeline.run` (the components the PCC and e2e tests check), minus
that pipeline's per-call weight upload and its in-line reference checks.
"""
from __future__ import annotations

import base64
import dataclasses
import io
import time

import numpy as np
import torch

import ttnn
from models.demos.hf_eager.voxtral_mini_3b_2507.tt import pipeline as P
from models.demos.hf_eager.voxtral_mini_3b_2507.tt.weight_cache import cache_dir, cached_weights, fill

SAMPLE_RATE = 16000
L1_SMALL_SIZE = 24576  # the audio encoder's conv scratch
TRACE_REGION_SIZE = 64 << 20  # the captured decode step
MAX_CONTEXT = 32768  # the model's context; the resident KV cache holds this many positions (3.8 GB)
ANSWER_TOKENS = 512  # the default token limit of an answer (transcripts scale with the audio instead)
PREFILL_BUCKET = 128  # divides MAX_CONTEXT, so a padded prompt still fits the cache
WARMUP_SECONDS = 2.0  # the silence `warm_up` sends


def load_audio(source) -> np.ndarray:
    """A clip (file path, http(s) URL or the file's bytes; wav, flac, mp3 or ogg) as a 16 kHz mono
    float32 waveform."""
    import soundfile as sf

    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    elif str(source).startswith(("http://", "https://")):
        import urllib.request

        with urllib.request.urlopen(str(source)) as response:
            source = io.BytesIO(response.read())
    wav, sr = sf.read(source)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    if sr != SAMPLE_RATE:
        # librosa.resample's default, without librosa's import, which compiles numba code for about 7 s.
        import soxr

        wav = soxr.resample(wav, sr, SAMPLE_RATE, quality="HQ")
    return wav


def wav_base64(audio: np.ndarray) -> str:
    """A 16 kHz waveform as a base64 WAV file, the form the chat template takes audio in."""
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, SAMPLE_RATE, format="WAV")
    return base64.b64encode(buf.getvalue()).decode()


@dataclasses.dataclass
class Generation:
    text: str
    tokens: list
    prompt_tokens: int
    audio_seconds: float
    first_token_seconds: float  # request start to the first generated token: audio encoder + prefill
    total_seconds: float
    finished: bool  # ended with end of sequence, not at the token limit

    @property
    def decode_tokens_per_second(self) -> float:
        steps = len(self.tokens) - 1 + (1 if self.finished else 0)
        decode = self.total_seconds - self.first_token_seconds
        return steps / decode if steps > 0 and decode > 0 else 0.0


class VoxtralMini:
    def __init__(self, device, model=None, processor=None, max_context: int = MAX_CONTEXT, kernels=None):
        """`kernels`: a `kernel_pack.KernelPack`, whose programs for a prompt size are unpacked before the
        first prompt of that size."""
        self.device = device
        self.kernels = kernels
        self.model = model if model is not None else P.load_hf_model()
        self.processor = processor if processor is not None else P.load_processor()
        self._pending = []
        self.encoder = self._build("voxtral_encoder", self.model.audio_tower)
        self.projector = self._build("voxtral_multi_modal_projector", self.model.multi_modal_projector)
        self.lm = self._build("llama_for_causal_l_m", self.model.language_model)
        self.max_context = max_context
        cache_shape = (1, self.lm.num_kv_heads, max_context, self.lm.head_dim)
        self.k_cache, self.v_cache = (
            [
                ttnn.zeros(cache_shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
                for _ in range(self.lm.num_layers)
            ]
            for _ in range(2)
        )
        self._inputs = [
            ttnn.to_device(host, device) for host in self._decode_inputs(0, 0)
        ]  # token, position, RoPE cos, RoPE sin
        self._kv_shard = ttnn.create_sharded_memory_config(
            shape=(32, self.lm.head_dim),  # the kv heads, padded to one tile of rows
            core_grid=ttnn.CoreGrid(y=1, x=1),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self._trace = None
        grid = device.compute_with_storage_grid_size()
        self._cores = grid.x * grid.y
        cfg = self.model.config
        eos = getattr(cfg, "eos_token_id", None)
        if eos is None and hasattr(cfg, "text_config"):
            eos = getattr(cfg.text_config, "eos_token_id", None)
        self.eos_ids = set(eos) if isinstance(eos, (list, tuple)) else ({eos} if eos is not None else set())
        self.audio_token_id = cfg.audio_token_id
        self.audio_group = cfg.audio_config.intermediate_size  # 4 encoder frames per audio token
        # Before any run, even a discarded warm-up: what a run leaves on the device (the decode trace, and
        # the tensors allocated after it, which share its scratch space) depends on the tokens it generates.
        fill(self._pending)

    def _build(self, name, module):
        stub = P._load_stub(name)
        with cached_weights(cache_dir(self.model, stub), self._pending):
            return stub.build(self.device, module)

    # ---- requests ---- #
    def warm_up(self):
        """Run a transcription, a question and a chat on silence: compiles the programs of the prompt
        buckets they fill (a transcription of up to 30 s, a question about it, a short chat) and captures
        the decode trace."""
        silence = np.zeros(int(WARMUP_SECONDS * SAMPLE_RATE), dtype=np.float32)
        self.transcribe(silence, "en", 4)
        self.answer(silence, "What is the main message of this speech?", 2)
        self.chat([{"role": "user", "content": [{"type": "text", "text": "Hello"}]}], 2)

    def transcribe(
        self, audio: np.ndarray, language: str | None = "en", max_new_tokens: int | None = None
    ) -> Generation:
        """`language`: the transcript's language code, or None to let the model detect it. `max_new_tokens`
        defaults to the prompt's number of audio tokens (12.5 per second of audio, several times what speech
        needs), within the context."""
        inputs = self.processor.apply_transcription_request(
            audio=audio,
            model_id=P.HF_MODEL_ID,
            language=[language],
            sampling_rate=SAMPLE_RATE,
            format=["wav"],
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"]
        if max_new_tokens is None:
            room = self.max_context - int(input_ids.shape[1])
            max_new_tokens = max(1, min(int((input_ids == self.audio_token_id).sum()), room))
        return self.generate(input_ids, inputs["input_features"], max_new_tokens, len(audio) / SAMPLE_RATE)

    def answer(self, audio: np.ndarray, question: str, max_new_tokens: int | None = None) -> Generation:
        conversation = [
            {
                "role": "user",
                "content": [{"type": "audio", "base64": wav_base64(audio)}, {"type": "text", "text": question}],
            }
        ]
        return self.chat(conversation, max_new_tokens, len(audio) / SAMPLE_RATE)

    def chat(self, conversation, max_new_tokens: int | None = None, audio_seconds: float = 0.0) -> Generation:
        """`conversation`: the processor's chat format (user/assistant turns of text and audio parts).
        `max_new_tokens` defaults to ANSWER_TOKENS, within the context."""
        inputs = self.processor.apply_chat_template(conversation)
        return self.generate(inputs["input_ids"], inputs.get("input_features"), max_new_tokens, audio_seconds)

    # ---- the chain ---- #
    def _audio_embeds(self, input_features):
        """Encoder then projector over each 30 s window, concatenated in order: (windows * 375, 3072)."""
        out = []
        for i in range(int(input_features.shape[0])):
            hidden = P._tt_to_torch(self.encoder(P._to_tt(input_features[i : i + 1].to(torch.float32), self.device)))
            out.append(P._tt_to_torch(self.projector(P._to_tt(hidden.reshape(-1, self.audio_group), self.device))))
        return torch.cat(out)

    def _prompt_embeds(self, input_ids, input_features):
        """The prompt's token embeddings with the audio embeddings at the audio placeholders, on device,
        padded at the end to a multiple of PREFILL_BUCKET tokens."""
        length = int(input_ids.shape[1])
        input_ids = torch.nn.functional.pad(input_ids, (0, -(-length // PREFILL_BUCKET) * PREFILL_BUCKET - length))
        embeds = P._tt_to_torch(self.lm._apply_model_embed_tokens(P._to_tok_tt(input_ids, self.device)))
        embeds = embeds.reshape(1, input_ids.shape[1], -1)
        if input_features is not None:
            mask = (input_ids == self.audio_token_id).unsqueeze(-1)
            embeds.masked_scatter_(mask, self._audio_embeds(input_features).to(embeds.dtype))
        return P._to_tt(embeds, self.device)

    def _prefill(self, embeds, length: int):
        """Run the padded prompt through the decoder and copy its K/V into the resident cache; the logits
        at the prompt's last token, position `length - 1`. The padding cannot change the prompt's rows:
        attention is causal, and each decode step writes its position's K/V before attending up to it."""
        lm = self.lm
        lm.reset_kv_cache()
        x = ttnn.typecast(embeds, ttnn.float32)
        cos, sin = lm._rope_cos_sin(int(x.shape[1]))
        for i in range(lm.num_layers):
            x = lm._decoder_layer(i, x, None, cos, sin, capture=True)
        x = ttnn.slice(x, [0, length - 1, 0], [1, length, x.shape[2]])
        logits = lm._lin(lm._rms_norm(x, lm.w_model_norm), lm.w_lm_head_weight)
        for i in range(lm.num_layers):
            self._fill(self.k_cache[i], lm._kv_k[i])
            self._fill(self.v_cache[i], lm._kv_v[i])
        lm.reset_kv_cache()
        # Device tensors kept after the decode trace is captured share its scratch space; the per-length
        # RoPE tables the decoder keeps would be overwritten by the next replay.
        lm._rope.clear()
        return logits

    def _fill(self, cache, kv):
        """Copy the prompt's K or V, (1, kv heads, T, head_dim), into the cache's first T positions.

        `ttnn.fill_cache` splits the input's rows of tiles over the cores and each core writes its share
        to consecutive cache tiles, so a share that runs from one head into the next lands in the wrong
        rows (the next head's first rows are never written). It is exact while every core gets at most
        one row of tiles (prompts up to 416 tokens on 110 cores); longer prompts go one head at a time."""
        heads, length, head_dim = kv.shape[1], kv.shape[2], kv.shape[3]
        if heads * -(-length // 32) <= self._cores:
            ttnn.fill_cache(cache, kv, 0)
            return
        per_head = ttnn.reshape(cache, (heads, 1, cache.shape[2], head_dim))  # a view: same buffer
        for h in range(heads):
            part = ttnn.slice(kv, [0, h, 0, 0], [1, h + 1, length, head_dim])
            ttnn.fill_cache(per_head, part, h)
            ttnn.deallocate(part)

    def _rope_row(self, pos):
        """RoPE cos/sin at one position, (1, 1, 1, head_dim): row `pos` of the decoder's own table."""
        freqs = torch.tensor(float(pos), dtype=torch.float32) * self.lm._inv_freq
        emb = torch.cat((freqs, freqs)).reshape(1, 1, 1, -1)
        return emb.cos() * self.lm._attn_scaling, emb.sin() * self.lm._attn_scaling

    def _decode_inputs(self, token, pos):
        """Host tensors for the decode step's resident inputs: token, position, RoPE cos and sin."""
        cos, sin = self._rope_row(pos)
        return (
            ttnn.from_torch(
                torch.tensor([[token]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            ),
            ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
            ttnn.from_torch(cos, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
            ttnn.from_torch(sin, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
        )

    def _decode_ops(self):
        """One decode step from the resident inputs, against the resident cache: the next token, (1, 1)
        uint32. Every step has the same shapes and reads its position from the device, so the step is
        captured once as a trace and replayed for every token."""
        lm = self.lm
        token, pos, cos, sin = self._inputs
        x = ttnn.typecast(ttnn.to_layout(lm._apply_model_embed_tokens(token), ttnn.TILE_LAYOUT), ttnn.float32)
        for i in range(lm.num_layers):
            residual = x
            h = lm._rms_norm(x, lm.ln_input[i])
            qkv = ttnn.typecast(lm._lin(h, lm.w_qkv[i]), ttnn.bfloat16)
            qkv = ttnn.reshape(qkv, (1, 1, 1, qkv.shape[-1]))
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv, num_heads=lm.num_heads, num_kv_heads=lm.num_kv_heads, transpose_k_heads=False
            )
            q = ttnn.experimental.rotary_embedding_hf(q, cos, sin)  # (1, heads, 1, head_dim)
            k = ttnn.experimental.rotary_embedding_hf(k, cos, sin)
            for cache, new in ((self.k_cache[i], k), (self.v_cache[i], v)):
                # (1, batch 1, kv heads, head_dim), height-sharded on one core, as the cache update takes it
                new = ttnn.to_memory_config(ttnn.transpose(new, 1, 2), self._kv_shard)
                ttnn.experimental.paged_update_cache(cache, new, update_idxs_tensor=pos)
            attn = ttnn.transformer.scaled_dot_product_attention_decode(
                ttnn.transpose(q, 1, 2),  # (1, batch 1, heads, head_dim)
                self.k_cache[i],
                self.v_cache[i],
                cur_pos_tensor=pos,
                scale=lm.scaling,
                compute_kernel_config=lm.compute_kernel_config,
            )
            attn = ttnn.reshape(attn, (1, 1, lm.num_heads * lm.head_dim))
            attn = lm._lin(attn, getattr(lm, f"w_model_layers_{i}_self_attn_o_proj_weight"))
            x = ttnn.add(residual, ttnn.typecast(attn, ttnn.float32))

            residual = x
            h = lm._rms_norm(x, lm.ln_post[i])
            gate = ttnn.silu(
                ttnn.linear(
                    h,
                    getattr(lm, f"w_model_layers_{i}_mlp_gate_proj_weight"),
                    compute_kernel_config=lm.mm_compute_kernel_config,
                    dtype=lm.mlp_dtype,
                )
            )
            up = ttnn.linear(
                h,
                getattr(lm, f"w_model_layers_{i}_mlp_up_proj_weight"),
                compute_kernel_config=lm.mm_compute_kernel_config,
                dtype=lm.mlp_dtype,
            )
            h = lm._lin(ttnn.mul(gate, up, dtype=lm.mlp_dtype), getattr(lm, f"w_model_layers_{i}_mlp_down_proj_weight"))
            x = ttnn.add(residual, ttnn.typecast(h, ttnn.float32))
        logits = lm._lin(lm._rms_norm(x, lm.w_model_norm), lm.w_lm_head_weight)
        return P.VoxtralTTPipeline._next_token_on_device(lm, logits)

    def _decode_step(self, token: int, pos: int) -> int:
        """The token after `token`, which sits at position `pos`."""
        for host, resident in zip(self._decode_inputs(token, pos), self._inputs):
            ttnn.copy_host_to_device_tensor(host, resident)
        if self._trace is None:
            # The first step runs eagerly, compiling every op, then is captured; a tensor the encoder
            # creates on its first run must exist before the capture (see _prefill).
            if not getattr(self.encoder, "_conv_zero_cache", None):
                self._audio_embeds(torch.zeros(1, 128, 3000))
            nxt = int(P._tt_to_torch(self._decode_ops()).reshape(-1)[0])
            trace = ttnn.begin_trace_capture(self.device, cq_id=0)
            self._trace_out = self._decode_ops()
            ttnn.end_trace_capture(self.device, trace, cq_id=0)
            self._trace = trace
            return nxt
        ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
        return int(P._tt_to_torch(self._trace_out).reshape(-1)[0])

    def close(self):
        """Release the decode trace; call before closing the device."""
        if self._trace is not None:
            ttnn.release_trace(self.device, self._trace)
            self._trace = None

    def generate(
        self, input_ids, input_features, max_new_tokens: int | None = None, audio_seconds: float = 0.0
    ) -> Generation:
        start = time.perf_counter()
        prompt = int(input_ids.shape[1])
        if max_new_tokens is None:
            max_new_tokens = max(1, min(ANSWER_TOKENS, self.max_context - prompt))
        if prompt + max_new_tokens > self.max_context:
            raise ValueError(
                f"the prompt ({prompt} tokens, 375 per 30 s of audio) plus {max_new_tokens} new tokens "
                f"exceeds the {self.max_context}-token context"
            )
        if self.kernels:
            self.kernels.seed(-(-prompt // PREFILL_BUCKET) * PREFILL_BUCKET)
        logits = self._prefill(self._prompt_embeds(input_ids, input_features), prompt)
        token = int(P._tt_to_torch(P.VoxtralTTPipeline._next_token_on_device(self.lm, logits)).reshape(-1)[0])
        del logits
        first_token = time.perf_counter() - start
        tokens, finished = [], False
        while True:
            if token in self.eos_ids:
                finished = True
                break
            tokens.append(token)
            if len(tokens) == max_new_tokens:
                break
            token = self._decode_step(token, prompt + len(tokens) - 1)
        total = time.perf_counter() - start
        return Generation(
            text=self.processor.tokenizer.decode(tokens, skip_special_tokens=True),
            tokens=tokens,
            prompt_tokens=int(input_ids.shape[1]),
            audio_seconds=audio_seconds,
            first_token_seconds=first_token,
            total_seconds=total,
            finished=finished,
        )
