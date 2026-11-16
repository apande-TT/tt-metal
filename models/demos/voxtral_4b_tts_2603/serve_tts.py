# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Minimal OpenAI-compatible /v1/audio/speech server for Voxtral-4B-TTS on Tenstorrent.

Wraps the model's OWN on-device TTS pipeline -- the same calls as demo_text_to_speech
(build_voice_prompt -> build_pipeline -> stage_voice -> run_text_to_speech -> trim_to_end) -- behind
an HTTP endpoint, because vLLM's text API cannot carry audio. Stdlib-only (no fastapi/uvicorn dep).

ARBITRARY INPUT AT BATCH 32. The model was tuned for batch 32 at ONE prompt width (the 18-token
SPEECH_TEXTS); any other width overflows the hand-placed L1. So the server keeps that exact shape:
each request is tokenized and split into <=18-token chunks, the chunks are fanned across the 32
rows (short chunks padded to 18, their pad columns closed in prefill AND decode, dummy rows filling
the batch to 32), one batch-32 forward runs per 32 chunks, and each request's chunk waveforms are
concatenated back in order. A forward stops once its real rows have emitted end_audio; the dummy
rows are not waited for. Every preset voice is served, by one pipeline whose KV cache is sized for
the longest voice's prompt.

CONCURRENT REQUESTS SHARE A BATCH. The main thread owns the device and runs every forward; the
HTTP threads only tokenize, queue their chunks and wait. Each forward takes up to 32 queued chunks,
from as many requests as are waiting and in whatever voices they asked for (each row carries its
own), so N concurrent requests cost about one batch wall instead of N. The default voice runs at
every length before the server answers, and every other prompt layout and the voice mix between the
first requests, after which no request compiles; SIGTERM or Ctrl-C finishes the running batch, fails
the queued ones and closes the device (a second Ctrl-C stops at once).

STREAMING, as vLLM-Omni serves it: `"stream": true` with `"response_format": "pcm"` returns raw 16-bit
mono PCM at 24 kHz in HTTP chunks while the batch runs (the pipeline's `on_audio`), a request's chunks
in order, ending as soon as the request's own rows have ended. Without `stream` the response is the
whole clip, as WAV (the default) or raw PCM.

    TT_METAL_HOME=... python -m models.demos.voxtral_4b_tts_2603.serve_tts --port 20000
    curl -s -X POST localhost:20000/v1/audio/speech -d '{"input":"Hello from Tenstorrent."}' -o out.wav
    curl -sN -X POST localhost:20000/v1/audio/speech -d '{"input":"Hello.","stream":true,"response_format":"pcm"}' -o out.pcm
"""

from __future__ import annotations

import argparse
import collections
import functools
import io
import json
import queue
import signal
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

import ttnn
from models.demos.voxtral_4b_tts_2603.tt import common, pipeline

# How `tt serve` starts this server (the package declares it as tt-model's http-server kind): the command
# with {host}/{port} placeholders, the log line printed once it serves, the device mesh it opens (device 0
# only) and the packages it needs.
SERVING_HTTP_COMMAND = [
    "python",
    "-m",
    "models.demos.voxtral_4b_tts_2603.serve_tts",
    "--host",
    "{host}",
    "--port",
    "{port}",
]
SERVING_HTTP_READY_LINE = "[serve_tts] ready"
SERVING_HTTP_MESH = "(1, 1)"
# What the server imports beyond tt-metal's own install (the reference loader, the tokenizer, the hub).
SERVING_HTTP_PACKAGES = ["transformers", "safetensors", "tiktoken", "huggingface_hub"]

_STATE: dict = {}

BATCH = int(common.DEFAULT_BATCH)  # 32 -- the tuned batch
WIDTH = 18  # the tuned body width (SPEECH_TEXTS); every chunk is padded to this
WARMUP_TEXT = "Hello from Tenstorrent."
WARMUP_FRAMES = 2  # frames a warm-up batch after the first runs: the prefill and one decode step
GATHER_S = 0.3  # how long an idle device waits for more requests to share a batch
RESPONSE_FORMATS = ("wav", "pcm")  # a streamed response is always pcm


def _init(device_id: int = 0) -> None:
    common.use_all_cpu_threads()
    hf = common.load_reference_model()
    mf, _prov = common.resolve_max_frames(hf)
    dev = ttnn.open_device(
        device_id=device_id,
        l1_small_size=24576,
        # Room to keep every voice's frame-loop traces at once (the pipeline keeps 3/4 of the region): five prompt
        # prefix sizes and the mixed-voice bank, 9 decode spans each, ~6 MB a trace -- 55 traces in ~330 MB, all
        # captured by the warm-up. In 200 MB, a voice whose traces were dropped for another's captured them again
        # (~0.4 s each).
        trace_region_size=512 * 1024 * 1024,
        num_command_queues=1,
    )
    tok = common.load_tokenizer(common.HF_MODEL_ID)
    # A filler body for the dummy rows that pad a partial batch up to 32 (its output is discarded).
    filler = tok.encode("Yes.", bos=False)[:WIDTH] or [0]
    _STATE.update(
        hf=hf, max_frames=mf, device=dev, tok=tok, filler=filler, pipe=None, sr=None, voices=servable_voices()
    )


def servable_voices() -> list:
    return sorted(common.available_voices())


def _pipe():
    """The batch-32 pipeline, built once, its KV cache sized for the longest voice's prompt
    (`[BOS] [BEGIN_AUDIO] voice [NEXT_AUDIO_TEXT] body [REPEAT_AUDIO_TEXT] [BEGIN_AUDIO]`)."""
    if _STATE["pipe"] is None:
        longest = max(common.available_voices().values()) + WIDTH + 5
        _STATE["pipe"] = pipeline.build_pipeline(
            _STATE["device"],
            model=_STATE["hf"],
            heads=("text_to_speech",),
            layers=None,
            batch=BATCH,
            kv_capacity=pipeline.tts_kv_capacity(longest, _STATE["max_frames"]),
        )
    return _STATE["pipe"]


def _pcm_bytes(samples) -> bytes:
    """16-bit little-endian mono PCM."""
    clipped = torch.clamp(torch.as_tensor(samples).reshape(-1).float(), -1.0, 1.0)
    return (clipped * 32767.0).to(torch.int16).numpy().tobytes()


def _wav_bytes(samples, sr) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as h:
        h.setnchannels(1)
        h.setsampwidth(2)
        h.setframerate(int(sr))
        h.writeframes(_pcm_bytes(samples))
    return buf.getvalue()


def _chunk_bodies(text: str):
    """Tokenize `text` and split into <=WIDTH-token bodies, on token boundaries.

    Token-boundary chunking is exact and never exceeds the tuned width; each chunk is one batch
    row, and a request's chunks are concatenated back in order after synthesis.
    """
    tok = _STATE["tok"]
    ids = tok.encode(text, bos=False)
    if not ids:
        ids = _STATE["filler"]
    return [ids[i : i + WIDTH] for i in range(0, len(ids), WIDTH)]


def _warmup_steps():
    """`(first, rest)`: what runs so that no request compiles or captures a trace. `first` runs before the
    server answers: the default voice's batch whole, with every decode attention span and every codec
    length. `rest` runs between requests, while none is queued: the tuned one-voice path once per prompt
    layout the presets bring (it follows the voice's tile-rounded prefix; the default voice's again, now
    with its frame loop traced), one batch of every voice at once, which also builds the voice bank every
    mixed batch reads, then every voice's prefill id split. Those batches stop after WARMUP_FRAMES, since
    past the prefill only the span differs, and they sweep it, keeping each span's decode trace."""
    warm = _chunk_bodies(WARMUP_TEXT)
    counts = common.available_voices()
    layouts = {}
    for voice in [common.DEFAULT_VOICE] + sorted(counts):
        layouts.setdefault(-(-(counts[voice] + 3) // ttnn.TILE_SIZE), voice)
    voices = sorted(counts)
    first = functools.partial(_run_batch, warm, [common.DEFAULT_VOICE] * len(warm), warm_decode=True, warm_vocode=True)
    batches = [(warm, [voice] * len(warm)) for voice in layouts.values()]
    batches.append(([warm[0]] * len(voices), voices))
    rest = [functools.partial(_run_batch, b, v, warm_decode=True, max_frames=WARMUP_FRAMES) for b, v in batches]
    return first, rest + [_warm_voice_ids]


def _stage(bodies, voices):
    """A batch's prompt `(input_ids, pad_mask)` and its staged voice, the bodies filled out to BATCH rows."""
    nreal = len(bodies)
    chunk = [list(b) for b in bodies] + [list(_STATE["filler"])] * (BATCH - nreal)  # dummy rows -> discarded
    row_voices = list(voices) + [voices[0]] * (BATCH - nreal)
    pipe = _pipe()
    if len(set(row_voices)) == 1:
        input_ids, audio_mask, emb, pad_mask = common.build_voice_prompt(
            ["x"] * BATCH, row_voices[0], bodies=chunk, pad=True, pad_to=WIDTH, return_pad_mask=True
        )
        return input_ids, pad_mask, pipe.stage_voice(audio_mask, emb, input_ids=input_ids)
    input_ids, pad_mask, embeddings = common.build_mixed_voice_prompt(row_voices, chunk, pad_to=WIDTH)
    return input_ids, pad_mask, pipe.stage_voices(input_ids, row_voices, embeddings)


def _warm_voice_ids():
    """Every preset's one-voice prompt through the prefill's id split, whose kernels follow the voice's
    exact prefix length, so a voice the layout batches did not run compiles nothing either."""
    warm = _chunk_bodies(WARMUP_TEXT)
    pipe = _pipe()
    for voice in sorted(common.available_voices()):
        input_ids, _, v = _stage(warm, [voice] * len(warm))
        pipe.text.warm_voice_ids(pipe.prepare_prompt(input_ids), v)


def _run_batch(bodies, voices, max_frames=None, on_audio=None, **warm):
    """ONE batch-32 forward over up to BATCH bodies, `voices[i]` speaking `bodies[i]`; one waveform
    per body, in order. Rows of one voice take the tuned shared-prefix path; mixed voices share the
    forward too, against the voice bank (`stage_voices`). `on_audio` streams the rows (the pipeline's);
    `warm` passes warm-up flags to the pipeline."""
    nreal = len(bodies)
    input_ids, pad_mask, v = _stage(bodies, voices)
    result = _pipe().run_text_to_speech(
        input_ids=input_ids,
        max_frames=_STATE["max_frames"] if max_frames is None else max_frames,
        voice=v,
        pad_mask=pad_mask,
        live_rows=nreal,
        on_audio=on_audio,
        **warm,
    )
    _STATE["sr"] = result["sampling_rate"]
    return pipeline.trim_to_end(result)[:nreal]


class _Request:
    """One /v1/audio/speech request: its chunks, the waveforms filled in as batches finish. A streaming
    request also queues its PCM (`pieces`) as it is made, its chunks in order, then `None`."""

    def __init__(self, bodies, voice, stream=False):
        self.bodies, self.voice = bodies, voice
        self.waves = [None] * len(bodies)
        self.left = len(bodies)
        self.error = None
        self.done = threading.Event()
        self.pieces = queue.Queue() if stream else None
        self._heard = [0] * len(bodies)  # each chunk's samples so far
        self._new = [[] for _ in bodies]  # each chunk's PCM not queued yet (a chunk waits for the ones before it)
        self._ended = [False] * len(bodies)
        self._at = 0  # the chunk being streamed

    def audio(self, i, samples, at, ended) -> None:
        """Chunk `i`'s samples from sample `at` on (to its end once `ended`): queue what is new, in chunk order.
        Called by the batcher thread only."""
        if self.pieces is None or self._at >= len(self.bodies):
            return
        if at <= self._heard[i] < at + len(samples):
            self._new[i].append(_pcm_bytes(samples[self._heard[i] - at :]))
            self._heard[i] = at + len(samples)
        self._ended[i] = self._ended[i] or ended
        while self._at < len(self.bodies):
            for piece in self._new[self._at]:
                self.pieces.put(piece)
            self._new[self._at] = []
            if not self._ended[self._at]:
                return
            self._at += 1
        self.pieces.put(None)

    def finish(self) -> None:
        """The last chunk is in (or the request failed): end the stream if it is still open."""
        if self.pieces is not None and self._at < len(self.bodies):
            self._at = len(self.bodies)
            self.pieces.put(None)


class _Batcher:
    """Opens the device and runs every forward, each over the queued chunks, on the thread that calls
    `run`: the main thread, because tt-metal's chip lock is released at exit by whichever thread
    exits, and only the thread that took it (the one that opened the device) may release it."""

    def __init__(self, device_id: int):
        self._device_id = device_id
        self._cv = threading.Condition()
        self._queue = collections.deque()  # (request, chunk index), in arrival order
        self._closing = False

    def stop(self) -> None:
        """Stop once the batch running now finishes (warm-up too): queued chunks fail, then `run`
        closes the device and returns. Does not wait; safe from a signal handler."""
        with self._cv:
            self._closing = True
            self._cv.notify_all()

    def submit(self, bodies, voice, stream=False) -> _Request:
        req = _Request(bodies, voice, stream=stream)
        with self._cv:
            self._queue.extend((req, i) for i in range(len(bodies)))
            self._cv.notify()
        return req

    def _take(self, wait=True):
        """Up to BATCH queued chunks, oldest first, whatever their voices (each row has its own);
        `[]` at once when none is queued and not `wait`."""
        with self._cv:
            while not self._queue and not self._closing:
                if not wait:
                    return []
                self._cv.wait()
            if self._closing:
                return None
            # Clients that start together arrive over a few hundred ms; let them fill one batch.
            deadline = time.time() + GATHER_S
            while len(self._queue) < BATCH and time.time() < deadline and not self._closing:
                self._cv.wait(deadline - time.time())
            picked = [self._queue.popleft() for _ in range(min(BATCH, len(self._queue)))]
        return picked

    def run(self, on_ready) -> None:
        """Open the device, warm up, call `on_ready`, then serve until `stop`; the device is closed on the way out."""
        try:
            _init(self._device_id)
            t0 = time.time()
            first, rest = _warmup_steps()
            first()
            print(f"[serve_tts] warm-up synthesis done in {time.time() - t0:.1f}s", flush=True)
            if not self._closing:
                on_ready()
                self._serve(rest)
        finally:
            with self._cv:
                left, self._closing = list(self._queue), True
                self._queue.clear()
            for req, _ in left:
                req.error = req.error or RuntimeError("the server is stopping")
                req.left -= 1
                if req.left == 0:
                    req.finish()
                    req.done.set()
            if _STATE.get("device") is not None:
                ttnn.close_device(_STATE.pop("device"))

    def _serve(self, warmups) -> None:
        """Run queued chunks until `stop`, and the `warmups` steps one at a time whenever none is queued."""
        warmups, t0 = collections.deque(warmups), time.time()
        while True:
            picked = self._take(wait=not warmups)
            if picked is None:
                return
            if not picked:
                warmups.popleft()()
                if not warmups:
                    print(
                        f"[serve_tts] background warm-up done in {time.time() - t0:.1f}s: every voice ready", flush=True
                    )
                continue
            streamed = any(req.pieces is not None for req, _ in picked)
            try:
                waves = _run_batch(
                    [req.bodies[i] for req, i in picked],
                    [req.voice for req, _ in picked],
                    on_audio=functools.partial(_stream_rows, picked) if streamed else None,
                )
            except Exception as e:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                waves, error = [None] * len(picked), e
            else:
                error = None
            for (req, i), w in zip(picked, waves):
                req.waves[i] = w
                req.error = req.error or error
                if w is not None:
                    req.audio(i, w.reshape(-1), 0, ended=True)
                req.left -= 1
                if req.left == 0:
                    req.finish()
                    req.done.set()


def _stream_rows(picked, piece, start_frame, end_frame, per_frame) -> None:
    """The pipeline's `on_audio` for one batch: each streaming request's new rows, a row cut at its own end."""
    for row, (req, i) in enumerate(picked):
        if req.pieces is not None:
            end = end_frame[row]
            samples = piece[row].reshape(-1)
            if end >= 0:
                samples = samples[: max(0, end - start_frame) * per_frame]
            req.audio(i, samples, start_frame * per_frame, ended=end >= 0)


def _synthesize(text: str, voice: str):
    """The whole clip's samples."""
    req = _STATE["batcher"].submit(_chunk_bodies(text), voice)
    req.done.wait()
    if req.error is not None:
        raise req.error
    return torch.cat([torch.as_tensor(w).reshape(-1).float() for w in req.waves]) if req.waves else torch.zeros(1)


class _Handler(BaseHTTPRequestHandler):
    # HTTP/1.1, for the chunked transfer a streamed response is sent with; every other response has a Content-Length.
    protocol_version = "HTTP/1.1"

    def _json(self, code: int, obj) -> None:
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": common.HF_MODEL_ID, "object": "model"}]})
        elif self.path.rstrip("/") in ("", "/health", "/healthz"):
            self._json(200, {"status": "ok"})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != "/v1/audio/speech":
            self.close_connection = True  # its body is never read
            self._json(404, {"error": "only POST /v1/audio/speech is supported"})
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            text = (body.get("input") or body.get("text") or "").strip()
            voice = body.get("voice") or common.DEFAULT_VOICE
            stream = bool(body.get("stream"))
            fmt = str(body.get("response_format") or ("pcm" if stream else "wav")).lower()
            if not text:
                self._json(400, {"error": "missing 'input'"})
                return
            if voice not in _STATE["voices"]:
                self._json(400, {"error": f"voice {voice!r} is not served; use one of {_STATE['voices']}"})
                return
            if fmt not in RESPONSE_FORMATS:
                self._json(
                    400, {"error": f"response_format {fmt!r} is not served; use one of {list(RESPONSE_FORMATS)}"}
                )
                return
            if stream and (fmt != "pcm" or str(body.get("stream_format") or "audio") != "audio"):
                self._json(400, {"error": "a streamed response is raw audio: use response_format 'pcm'"})
                return
        except Exception as e:  # noqa: BLE001
            self._json(400, {"error": f"bad request: {e}"})
            return
        if stream:
            self._stream(text, voice)
            return
        try:
            samples = _synthesize(text, voice)
            data = _wav_bytes(samples, _STATE["sr"] or 24000) if fmt == "wav" else _pcm_bytes(samples)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav" if fmt == "wav" else "audio/pcm")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            self._json(500, {"error": str(e)})

    def _stream(self, text: str, voice: str) -> None:
        """The request's PCM in HTTP chunks as the batch makes it; a failure mid-stream ends it early."""
        req = _STATE["batcher"].submit(_chunk_bodies(text), voice, stream=True)
        self.send_response(200)
        self.send_header("Content-Type", "audio/pcm")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            while (piece := req.pieces.get()) is not None:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        if req.error is not None:
            print(f"[serve_tts] a streamed request failed: {req.error}", flush=True)
            self.close_connection = True

    def log_message(self, *a) -> None:  # quiet
        pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # A full batch is 32 clients at once; socketserver's default backlog of 5 resets the rest.
    request_queue_size = 128


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Voxtral-4B-TTS OpenAI /v1/audio/speech server (TTNN)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=20000)
    ap.add_argument("--device-id", type=int, default=0)
    args = ap.parse_args(argv)
    print("[serve_tts] loading model + opening device (first start compiles kernels)…", flush=True)
    # ttnn/tt-metal is not thread-safe and the device is bound to the thread that opened it, so the
    # main thread opens it, runs every forward and closes it; the HTTP threads never touch ttnn.
    batcher = _STATE["batcher"] = _Batcher(args.device_id)
    # `tt model stop` / `docker stop` send SIGTERM, which the container's PID 1 would otherwise ignore
    # until it is killed, leaving the chip to be reset.
    signal.signal(signal.SIGTERM, lambda signum, frame: batcher.stop())

    def _on_ctrl_c(signum, frame):
        signal.signal(signal.SIGINT, signal.default_int_handler)
        print("[serve_tts] stopping after the running batch; Ctrl-C again to stop at once", flush=True)
        batcher.stop()

    # A server started with SIGINT ignored (a background job) keeps ignoring it.
    if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:
        signal.signal(signal.SIGINT, _on_ctrl_c)

    def _on_ready():
        server = _STATE["server"] = _Server((args.host, args.port), _Handler)
        threading.Thread(target=server.serve_forever, name="http", daemon=True).start()
        print(
            f"{SERVING_HTTP_READY_LINE} — POST http://{args.host}:{args.port}/v1/audio/speech  body {{'input': '…'}}",
            flush=True,
        )

    try:
        batcher.run(_on_ready)
    finally:
        if _STATE.get("server") is not None:
            _STATE["server"].shutdown()
            _STATE["server"].server_close()
    print("[serve_tts] stopped: device closed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
