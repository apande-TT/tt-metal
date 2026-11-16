# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible audio server for `mistralai/Voxtral-Mini-3B-2507` on one Tenstorrent chip.

Serves the resident on-device model (`tt/voxtral_mini.py`) behind the two OpenAI endpoints an
audio-input model answers:

    POST /v1/audio/transcriptions   multipart form: file=<wav/flac/mp3/ogg>, language (optional;
                                    the model detects it when absent), response_format json | text
    POST /v1/chat/completions       messages whose user content mixes {"type": "text"} parts with
                                    {"type": "input_audio", "input_audio": {"data": <base64 file>}}
                                    or {"type": "audio_url", "audio_url": {"url": <http(s) or data: URL>}}
    GET  /v1/models, /health

Decoding is greedy (temperature and top_p are ignored) and one request runs at a time, in arrival
order: the model decodes a single sequence. A transcript may run to 12.5 tokens per second of audio; an
answer to `max_tokens` (default 512). The audio, the prompt and the output share the 32,768-token context:
a prompt longer than it, or a transcript that does not fit in it, is answered with HTTP 400 (which limits
a transcription to about 30 minutes of audio and a question to about 40). Warm-up requests compile the
common prompt sizes before the server answers.
SIGTERM or Ctrl-C finishes the running request, fails the queued ones and closes the device (a
second Ctrl-C stops at once).

    python -m models.demos.hf_eager.voxtral_mini_3b_2507.serve --port 8000
    curl -s localhost:8000/v1/audio/transcriptions -F file=@mlk.flac -F language=en
"""
from __future__ import annotations

import argparse
import base64
import email.parser
import email.policy
import json
import queue
import signal
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import ttnn
from models.demos.hf_eager.voxtral_mini_3b_2507.tt.voxtral_mini import (
    L1_SMALL_SIZE,
    MAX_CONTEXT,
    SAMPLE_RATE,
    TRACE_REGION_SIZE,
    VoxtralMini,
    load_audio,
    wav_base64,
)

# How `tt serve` starts this server (the package declares it as tt-model's http-server kind): the command
# with {host}/{port} placeholders, the log line printed once it serves, the device mesh it opens (device 0
# only) and the packages it needs.
SERVING_HTTP_COMMAND = [
    "python",
    "-m",
    "models.demos.hf_eager.voxtral_mini_3b_2507.serve",
    "--host",
    "{host}",
    "--port",
    "{port}",
]
SERVING_HTTP_READY_LINE = "[voxtral-mini] ready"
SERVING_HTTP_MESH = "(1, 1)"
# What the server imports beyond tt-metal's own install (the processor and its formats, the audio decoders).
SERVING_HTTP_PACKAGES = [
    "transformers",
    "huggingface_hub",
    "mistral_common",
    "pydantic_extra_types",
    "pycountry",
    "soundfile",
    "soxr",
]

MODEL_ID = "mistralai/Voxtral-Mini-3B-2507"
WARMUP_SECONDS = 2.0


class _BadRequest(ValueError):
    pass


class _Job:
    def __init__(self, fn):
        self.fn = fn
        self.done = threading.Event()
        self.value = None
        self.error = None


class _Worker:
    """Opens the device and runs every request on the thread that calls `run`: the main thread,
    because tt-metal's chip lock is released at exit by whichever thread exits, and only the thread
    that took it (the one that opened the device) may release it."""

    def __init__(self, device_id: int):
        self._device_id = device_id
        self._jobs = queue.Queue()
        self._closing = threading.Event()

    def stop(self) -> None:
        """Stop once the running request (or the warm-up) finishes; does not wait, safe from a signal handler."""
        self._closing.set()
        self._jobs.put(None)

    def submit(self, fn):
        """Run `fn(model)` on the device thread and return its value; raises what it raised."""
        job = _Job(fn)
        if self._closing.is_set():
            raise RuntimeError("the server is stopping")
        self._jobs.put(job)
        job.done.wait()
        if job.error is not None:
            raise job.error
        return job.value

    def run(self, on_ready) -> None:
        device = ttnn.open_device(
            device_id=self._device_id, l1_small_size=L1_SMALL_SIZE, trace_region_size=TRACE_REGION_SIZE
        )
        model = None
        try:
            start = time.time()
            model = VoxtralMini(device, defer_weights=True)
            print(f"[voxtral-mini] model built in {time.time() - start:.1f}s", flush=True)
            if self._closing.is_set():
                return
            start = time.time()
            # The prefill compiles once per prompt bucket: warm the buckets of a transcription of up to
            # 30 s, of a question about up to 30 s of audio, and of a short text chat. Its outputs are
            # discarded, so it runs while a first start is still packing weights.
            silence = np.zeros(int(WARMUP_SECONDS * SAMPLE_RATE), dtype=np.float32)
            model.transcribe(silence, "en", 4)
            model.answer(silence, "What is the main message of this speech?", 2)
            model.chat([{"role": "user", "content": [{"type": "text", "text": "Hello"}]}], 2)
            model.wait_for_weights()
            print(f"[voxtral-mini] warm-up done in {time.time() - start:.1f}s", flush=True)
            if self._closing.is_set():
                return
            on_ready()
            while not self._closing.is_set():
                job = self._jobs.get()
                if job is None:
                    continue
                try:
                    job.value = job.fn(model)
                except Exception as e:  # noqa: BLE001
                    if not isinstance(e, ValueError):  # ValueError: a prompt longer than the context, answered 400
                        import traceback

                        traceback.print_exc()
                    job.error = e
                job.done.set()
        finally:
            self._closing.set()
            while True:
                try:
                    job = self._jobs.get_nowait()
                except queue.Empty:
                    break
                if job is not None:
                    job.error = RuntimeError("the server is stopping")
                    job.done.set()
            if model is not None:
                model.close()
            ttnn.close_device(device)


def _form_fields(content_type: str, body: bytes) -> dict:
    """multipart/form-data -> {name: bytes}, parsed with the stdlib email parser."""
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body
    )
    if not msg.is_multipart():
        raise _BadRequest("expected multipart/form-data with a 'file' field")
    return {
        part.get_param("name", header="content-disposition"): part.get_payload(decode=True) for part in msg.iter_parts()
    }


def _audio_part(part) -> tuple:
    """An OpenAI audio content part -> (16 kHz waveform, the chat template's base64 audio part)."""
    if part.get("type") == "input_audio":
        data = (part.get("input_audio") or {}).get("data")
        if not data:
            raise _BadRequest("input_audio needs 'data': the base64-encoded audio file")
        audio = load_audio(base64.b64decode(data))
    else:
        url = (part.get("audio_url") or {}).get("url") or ""
        if url.startswith("data:"):
            audio = load_audio(base64.b64decode(url.split(",", 1)[-1]))
        elif url.startswith(("http://", "https://")):
            audio = load_audio(url)
        else:
            raise _BadRequest("audio_url needs an http(s) or data: URL")
    return audio, {"type": "audio", "base64": wav_base64(audio)}


def _conversation(messages) -> tuple:
    """OpenAI chat messages -> (the processor's conversation, seconds of audio in it)."""
    conversation, seconds = [], 0.0
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if role not in ("user", "assistant"):
            raise _BadRequest(f"unsupported role {role!r}: Voxtral takes user and assistant turns, no system prompt")
        if isinstance(content, str):
            conversation.append(
                {"role": role, "content": content if role == "assistant" else [{"type": "text", "text": content}]}
            )
            continue
        parts = []
        for part in content or []:
            kind = part.get("type")
            if kind == "text":
                parts.append({"type": "text", "text": part.get("text", "")})
            elif kind in ("input_audio", "audio_url"):
                audio, chunk = _audio_part(part)
                seconds += len(audio) / SAMPLE_RATE
                parts.append(chunk)
            else:
                raise _BadRequest(f"unsupported content part type {kind!r}: use text, input_audio or audio_url")
        if role == "assistant":
            parts = " ".join(p["text"] for p in parts if p["type"] == "text")
        conversation.append({"role": role, "content": parts})
    if not conversation or conversation[-1]["role"] != "user":
        raise _BadRequest("the last message must be the user's")
    return conversation, seconds


class _Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/")
        if path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "mistralai"}]})
        elif path in ("", "/health"):
            self._json(200, {"status": "ok"})
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/")
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if path == "/v1/audio/transcriptions":
                self._transcription(body)
            elif path == "/v1/chat/completions":
                self._chat(body)
            else:
                self._json(404, {"error": {"message": "POST /v1/audio/transcriptions or /v1/chat/completions"}})
        except ValueError as e:  # a _BadRequest, or a prompt longer than the context
            self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        except Exception as e:  # noqa: BLE001
            self._json(503 if "stopping" in str(e) else 500, {"error": {"message": str(e)}})

    def _transcription(self, body: bytes) -> None:
        fields = _form_fields(self.headers.get("Content-Type", ""), body)
        if not fields.get("file"):
            raise _BadRequest("missing 'file': the audio file to transcribe")
        language = (fields.get("language") or b"").decode().strip() or None
        fmt = (fields.get("response_format") or b"json").decode().strip()
        if fmt not in ("json", "text"):
            raise _BadRequest("response_format must be json or text")
        try:
            audio = load_audio(fields["file"])
        except Exception as e:  # noqa: BLE001
            raise _BadRequest(f"could not decode the audio file: {e}") from e
        out = _WORKER.submit(lambda m: m.transcribe(audio, language))
        if not out.finished and out.prompt_tokens + len(out.tokens) >= MAX_CONTEXT:
            raise _BadRequest(
                f"the transcript did not fit in the {MAX_CONTEXT}-token context, which also holds the audio "
                f"(375 tokens per 30 s): transcribe up to about 30 minutes of audio per request"
            )
        if fmt == "text":
            self._send(200, out.text.encode(), "text/plain; charset=utf-8")
        else:
            self._json(200, {"text": out.text})

    def _chat(self, body: bytes) -> None:
        try:
            req = json.loads(body or b"{}")
        except json.JSONDecodeError as e:
            raise _BadRequest(f"the body is not JSON: {e}") from e
        if req.get("stream"):
            raise _BadRequest("stream is not supported")
        max_tokens = req.get("max_completion_tokens") or req.get("max_tokens")
        max_tokens = int(max_tokens) if max_tokens else None
        try:
            conversation, seconds = _conversation(req.get("messages") or [])
        except _BadRequest:
            raise
        except Exception as e:  # noqa: BLE001
            raise _BadRequest(f"could not read the messages: {e}") from e
        out = _WORKER.submit(lambda m: m.chat(conversation, max_tokens, seconds))
        n_in, n_out = out.prompt_tokens, len(out.tokens)
        self._json(
            200,
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": MODEL_ID,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": out.text},
                        "finish_reason": "stop" if out.finished else "length",
                    }
                ],
                "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out},
            },
        )

    def log_message(self, *a) -> None:  # quiet
        pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True


_WORKER: _Worker = None


def main(argv=None) -> int:
    global _WORKER
    ap = argparse.ArgumentParser(description="Voxtral-Mini-3B OpenAI audio server (TTNN)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device-id", type=int, default=0)
    args = ap.parse_args(argv)
    print("[voxtral-mini] loading the model and opening the device (the first start converts the weights)", flush=True)
    worker = _WORKER = _Worker(args.device_id)
    # `tt model stop` / `docker stop` send SIGTERM, which the container's PID 1 would otherwise ignore
    # until it is killed, leaving the chip to be reset.
    signal.signal(signal.SIGTERM, lambda signum, frame: worker.stop())

    def _on_ctrl_c(signum, frame):
        signal.signal(signal.SIGINT, signal.default_int_handler)
        print("[voxtral-mini] stopping after the running request; Ctrl-C again to stop at once", flush=True)
        worker.stop()

    # A server started with SIGINT ignored (a background job) keeps ignoring it.
    if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:
        signal.signal(signal.SIGINT, _on_ctrl_c)

    server = None

    def _on_ready():
        nonlocal server
        server = _Server((args.host, args.port), _Handler)
        threading.Thread(target=server.serve_forever, name="http", daemon=True).start()
        print(
            f"{SERVING_HTTP_READY_LINE}: http://{args.host}:{args.port}/v1/audio/transcriptions and /v1/chat/completions",
            flush=True,
        )

    try:
        worker.run(_on_ready)
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
    print("[voxtral-mini] stopped: device closed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
