# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Transcribe a clip, or answer a question about it, with `mistralai/Voxtral-Mini-3B-2507` on one
Tenstorrent chip.

    python -m models.demos.hf_eager.voxtral_mini_3b_2507.demo.demo_transcribe --audio mlk.flac
    python -m models.demos.hf_eager.voxtral_mini_3b_2507.demo.demo_transcribe --audio bcn_weather.mp3 --language es
    python -m models.demos.hf_eager.voxtral_mini_3b_2507.demo.demo_transcribe --audio mlk.flac \
        --question "What is the main message of this speech?"

Decoding is greedy. The first run converts the weights to the device format and saves them (see
`tt/weight_cache.py`) and compiles the kernels; later runs load both from disk. `--repeat N` runs the
request N times in one process, to show the time of a request once its kernels are loaded.
"""
from __future__ import annotations

import argparse
import time

import ttnn
from models.demos.hf_eager.voxtral_mini_3b_2507.tt.voxtral_mini import (
    L1_SMALL_SIZE,
    TRACE_REGION_SIZE,
    VoxtralMini,
    load_audio,
)


def main():
    ap = argparse.ArgumentParser(description="Voxtral-Mini-3B speech transcription and audio Q&A on Tenstorrent")
    ap.add_argument("--audio", required=True, help="the clip: a file path or an http(s) URL (wav, flac, mp3, ogg)")
    ap.add_argument("--language", default="en", help="the transcript's language, e.g. en, es, fr (transcription only)")
    ap.add_argument("--question", default=None, help="answer this question about the audio instead of transcribing it")
    ap.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="the token limit (default: 12.5 per second of audio for a transcript, 512 for an answer)",
    )
    ap.add_argument("--repeat", type=int, default=1, help="run the request this many times")
    ap.add_argument("--device-id", type=int, default=0)
    args = ap.parse_args()

    start = time.perf_counter()
    device = ttnn.open_device(
        device_id=args.device_id, l1_small_size=L1_SMALL_SIZE, trace_region_size=TRACE_REGION_SIZE
    )
    voxtral = None
    try:
        voxtral = VoxtralMini(device)
        print(f"Model ready in {time.perf_counter() - start:.1f} s", flush=True)
        audio = load_audio(args.audio)
        for run in range(args.repeat):
            if args.question:
                out = voxtral.answer(audio, args.question, args.max_new_tokens)
            else:
                out = voxtral.transcribe(audio, args.language, args.max_new_tokens)
            if run == 0:
                print(("\nAnswer:\n" if args.question else "\nTranscript:\n") + out.text + "\n", flush=True)
            print(
                f"run {run + 1}: audio {out.audio_seconds:.1f} s, prompt {out.prompt_tokens} tokens, "
                f"{len(out.tokens)} tokens generated{'' if out.finished else ' (token limit)'}; "
                f"first token {out.first_token_seconds:.2f} s, decode {out.decode_tokens_per_second:.1f} tokens/s, "
                f"total {out.total_seconds:.2f} s",
                flush=True,
            )
    finally:
        if voxtral is not None:
            voxtral.close()
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
