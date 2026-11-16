# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for `mistralai/Voxtral-Mini-3B-2507`.

`test_e2e_voxtral` runs the chained component pipeline (`tt/pipeline.py`) on a
transcription request for real speech (the demo's MLK clip) and asserts:

  Gate 1 — every routed graduated stub is still the native TTNN body
           (LIVE _stubs/<name>.py == .last_good_native) and logged no CPU fallback.
  Gate 2 — all 7 graduated stubs are INVOKED on real device tensors.
  Gate 3 — e2e prefill last-token logits PCC vs the HF golden >= 0.95, and the
           TT greedy sequence matches model.generate() token-for-token
           (both capped to the same small horizon N).

`test_e2e_voxtral_mini` runs the resident model the demo and the server use
(`tt/voxtral_mini.py`: traced decode against a fixed KV cache) and asserts that
whole greedy outputs, end-of-sequence included, equal the HF bf16 reference's:
two transcriptions and an answer to a question about the audio, plus the first
40 tokens of a 3.4-minute transcription (a 2633-token prompt, long enough that
the prompt's K/V reach the resident cache one head at a time).

Speech, not a synthetic signal: on audio with no speech the model's next token
is a near tie (HF in fp32 and HF in bf16 diverge within 5 tokens on a tone), so
token equality there tests rounding rather than the port.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from models.common.utility_functions import comp_pcc
from models.demos.hf_eager.voxtral_mini_3b_2507.tt import pipeline as P
from models.demos.hf_eager.voxtral_mini_3b_2507.tt.voxtral_mini import (
    L1_SMALL_SIZE,
    TRACE_REGION_SIZE,
    VoxtralMini,
    load_audio,
    wav_base64,
)

PCC_TARGET = 0.95
N = int(os.environ.get("TT_E2E_MAX_NEW_TOKENS", "6"))
_DEMO_DIR = Path(__file__).resolve().parents[2]
_STUBS = _DEMO_DIR / "_stubs"
MLK = "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac"
BCN = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/bcn_weather.mp3"
OBAMA = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/obama.mp3"
QUESTION = "What is the main message of this speech?"


def _gate1_stubs_native():
    """LIVE stub == graduated .last_good_native (not rewritten to a torch fallback)."""
    for name in P.GRADUATED_STUBS:
        live = (_STUBS / f"{name}.py").read_bytes()
        grad = (_STUBS / f"{name}.py.last_good_native").read_bytes()
        assert live == grad, f"Gate 1: {name}.py drifted from its graduated .last_good_native"


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
def test_e2e_voxtral(device_params, device):
    _gate1_stubs_native()

    # route stub CPU-fallback logging to a fresh temp file (Gate 1 runtime check).
    fb_log = _DEMO_DIR / "_e2e_runtime_fallbacks.jsonl"
    if fb_log.exists():
        fb_log.unlink()
    os.environ["TT_HW_PLANNER_RUNTIME_FALLBACK_LOG"] = str(fb_log)

    model = P.load_hf_model()
    proc = P.load_processor()
    input_ids, input_features, n_audio, atid, prompt = P.build_inputs(proc, model, audio=load_audio(MLK))
    print(f"[e2e] input_ids={tuple(input_ids.shape)} n_audio_tokens={n_audio} audio_token_id={atid}", flush=True)

    # ---- HF golden (KV-cache; capped to N) ---- #
    with torch.no_grad():
        gen = model.generate(
            input_ids=input_ids,
            input_features=input_features.to(torch.bfloat16),
            max_new_tokens=N,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
        )
    hf_tokens = gen.sequences[0, input_ids.shape[1] :].tolist()
    hf_scores = [s[0].float() for s in gen.scores]  # scores[0] == prefill last-token logits

    # ---- TT pipeline (the shared chained forward; capped to the same N) ---- #
    pipe = P.VoxtralTTPipeline(device, model)
    out = pipe.run(input_ids, input_features, max_new_tokens=N)
    tt_tokens = out["tt_tokens"]

    # ---- Gate 2: every graduated stub invoked ---- #
    print(f"[e2e] invoked stubs = {sorted(out['invoked'])}", flush=True)
    print(f"[e2e] verified-equivalence PCC = " f"{ {k: round(v,5) for k,v in out['verify_pcc'].items()} }", flush=True)
    missing = set(P.GRADUATED_STUBS) - out["invoked"]
    assert not missing, f"Gate 2: graduated stubs NOT invoked in the pipeline: {sorted(missing)}"

    # ---- Gate 3: e2e PCC + token match ---- #
    _, prefill_pcc = comp_pcc(hf_scores[0], out["tt_step_logits"][0], PCC_TARGET)
    prefill_pcc = float(prefill_pcc)
    per_step = []
    for i in range(N):
        _, p = comp_pcc(hf_scores[i], out["tt_step_logits"][i], 0.0)
        per_step.append(float(p))
    token_match = sum(int(a == b) for a, b in zip(tt_tokens, hf_tokens))
    print(f"[e2e] HF tokens = {hf_tokens}", flush=True)
    print(f"[e2e] TT tokens = {tt_tokens}", flush=True)
    print(f"[e2e] per-step logits PCC = {[round(p,5) for p in per_step]}", flush=True)
    print(f"[e2e] token match = {token_match}/{N}", flush=True)

    # Gate 1 runtime: no stub fell back to torch during the run.
    fb_lines = fb_log.read_text().strip() if fb_log.exists() else ""
    assert not fb_lines, f"Gate 1: CPU fallback(s) logged during e2e run:\n{fb_lines}"

    # Always print the achieved e2e PCC on its own line, pass OR fail.
    print(f"e2e PCC={prefill_pcc}", flush=True)
    assert prefill_pcc >= PCC_TARGET, f"Gate 3: e2e prefill logits PCC {prefill_pcc} < {PCC_TARGET}"
    assert token_match == N, (
        f"Gate 3: TT greedy sequence {tt_tokens} != HF golden {hf_tokens} " f"({token_match}/{N} matched)"
    )


@pytest.mark.parametrize(
    "device_params", [{"l1_small_size": L1_SMALL_SIZE, "trace_region_size": TRACE_REGION_SIZE}], indirect=True
)
def test_e2e_voxtral_mini(device_params, device):
    model = P.load_hf_model()
    proc = P.load_processor()
    mlk, bcn, obama = load_audio(MLK), load_audio(BCN), load_audio(OBAMA)
    question = [
        {"role": "user", "content": [{"type": "audio", "base64": wav_base64(mlk)}, {"type": "text", "text": QUESTION}]}
    ]
    requests = {
        "mlk transcription (en)": (P.build_inputs(proc, model, audio=mlk, language="en")[:2], 256),
        "bcn_weather transcription (es)": (P.build_inputs(proc, model, audio=bcn, language="es")[:2], 256),
        "mlk question": (tuple(proc.apply_chat_template(question)[k] for k in ("input_ids", "input_features")), 256),
        "obama transcription (en), first 40 tokens": (P.build_inputs(proc, model, audio=obama, language="en")[:2], 40),
    }
    voxtral = VoxtralMini(device, model=model, processor=proc)
    try:
        failures = []
        for name, ((input_ids, input_features), max_new_tokens) in requests.items():
            with torch.no_grad():
                hf = model.generate(
                    input_ids=input_ids,
                    input_features=input_features.to(torch.bfloat16),
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            hf_tokens = hf[0, input_ids.shape[1] :].tolist()
            hf_finished = bool(hf_tokens) and hf_tokens[-1] in voxtral.eos_ids
            out = voxtral.generate(input_ids, input_features.to(torch.float32), max_new_tokens)
            same = out.tokens == hf_tokens[: len(hf_tokens) - hf_finished] and out.finished == hf_finished
            print(f"[e2e] {name}: {len(out.tokens)} tokens, ended: {out.finished}, equal to HF: {same}", flush=True)
            print(f"[e2e]   TT: {out.text!r}", flush=True)
            if not same:
                print(f"[e2e]   HF: {proc.tokenizer.decode(hf_tokens, skip_special_tokens=True)!r}", flush=True)
                failures.append(name)
        assert not failures, f"greedy output differs from the HF reference for: {failures}"
    finally:
        voxtral.close()
