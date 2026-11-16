# Voxtral Mini 3B (2507) on Tenstorrent

[`mistralai/Voxtral-Mini-3B-2507`](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507) on one Tenstorrent
Blackhole chip: speech transcription in 8 languages, questions about audio, and text chat, with greedy decoding.
Voxtral Mini is a Whisper-style audio encoder, a multi-modal projector and a 3B Llama-style decoder; every stage
runs on the device.

## Run

From the tt-metal root, with tt-metal built and its Python environment active:

```bash
pip install -r models/demos/hf_eager/voxtral_mini_3b_2507/requirements.txt
M=models.demos.hf_eager.voxtral_mini_3b_2507
python -m $M.demo.demo_transcribe --audio https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac
python -m $M.demo.demo_transcribe --audio https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/bcn_weather.mp3 --language es
python -m $M.demo.demo_transcribe --audio https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac --question "What is the main message of this speech?"
python -m $M.serve --port 8000     # OpenAI-compatible server
```

`--audio` takes a file path or an http(s) URL (WAV, FLAC, MP3 or OGG, any sample rate). `--language` sets the
transcript's language; `--repeat N` runs the request N times in one process. On a board with several chips,
`export TT_VISIBLE_DEVICES=0 TT_MESH_GRAPH_DESC_PATH=$PWD/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto`
uses chip 0 alone.

The first run downloads the checkpoint (9.4 GB), converts the weights to the device format and compiles the
kernels; a prompt in a 128-token range not run before compiles that range's kernels (4 to 6 s). The converted
weights (5.6 GB) and the kernels are saved under `$TT_METAL_CACHE`, else `~/.cache/tt-metal-cache`, so later
runs build the model in a few seconds. A package ships the kernels of every range compiled: `tt/kernel_pack.py`
builds its `kernels.zip`.

### Server

`serve.py` answers `GET /v1/models`, `GET /health`, `POST /v1/audio/transcriptions` (multipart: `file`, optional
`language`, `response_format` `json` or `text`) and `POST /v1/chat/completions` (user content mixing `text`,
`input_audio` with base64 `data`, and `audio_url` parts). It runs one request at a time in arrival order. Ctrl-C or
SIGTERM finishes the running request and closes the device.

```bash
curl -s localhost:8000/v1/audio/transcriptions -F file=@mlk.flac -F language=en
```

## Tests

```bash
pytest models/demos/hf_eager/voxtral_mini_3b_2507/tests/pcc models/demos/hf_eager/voxtral_mini_3b_2507/tests/e2e
```

- `tests/pcc`: each component against its PyTorch module (PCC >= 0.99).
- `tests/e2e/test_e2e_voxtral.py::test_e2e_voxtral`: the component chain on real speech; prefill logits PCC >= 0.95
  and the first 6 greedy tokens equal to the Hugging Face reference.
- `tests/e2e/test_e2e_voxtral.py::test_e2e_voxtral_mini`: the resident model the demo and server use; whole greedy
  outputs equal to the Hugging Face bf16 reference for two transcriptions, an answer about the audio and the first
  40 tokens of a 3.4-minute transcription.

## Layout

| Path | Contents |
| --- | --- |
| `tt/voxtral_mini.py` | The resident model: builds the components once, runs requests |
| `tt/weight_cache.py` | On-disk cache of the converted weights |
| `tt/kernel_pack.py` | Every program the server runs, compiled for a package (`kernels.zip`) |
| `tt/pipeline.py` | The component chain the e2e test runs; model and processor loaders |
| `_stubs/` | The TTNN implementation of each component |
| `serve.py` | The OpenAI-compatible server |
| `demo/demo_transcribe.py` | Command-line transcription and questions |

## How a request runs

The processor turns the audio into 128-bin log-mel windows of 30 seconds. The encoder runs once per window and the
projector turns every 4 encoder frames into one audio token (375 per window). The audio tokens replace the
placeholders in the prompt's token embeddings, and the decoder runs the whole prompt once, padded at the end to a
multiple of 128 tokens so that its programs are compiled once per 128-token range rather than once per prompt
length (attention is causal, so the padding does not change the prompt's results). Its keys and values are
copied into a resident KV cache of 32768 positions (the model's context), and each new token is one decode step
against that cache. The step reads its position from the device, so it has the same shapes at every position; it is
captured as a trace on its first run and replayed for every later token.

`ttnn.fill_cache` writes the wrong rows when a core's share of the prompt runs from one KV head into the next
(prompts above 416 tokens on 110 cores), so longer prompts are copied into the cache one head at a time.

## Precision

The encoder and projector run in bf16. The decoder's matmul weights are bfloat8_b except the output layer (bf16),
with HiFi2 matmuls, bf16 activations and an fp32 residual stream; norms and attention use HiFi4. This is the least
precision that keeps greedy outputs equal to the Hugging Face bf16 reference on the requests the tests check; LoFi
matmuls or bfloat8_b MLP activations change answers to questions about audio.

## Performance

One Blackhole chip (chip 0 of a QuietBox 2 as a single p150), with the kernels and weights cached:

| Request | Audio | Prompt | Generated | First token | Decode | Total |
| --- | --- | --- | --- | --- | --- | --- |
| Transcription, `mlk.flac` | 13.0 s | 383 | 23 | 0.11 s | 37 tokens/s | 0.73 s |
| Transcription, `obama.mp3` | 3.4 min | 2633 | 630 | 0.75 s | 35 tokens/s | 18.7 s |
| Transcription, `obama.mp3` 8 times | 27.1 min | 20633 | 2520 | 12.9 s | 28 tokens/s | 103 s |

First token covers the encoder, the projector and the prompt; decode slows as the context grows.

## Limitations

- One request at a time, greedy decoding; `temperature` and `top_p` are ignored and streaming is not supported.
- The audio (375 tokens per 30 seconds), the prompt and the output share the 32768-token context: a transcription
  takes up to about 30 minutes of audio and a question up to about 40. The server answers a request that does not
  fit, or a transcript that fills the context, with HTTP 400.
- Validated on Blackhole (p150) only.
