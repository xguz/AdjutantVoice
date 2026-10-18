# OpenVINO backend

`AV_BACKEND=openvino` runs OmniVoice without PyTorch at runtime, on
[OpenVINO](https://github.com/openvinotoolkit/openvino). It's aimed at Intel
GPUs (including integrated ones such as the Arc 140V in Lunar Lake laptops)
and CPUs.

## Setup

```bash
pip install "adjutantvoice[openvino]"
av openvino export          # once; uses PyTorch, takes about a minute
```

Then set `AV_BACKEND=openvino` (and optionally `AV_OPENVINO_DEVICE`, default
`GPU`). Re-run `av openvino export` after creating a new voice clone
(`av voice create-clone` still uses PyTorch) or updating `omnivoice`.

## How it works

- **Export** (`openvino_export.py`, needs PyTorch): converts the two neural
  networks — one LLM decoding step and the audio decoder — to OpenVINO IR with
  fp16 weights, copies the tokenizer, records model constants and generation
  defaults in `config.json`, and converts voice clones from pickle to `.npz`.
- **Runtime** (`ov_omnivoice.py`, `ov_tts.py`): a numpy port of OmniVoice's
  inference path — prompt construction, duration estimation, the iterative
  unmasking decoder with classifier-free guidance, long-text chunking and audio
  post-processing — around the two OpenVINO models. OmniVoice's own torch-free
  helpers (duration rules, text chunking, language and voice-design tables) are
  loaded from its files directly.
- OpenVINO's compiled-model cache (`<openvino_dir>/cache`) makes every start
  after the first one take about a second.

## Parity

Checked against OmniVoice itself on the real model:

- The model inputs the port builds are identical for voice-clone, non-verbal
  tag, Chinese, instruct (no voice) and chunked long-text cases.
- With randomness disabled and the same network plugged in, the generated
  audio tokens and the final waveform are bit-identical.
- On an Arc 140V GPU (fp16), speech transcribes correctly with Whisper.

## Measured (Intel Arc 140V, 24 steps)

| | PyTorch (XPU) | OpenVINO (GPU) |
|---|---|---|
| Worker memory | ~5.5 GB | ~2.0–2.3 GB |
| Load (warm caches) | ~25–30 s incl. imports | ~2 s |
| One sentence, warm | ~5.5 s | ~4.5–6 s |

The first time a new output length is decoded, OpenVINO compiles the audio
decoder for that shape (an extra 1–3 s once).

## Limitations

- Voice-clone creation still needs the PyTorch path.
- `normalize_text` and per-call `duration` are not exposed (AdjutantVoice
  doesn't use them).
