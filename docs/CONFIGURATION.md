# Configuration reference

All settings are defined in `src/adjutantvoice/config.py` as a single
`pydantic-settings` `Settings` class, instantiated once as the module-level
`settings` singleton and imported directly wherever it's needed
(`from adjutantvoice.config import settings`).

Every field can be overridden with an environment variable prefixed
`AV_`, or by placing values in a `.env` file — either the user-wide
`~/.adjutantvoice/.env` or one in the working directory.
Unrecognized `AV_*` variables are silently ignored rather than raising an
error (`extra="ignore"`).

## Precedence

1. Environment variable (`AV_<FIELD_NAME>`, upper snake case)
2. `.env` file in the current working directory
3. `~/.adjutantvoice/.env`
4. Default value below

## Settings

| Field | Env var | Default | Notes |
|---|---|---|---|
| `host` | `AV_HOST` | `0.0.0.0` | Bind address for `av server start`. |
| `port` | `AV_PORT` | `8111` | HTTP port for the FastAPI server. |
| `mcp_port` | `AV_MCP_PORT` | `8222` | Port for the MCP server when using the `streamable-http` transport. Ignored for `stdio`. |
| `model_id` | `AV_MODEL_ID` | `k2-fsa/OmniVoice` | HuggingFace-style model identifier passed to `OmniVoice.from_pretrained()`. |
| `device` | `AV_DEVICE` | `cuda:0` | Torch device string for model placement. |
| `dtype` | `AV_DTYPE` | `float16` | One of `float16`, `bfloat16`, `float32`. Unrecognized values silently fall back to `float16` (see `tts.py` / `voice.py`). |
| `num_step` | `AV_NUM_STEP` | `32` | OmniVoice iterative decoding steps per generation. Lower is proportionally faster with somewhat rougher audio (16 ≈ 2× faster). |
| `backend` | `AV_BACKEND` | `torch` | `torch` runs OmniVoice on PyTorch (`device` / `dtype` apply). `openvino` runs a PyTorch-free port on OpenVINO; run `av openvino export` once first (needs `pip install adjutantvoice[openvino]`). See [OPENVINO.md](OPENVINO.md). |
| `openvino_device` | `AV_OPENVINO_DEVICE` | `GPU` | OpenVINO device for `backend=openvino`: `GPU` (Intel GPU), `CPU`, ... |
| `openvino_dir` | `AV_OPENVINO_DIR` | `~/.adjutantvoice/openvino` | Where `av openvino export` writes the models, tokenizer, voices and compiled-model cache. |
| `speak_gap_seconds` | `AV_SPEAK_GAP_SECONDS` | `2.0` | Pause between back-to-back `tts_speak` clips. Clips play one at a time, in the order the calls arrived; a clip requested after the previous one ended more than this long ago plays immediately. `tts_speak` returns once its clip is queued. |
| `player_state_path` | `AV_PLAYER_STATE_PATH` | `~/.adjutantvoice/player_state.json` | Where the playback volume and mute setting are remembered between restarts. Playback is controlled via `/control` on the MCP server, its control page, or `av tray`; there, **Free memory** stops the model worker right away (the queue and pause state are kept, and the next message starts it again). |
| `start_paused` | `AV_START_PAUSED` | `false` | Start the server with playback paused: messages are still synthesized and queue up until you resume. |
| `server_task_name` | `AV_SERVER_TASK_NAME` | `AdjutantVoice MCP` | Windows only: the scheduled task the tray's "Restart server" restarts. |
| `worker_timeout_seconds` | `AV_WORKER_TIMEOUT_SECONDS` | `240` | Worker mode only. Maximum time for one request, including starting the worker if needed. On timeout the worker is killed and the request fails with an error, instead of hanging until the MCP client gives up. `0` = no limit. |
| `min_available_memory_gb` | `AV_MIN_AVAILABLE_MEMORY_GB` | `0` | Worker mode only. Refuse to start the worker (with an error saying how much memory is free) when less than this much physical memory is available, rather than letting it page the machine to a halt. `0` = no check. |
| `idle_unload_seconds` | `AV_IDLE_UNLOAD_SECONDS` | `0` | `0` runs the model inside the server process. `> 0` runs it in a worker subprocess (`engine.py` / `worker.py`) that is started by the first request and exits after this many idle seconds, returning all its memory to the OS; the next request respawns it. The server itself starts listening immediately, but the first request after startup or an idle stop pays the full cold-start time (import + load + first-generation warm-up). |
| `voice_clone_dir` | `AV_VOICE_CLONE_DIR` | `~/.adjutantvoice/voices` | Directory where user-generated clone `.pkl` files live. |
| `default_voice_clone_name` | `AV_DEFAULT_VOICE_CLONE_NAME` | `default` | Base filename (without `.pkl`) for the clone `tts.load()` looks for automatically. |
| `bundled_voice_clone_path` | `AV_BUNDLED_VOICE_CLONE_PATH` | `<package>/assets/models/default.pkl` | Voice-clone pickle shipped in the repo/package. Used when no clone exists at `voice_clone_path`, so a fresh install works out of the box without running `av voice create-clone`. |
| `default_voice_instruct` | `AV_DEFAULT_VOICE_INSTRUCT` | `female` | OmniVoice Voice Design instruct string used when no clone is found. |
| `sample_rate` | `AV_SAMPLE_RATE` | `24000` | Sample rate (Hz) used when encoding synthesized audio to MP3. |
| `available_voices` | `AV_AVAILABLE_VOICES` | `["adjutant"]` | Voice list reported by `GET /v1/audio/voices` (OpenAI-compatible audio API). |
| `model_label` | `AV_MODEL_LABEL` | `omnivoice` | Model id reported by `GET /v1/models` and used as the default `model` field in `/v1/audio/speech` requests. |
| `tts_output_dir` | `AV_TTS_OUTPUT_DIR` | `tts_output` (relative to CWD) | Directory the MCP `tts_file` tool writes generated MP3s into. Created automatically on MCP server startup. |
| `completion_prompt_marker` | `AV_COMPLETION_PROMPT_MARKER` | `~/.adjutantvoice/.completion_prompted` | Marker file recording that the one-time "enable tab completion?" prompt has already been shown, so `av` doesn't ask again. Set `AV_SKIP_COMPLETION_PROMPT=1` (not a `Settings` field — read directly from the environment) to suppress the prompt outright. |

## Derived value: `voice_clone_path`

Not itself an env-configurable field — it's a computed property:

```python
settings.voice_clone_path == settings.voice_clone_dir / f"{settings.default_voice_clone_name}.pkl"
```

So overriding either `AV_VOICE_CLONE_DIR` or `AV_DEFAULT_VOICE_CLONE_NAME`
changes where `tts.load()` looks for a clone, without needing a third
setting for the combined path.

## Clone resolution order

`tts.load()` picks a voice-clone pickle in this order, falling through to
the next option if a path doesn't exist:

1. An explicit `voice_clone_path=` argument to `tts.load()`.
2. `settings.voice_clone_path` — a personal clone generated via
   `av voice create-clone`.
3. `settings.bundled_voice_clone_path` — the clone shipped in the repo.
4. Neither exists → falls back to `default_voice_instruct` (OmniVoice
   Voice Design mode).

This means a fresh clone/install of AdjutantVoice speaks with the bundled
default voice out of the box; generating a personal clone with
`av voice create-clone` automatically takes precedence over it.

## Example `.env`

```dotenv
AV_HOST=127.0.0.1
AV_PORT=9000
AV_DEVICE=cuda:1
AV_DTYPE=bfloat16
AV_VOICE_CLONE_DIR=/mnt/models/adjutantvoice/voices
```

## Notes for contributors

- `dtype` validation is lenient by design — an invalid string doesn't raise,
  it just falls back to `float16` at the point of use in `tts.py` / `voice.py`
  (`.get(settings.dtype, torch.float16)`). If you're debugging an
  unexpectedly-`float16` model load, check for typos in `AV_DTYPE` first.
- `available_voices` is a `list[str]`; when overriding via environment
  variable, pydantic-settings expects JSON (e.g.
  `AV_AVAILABLE_VOICES='["adjutant","narrator"]'`), not a comma-separated
  string.
