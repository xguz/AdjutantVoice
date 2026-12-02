"""
AdjutantVoice configuration — all tuneable constants in one place.

Values can be overridden via environment variables (pydantic-settings).
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# Resolve the package assets directory regardless of working directory
# ---------------------------------------------------------------------------

_PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = _PACKAGE_DIR / "assets"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AV_",        # e.g. AV_HOST=0.0.0.0
        # User-wide config first, then a local .env (later files win).
        env_file=(Path.home() / ".adjutantvoice" / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    host: str = "0.0.0.0"
    port: int = 8111
    mcp_port: int = 8222

    # Model
    model_id: str = "k2-fsa/OmniVoice"
    device: str = "cuda:0"
    dtype: str = "float16"              # "float16" | "bfloat16" | "float32"
    num_step: int = 32                  # OmniVoice decoding steps; lower = faster, rougher

    # Inference backend: "torch" (PyTorch, uses device/dtype above) or
    # "openvino" (no PyTorch at runtime; run `av openvino export` once first).
    backend: str = "torch"
    openvino_device: str = "GPU"        # OpenVINO device: "GPU", "CPU", ...
    openvino_dir: Path = Path.home() / ".adjutantvoice" / "openvino"
    idle_unload_seconds: int = 0        # free model weights after this long unused; 0 = never
    # Worker mode only (idle_unload_seconds > 0):
    worker_timeout_seconds: int = 240   # max time per request, incl. worker start; 0 = no limit
    min_available_memory_gb: float = 0  # don't start the worker with less RAM available; 0 = no check

    # Voice
    #
    # `tts.load()` looks for a clone in this order:
    #   1. `voice_clone_path`        — user-generated, ~/.adjutantvoice/voices
    #   2. `bundled_voice_clone_path` — shipped in the repo/package as the
    #                                   out-of-the-box default
    #   3. `default_voice_instruct`  — OmniVoice Voice Design mode, if
    #                                   neither pickle is present
    # This means a fresh install/clone works out of the box using the
    # bundled clone; running `av voice create-clone` generates a personal
    # one at `voice_clone_path` that takes precedence over it.
    voice_clone_dir: Path = Path.home() / ".adjutantvoice" / "voices"
    default_voice_clone_name: str = "default"
    bundled_voice_clone_path: Path = ASSETS_DIR / "models" / "default.pkl"
    default_voice_instruct: str = "female"
    sample_rate: int = 24_000
    available_voices: list[str] = ["adjutant"]
    model_label: str = "omnivoice"

    # MCP output
    tts_output_dir: Path = Path("tts_output")
    speak_gap_seconds: float = 2.0      # pause between back-to-back tts_speak clips
    start_paused: bool = False          # server starts with playback paused (messages queue up)
    # Remembered player settings (volume, mute) for tts_speak playback.
    player_state_path: Path = Path.home() / ".adjutantvoice" / "player_state.json"
    # Windows scheduled task the tray's "Restart server" restarts (see adjutantvoice-windows).
    server_task_name: str = "AdjutantVoice MCP"
    # Written when the user quits the tray icon (removed when it starts again), so
    # a supervisor such as adjutantvoice-windows' watchdog knows not to restart it.
    tray_quit_marker: Path = Path.home() / ".adjutantvoice" / "tray.quit"

    # CLI request timeouts (seconds), overrideable via
    # AV_CLI_SPEAK_TIMEOUT / AV_CLI_SPEAK_FILE_TIMEOUT for slower
    # hardware, larger files, or remote servers.
    cli_speak_timeout: float = 60.0
    cli_speak_file_timeout: float = 120.0

    # CLI
    #
    # There's no such thing as a pip/pipx "post-install hook" for wheels,
    # so shell completion can't be wired up automatically at install time.
    # Instead, `av` offers to run `--install-completion` once, the first
    # time any command is actually invoked interactively. This marker file
    # records that the offer was made (regardless of the answer) so it
    # never nags on subsequent runs.
    completion_prompt_marker: Path = Path.home() / ".adjutantvoice" / ".completion_prompted"

    @property
    def voice_clone_path(self) -> Path:
        """Resolved path to the default voice-clone pickle.

        Derived from `voice_clone_dir` + `default_voice_clone_name` so both
        can be overridden independently via AV_VOICE_CLONE_DIR /
        AV_DEFAULT_VOICE_CLONE_NAME.
        """
        return self.voice_clone_dir / f"{self.default_voice_clone_name}.pkl"


# Module-level singleton — import and use directly.
settings = Settings()
