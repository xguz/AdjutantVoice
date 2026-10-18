"""
TTS engine on OpenVINO — the same API as :mod:`adjutantvoice.tts`, without torch.

Selected with ``AV_BACKEND=openvino``. Needs the files written once by
``av openvino export`` in ``settings.openvino_dir``: the two OpenVINO models,
the tokenizer, model constants and the voice clones converted to ``.npz``.
"""

from __future__ import annotations

import io
import logging
import threading
from pathlib import Path
from typing import Optional

import soundfile as sf

from adjutantvoice.config import settings
from adjutantvoice.ov_omnivoice import OVOmniVoice, VoicePrompt

logger = logging.getLogger(__name__)

BUNDLED_VOICE_NAME = "bundled-default"

_model: Optional[OVOmniVoice] = None
_voice: Optional[VoicePrompt] = None
_loaded = False
_inference_lock = threading.Lock()


def voice_npz_path(voice_clone_path: Optional[Path] = None) -> Optional[Path]:
    """The exported voice for the clone :func:`tts.load` would pick, or None.

    Same resolution order: explicit path > user clone > bundled clone > none
    (instruct mode). Raises if the chosen clone hasn't been exported yet.
    """
    voices = settings.openvino_dir / "voices"
    clone = voice_clone_path or settings.voice_clone_path
    if clone.exists():
        path = voices / f"{clone.stem}.npz"
    elif settings.bundled_voice_clone_path.exists():
        path = voices / f"{BUNDLED_VOICE_NAME}.npz"
    else:
        return None
    if not path.exists():
        raise RuntimeError(
            f"Voice clone {clone if clone.exists() else settings.bundled_voice_clone_path} "
            f"has not been exported for OpenVINO (missing {path}). Run `av openvino export`."
        )
    return path


def load(voice_clone_path: Optional[Path] = None) -> None:
    """Compile the OpenVINO models and load the voice clone. No-op if already loaded."""
    global _model, _voice, _loaded
    if _loaded:
        return
    model_dir = settings.openvino_dir
    if not (model_dir / "llm.xml").exists():
        raise RuntimeError(
            f"No OpenVINO model in {model_dir}. Run `av openvino export` once "
            "(it needs the PyTorch install), or set AV_BACKEND=torch."
        )
    logger.info("Loading OmniVoice on OpenVINO (%s) from %s …", settings.openvino_device, model_dir)
    _model = OVOmniVoice(model_dir, settings.openvino_device, cache_dir=model_dir / "cache")

    voice_path = voice_npz_path(voice_clone_path)
    if voice_path is not None:
        logger.info("Loading voice clone from %s …", voice_path)
        _voice = VoicePrompt.load(voice_path)
    else:
        logger.info("No voice clone found — falling back to the default '%s' voice.",
                    settings.default_voice_instruct)
        _voice = None
    _loaded = True
    logger.info("AdjutantVoice (OpenVINO): ready.")


def unload() -> None:
    global _model, _voice, _loaded
    _model = None
    _voice = None
    _loaded = False


def is_loaded() -> bool:
    return _loaded


def using_voice_clone() -> bool:
    return _voice is not None


def _generate(text: str):
    if not is_loaded():
        raise RuntimeError("TTS model is not loaded. Call ov_tts.load() first.")
    text = text.strip()
    if not text:
        raise ValueError("text must not be empty")
    with _inference_lock:
        if _voice is not None:
            return _model.generate(text, voice=_voice, num_step=settings.num_step)
        return _model.generate(text, instruct=settings.default_voice_instruct, num_step=settings.num_step)


def _to_mp3(samples) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, settings.sample_rate, format="MP3")
    return buf.getvalue()


def synthesize(text: str) -> bytes:
    """Synthesize *text* and return raw MP3 bytes."""
    return _to_mp3(_generate(text))


def synthesize_to_buffer(text: str) -> io.BytesIO:
    buf = io.BytesIO(synthesize(text))
    buf.seek(0)
    return buf


def synthesize_with_duration(text: str) -> tuple[bytes, float]:
    """MP3 bytes plus the exact duration, computed from the sample count."""
    samples = _generate(text)
    return _to_mp3(samples), round(len(samples) / settings.sample_rate, 1)
