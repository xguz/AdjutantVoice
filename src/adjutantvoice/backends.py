"""
Inference backend selection.

Both backend modules expose the same API (load / unload / is_loaded /
using_voice_clone / synthesize / synthesize_to_buffer /
synthesize_with_duration):

* ``torch``    — :mod:`adjutantvoice.tts`, OmniVoice on PyTorch.
* ``openvino`` — :mod:`adjutantvoice.ov_tts`, a PyTorch-free port running the
  exported model on OpenVINO (see ``av openvino export``).
"""

from __future__ import annotations

import sys
from types import ModuleType

from adjutantvoice.config import settings

_MODULES = {"torch": "adjutantvoice.tts", "openvino": "adjutantvoice.ov_tts"}


def tts_module() -> ModuleType:
    """The TTS module for ``settings.backend``, imported on first use."""
    try:
        name = _MODULES[settings.backend]
    except KeyError:
        raise ValueError(
            f"Unknown AV_BACKEND {settings.backend!r}; expected one of: {', '.join(_MODULES)}"
        ) from None
    __import__(name)
    return sys.modules[name]


def loaded_modules() -> list[ModuleType]:
    """Backend modules this process has imported (and may need unloading)."""
    return [sys.modules[name] for name in _MODULES.values() if name in sys.modules]
