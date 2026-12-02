"""
Audio player for ``tts_speak``: a queue with pause, mute, volume, skip and history.

Clips play one at a time, in the order they were requested, with
``settings.speak_gap_seconds`` between back-to-back clips. A caller first
*reserves* a place in line (so arrival order is kept while synthesis runs),
then *fills* it with audio, or *cancels* it if synthesis failed.

* Pause freezes the current clip and holds the queue; nothing is lost.
* Mute stops the current clip, drops the queue, and drops new messages until
  unmuted (``reserve`` returns None, so callers can skip synthesis).
* Volume (0–1) and mute survive restarts (``settings.player_state_path``).

Output goes through ``sounddevice`` (PortAudio), which supports all of the
above mid-clip; without it, ``ffplay`` is used, where pause only takes effect
between clips.
"""

from __future__ import annotations

import collections
import itertools
import json
import logging
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from adjutantvoice.config import settings

logger = logging.getLogger(__name__)

_ids = itertools.count(1)


@dataclass
class Clip:
    text: str
    id: int = field(default_factory=lambda: next(_ids))
    samples: Optional[np.ndarray] = None   # None until filled
    sample_rate: int = 24_000
    status: str = "pending"                # pending, queued, playing, played, skipped, dropped, failed
    created: float = field(default_factory=time.time)

    @property
    def duration(self) -> float:
        return 0.0 if self.samples is None else len(self.samples) / self.sample_rate

    def summary(self) -> dict:
        return {"id": self.id, "text": self.text, "status": self.status,
                "duration": round(self.duration, 1), "time": self.created,
                "replayable": self.samples is not None}


class _Control:
    """Read by the audio thread while a clip plays."""

    def __init__(self, player: "Player"):
        self._player = player
        self.stop = threading.Event()

    @property
    def volume(self) -> float:
        return self._player.volume

    @property
    def paused(self) -> bool:
        return self._player.paused


class SoundDeviceOutput:
    """Plays through PortAudio; honours pause and volume mid-clip."""

    def play(self, samples: np.ndarray, sample_rate: int, ctl: _Control) -> None:
        import sounddevice as sd

        pos = 0
        done = threading.Event()

        def callback(outdata, frames, _time, _status):
            nonlocal pos
            if ctl.stop.is_set():
                raise sd.CallbackStop
            if ctl.paused:
                outdata.fill(0)
                return
            chunk = samples[pos:pos + frames]
            outdata[: len(chunk), 0] = chunk * ctl.volume
            outdata[len(chunk):] = 0
            pos += len(chunk)
            if pos >= len(samples):
                raise sd.CallbackStop

        with sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32",
                             callback=callback, finished_callback=done.set):
            done.wait()


class FFplayOutput:
    """Fallback without PortAudio: volume is applied per clip, pause between clips."""

    def play(self, samples: np.ndarray, sample_rate: int, ctl: _Control) -> None:
        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            path = Path(tmp.name)
        try:
            sf.write(path, samples, sample_rate)
            try:
                proc = subprocess.Popen(
                    ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet",
                     "-volume", str(round(ctl.volume * 100)), str(path)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    # Windows: don't flash a console window when the server runs windowless.
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except FileNotFoundError:
                raise RuntimeError(
                    "No audio output: install the sounddevice package, or ffmpeg (for ffplay)."
                ) from None
            while proc.poll() is None:
                if ctl.stop.wait(0.05):
                    proc.kill()
                    break
        finally:
            path.unlink(missing_ok=True)


def default_output():
    try:
        import sounddevice  # noqa: F401
        return SoundDeviceOutput()
    except (ImportError, OSError):  # OSError: PortAudio library missing
        logger.info("sounddevice unavailable; falling back to ffplay for playback.")
        return FFplayOutput()


class Player:
    def __init__(self, output=None, state_path: Optional[Path] = None, history_size: int = 20):
        self._output = output
        self._state_path = state_path
        self._cond = threading.Condition()
        self._queue: collections.deque[Clip] = collections.deque()
        self._history: collections.deque[Clip] = collections.deque(maxlen=history_size)
        self._current: Optional[Clip] = None
        self._ctl: Optional[_Control] = None
        self._last_end = float("-inf")
        self._thread: Optional[threading.Thread] = None
        self.paused = False
        self.muted = False
        self.volume = 1.0
        self._load_state()

    # --- queue ------------------------------------------------------------------------

    def reserve(self, text: str) -> Optional[Clip]:
        """Take a place in line. Returns None while muted (the message is dropped)."""
        clip = Clip(text=text)
        with self._cond:
            if self.muted:
                clip.status = "dropped"
                self._history.append(clip)
                return None
            self._queue.append(clip)
            self._ensure_thread()
            self._cond.notify_all()
        return clip

    def fill(self, clip: Clip, samples: np.ndarray, sample_rate: int) -> int:
        """Attach audio to a reserved clip; returns how many clips are ahead of it."""
        with self._cond:
            clip.samples = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
            clip.sample_rate = int(sample_rate)
            if clip.status == "pending":
                clip.status = "queued"
            ahead = (1 if self._current else 0) + next(
                (i for i, c in enumerate(self._queue) if c is clip), len(self._queue))
            self._cond.notify_all()
            return ahead

    def cancel(self, clip: Clip) -> None:
        """Give up a reserved place (e.g. synthesis failed)."""
        with self._cond:
            if clip in self._queue:
                self._queue.remove(clip)
                clip.status = "failed"
                self._history.append(clip)
            self._cond.notify_all()

    def replay(self, clip_id: int) -> bool:
        with self._cond:
            old = next((c for c in self._history if c.id == clip_id and c.samples is not None), None)
            if old is None or self.muted:
                return False
            clip = Clip(text=old.text, samples=old.samples, sample_rate=old.sample_rate, status="queued")
            self._queue.append(clip)
            self._ensure_thread()
            self._cond.notify_all()
            return True

    # --- controls ------------------------------------------------------------------------

    def pause(self) -> None:
        with self._cond:
            self.paused = True
            self._cond.notify_all()

    def resume(self) -> None:
        with self._cond:
            self.paused = False
            self._cond.notify_all()

    def toggle_pause(self) -> None:
        self.resume() if self.paused else self.pause()

    def skip(self) -> None:
        """Stop the clip that is playing; the queue carries on."""
        with self._cond:
            if self._ctl is not None:
                self._ctl.stop.set()
            self._cond.notify_all()

    def clear(self) -> None:
        """Drop everything waiting (the current clip keeps playing)."""
        with self._cond:
            while self._queue:
                clip = self._queue.popleft()
                clip.status = "dropped"
                self._history.append(clip)
            self._cond.notify_all()

    def set_muted(self, muted: bool) -> None:
        with self._cond:
            self.muted = bool(muted)
            if self.muted:
                if self._ctl is not None:
                    self._ctl.stop.set()
                while self._queue:
                    clip = self._queue.popleft()
                    clip.status = "dropped"
                    self._history.append(clip)
            self._cond.notify_all()
        self._save_state()

    def set_volume(self, volume: float) -> None:
        self.volume = min(1.0, max(0.0, float(volume)))
        self._save_state()

    # --- status ---------------------------------------------------------------------------

    def status(self) -> dict:
        with self._cond:
            if self.muted:
                state = "muted"
            elif self.paused:
                state = "paused"
            elif self._current is not None:
                state = "speaking"
            else:
                state = "idle"
            return {
                "state": state, "paused": self.paused, "muted": self.muted,
                "volume": round(self.volume, 2),
                "current": self._current.summary() if self._current else None,
                "queue": [c.summary() for c in self._queue],
                "history": [c.summary() for c in reversed(self._history)],
            }

    # --- playback thread -------------------------------------------------------------------

    def _ensure_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, name="adjutantvoice-player", daemon=True)
            self._thread.start()

    def _next_clip(self) -> Clip:
        """Wait (lock held) until the head of the queue is ready, unpaused, and the gap has passed."""
        while True:
            head = self._queue[0] if self._queue else None
            if head is None or head.samples is None or self.paused:
                self._cond.wait()
                continue
            delay = self._last_end + settings.speak_gap_seconds - time.monotonic()
            if delay > 0:
                self._cond.wait(delay)  # woken early by pause/skip/clear: re-check everything
                continue
            return self._queue.popleft()

    def _run(self) -> None:
        if self._output is None:
            self._output = default_output()
        while True:
            with self._cond:
                clip = self._next_clip()
                clip.status = "playing"
                self._current = clip
                self._ctl = ctl = _Control(self)
            try:
                self._output.play(clip.samples, clip.sample_rate, ctl)
                clip.status = "skipped" if ctl.stop.is_set() else "played"
            except Exception:
                logger.exception("Playback failed")
                clip.status = "failed"
            with self._cond:
                self._current = None
                self._ctl = None
                self._last_end = time.monotonic()
                self._history.append(clip)
                self._cond.notify_all()

    # --- persistence ------------------------------------------------------------------------

    def _load_state(self) -> None:
        if self._state_path is None or not self._state_path.exists():
            return
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            self.volume = min(1.0, max(0.0, float(data.get("volume", 1.0))))
            self.muted = bool(data.get("muted", False))
        except (OSError, ValueError, TypeError):
            logger.warning("Ignoring unreadable player state at %s", self._state_path)

    def _save_state(self) -> None:
        if self._state_path is None:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            self._state_path.write_text(json.dumps({"volume": self.volume, "muted": self.muted}),
                                        encoding="utf-8")
        except OSError:
            logger.warning("Could not save player state to %s", self._state_path)


_player: Optional[Player] = None
_player_lock = threading.Lock()


def get_player() -> Player:
    """The process-wide player (created on first use)."""
    global _player
    with _player_lock:
        if _player is None:
            _player = Player(state_path=settings.player_state_path)
            _player.paused = settings.start_paused
        return _player
