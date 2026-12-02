"""
System-tray controller for AdjutantVoice playback (``av tray``).

Talks to the running MCP server's /control endpoints, so it keeps working
(and shows the server as down) while the server restarts. Left-click opens a
small panel with a volume slider, pause, skip and mute (tray menus can't hold
sliders); the right-click menu has those plus clear, volume presets, recent
messages to replay, the control page, and — on Windows — restarting the
server task. Without tkinter, left-click toggles pause instead.

Only one tray runs per session: starting another one (e.g. from a shortcut while
it's already running) opens the running tray's panel instead.

Needs ``pip install adjutantvoice[tray]`` (pystray, Pillow).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Optional

from adjutantvoice.config import settings

logger = logging.getLogger(__name__)

VOLUME_PRESETS = (10, 25, 50, 75, 100)
COLORS = {  # state -> (fill, mark)
    "idle": ("#2f6fde", None),
    "speaking": ("#1f9d55", "waves"),
    "paused": ("#c27c0e", "pause"),
    "muted": ("#6b7280", "cross"),
    "down": ("#c43d3d", "bang"),
}
STATE_LABELS = {"idle": "idle", "speaking": "speaking", "paused": "paused",
                "muted": "muted", "down": "server not reachable"}


class ControlClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def status(self) -> Optional[dict]:
        try:
            with urllib.request.urlopen(f"{self.base_url}/control/status", timeout=2) as r:
                return json.load(r)
        except (OSError, ValueError):
            return None

    def post(self, action: str, body: Optional[dict] = None) -> Optional[dict]:
        req = urllib.request.Request(
            f"{self.base_url}/control/{action}", method="POST",
            data=json.dumps(body).encode() if body is not None else None,
            headers={"X-AdjutantVoice": "1", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return json.load(r)
        except (OSError, ValueError):
            logger.warning("Control action %s failed", action)
            return None


def state_of(status: Optional[dict]) -> str:
    return status["state"] if status else "down"


def tooltip(status: Optional[dict]) -> str:
    """Tray tooltip, kept under Windows' 128-character limit."""
    text = f"AdjutantVoice: {STATE_LABELS[state_of(status)]}"
    if status:
        if status["queue"]:
            text += f", {len(status['queue'])} queued"
        text += f", volume {round(status['volume'] * 100)}%"
        if status["current"]:
            text += f"\n“{status['current']['text'][:60]}”"
    return text[:127]


def icon_image(state: str, size: int = 64):
    """A coloured disc with a small mark per state, drawn with Pillow."""
    from PIL import Image, ImageDraw

    fill, mark = COLORS[state]
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((2, 2, size - 3, size - 3), fill=fill)
    w = max(3, size // 12)
    c = size // 2
    white = (255, 255, 255, 255)
    if mark == "pause":
        d.rectangle((c - 3 * w, c - 4 * w, c - w, c + 4 * w), fill=white)
        d.rectangle((c + w, c - 4 * w, c + 3 * w, c + 4 * w), fill=white)
    elif mark == "cross":
        d.line((c - 4 * w, c - 4 * w, c + 4 * w, c + 4 * w), fill=white, width=w)
        d.line((c - 4 * w, c + 4 * w, c + 4 * w, c - 4 * w), fill=white, width=w)
    elif mark == "bang":
        d.rectangle((c - w, c - 5 * w, c + w, c + w), fill=white)
        d.rectangle((c - w, c + 3 * w, c + w, c + 5 * w), fill=white)
    elif mark == "waves":
        for r in (2 * w, 4 * w):
            d.arc((c - r, c - r, c + r, c + r), -60, 60, fill=white, width=w)
        d.ellipse((c - 2 * w, c - w, c, c + w), fill=white)
    else:  # idle: a dot
        d.ellipse((c - 2 * w, c - 2 * w, c + 2 * w, c + 2 * w), fill=white)
    return img


def model_text(status: Optional[dict]) -> str:
    """'loaded, 2.1 GB' / 'not loaded' for the model worker."""
    model = (status or {}).get("model")
    if not model or not model["loaded"]:
        return "not loaded"
    gb = model.get("memory_bytes")
    return f"loaded, {gb / 2**30:.1f} GB" if gb else "loaded"


def can_free(status: Optional[dict]) -> bool:
    model = (status or {}).get("model")
    return bool(model and model["loaded"] and model.get("can_free"))


# --- one tray per session (Windows) -------------------------------------------------------

_MUTEX_NAME = r"Local\AdjutantVoiceTray"
_SHOW_EVENT_NAME = r"Local\AdjutantVoiceTrayShow"
_mutex_handle = None  # held for the life of the process


def claim_single_instance() -> bool:
    """True if this is the only tray; otherwise ask the running one to show its panel.

    Always True off Windows (no check there).
    """
    global _mutex_handle
    if sys.platform != "win32":
        return True
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.OpenEventW.restype = ctypes.c_void_p
    handle = kernel32.CreateMutexW(None, False, _MUTEX_NAME)
    if ctypes.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
        _mutex_handle = handle
        return True
    kernel32.CloseHandle(ctypes.c_void_p(handle))
    event = kernel32.OpenEventW(0x0002, False, _SHOW_EVENT_NAME)  # EVENT_MODIFY_STATE
    if event:
        kernel32.SetEvent(ctypes.c_void_p(event))
        kernel32.CloseHandle(ctypes.c_void_p(event))
    return False


def _watch_show_requests(on_show) -> None:
    """Call *on_show* whenever a second tray instance asks this one to show its panel."""
    if sys.platform != "win32":
        return
    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.CreateEventW.restype = ctypes.c_void_p
    event = kernel32.CreateEventW(None, False, False, _SHOW_EVENT_NAME)  # auto-reset
    if not event:
        return

    def loop():
        while kernel32.WaitForSingleObject(ctypes.c_void_p(event), ctypes.c_uint32(0xFFFFFFFF)) == 0:  # INFINITE
            on_show()

    threading.Thread(target=loop, name="adjutantvoice-tray-show", daemon=True).start()


def _open(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606 — opens with the user's default app
    else:
        subprocess.Popen(["xdg-open" if sys.platform.startswith("linux") else "open", str(path)])


class Tray:
    def __init__(self, client: ControlClient):
        self.client = client
        self.status: Optional[dict] = None
        self._stop = threading.Event()
        self.icon = None
        self.flyout = None

    # --- actions -------------------------------------------------------------------------

    def _do(self, action, body=None):
        self.status = self.client.post(action, body) or self.client.status()
        self._refresh()

    def _restart_server(self, *_):
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        for verb in ("/End", "/Run"):
            subprocess.run(["schtasks", verb, "/TN", settings.server_task_name],
                           capture_output=True, creationflags=flags)

    def _free_memory(self, *_):
        self._do("free-memory")

    def _quit(self, icon, _item):
        # The user chose to quit: tell supervisors (the watchdog) not to bring it back.
        try:
            settings.tray_quit_marker.parent.mkdir(parents=True, exist_ok=True)
            settings.tray_quit_marker.write_text("quit from the tray menu\n", encoding="utf-8")
        except OSError:
            logger.warning("Could not write %s", settings.tray_quit_marker)
        self._stop.set()
        icon.stop()
        if self.flyout is not None:
            self.flyout.request_quit()

    # --- menu ------------------------------------------------------------------------------

    def _menu(self):
        import pystray
        from pystray import Menu, MenuItem as Item

        up = lambda _: self.status is not None  # noqa: E731

        def volume_item(pct):
            return Item(f"{pct}%", lambda *_: self._do("volume", {"value": pct / 100}),
                        checked=lambda _: bool(self.status) and round(self.status["volume"] * 100) == pct,
                        radio=True)

        def recent_items():
            history = (self.status or {}).get("history", [])
            items = [Item(_label(h), (lambda hid: lambda *_: self._do("replay", {"id": hid}))(h["id"]),
                          enabled=h["replayable"])
                     for h in history[:10]]
            return items or [Item("(nothing yet)", None, enabled=False)]

        panel = self.flyout is not None
        return Menu(
            Item("Volume and controls…", lambda *_: self.flyout.request_toggle(), default=True, visible=panel),
            Item(lambda _: "Resume" if self.status and self.status["paused"] else "Pause",
                 lambda *_: self._do("toggle"), default=not panel, enabled=up),
            Item("Skip current", lambda *_: self._do("skip"),
                 enabled=lambda _: bool(self.status and self.status["current"])),
            Item(lambda _: f"Clear queue ({len(self.status['queue']) if self.status else 0})",
                 lambda *_: self._do("clear"), enabled=lambda _: bool(self.status and self.status["queue"])),
            Item("Mute", lambda *_: self._do("toggle-mute"), enabled=up,
                 checked=lambda _: bool(self.status and self.status["muted"])),
            Item(lambda _: f"Free memory (model {model_text(self.status)})", self._free_memory,
                 enabled=lambda _: can_free(self.status)),
            Item("Volume", Menu(*[volume_item(p) for p in VOLUME_PRESETS]), enabled=up),
            Item("Recent messages (click to replay)", Menu(recent_items), enabled=up),
            Menu.SEPARATOR,
            Item("Open control page", lambda *_: webbrowser.open(f"{self.client.base_url}/control")),
            Item(lambda _: "Restart server" if self.status else "Start server", self._restart_server,
                 visible=sys.platform == "win32"),
            Item("Open log", lambda *_: _open(Path(os.environ.get(
                "AV_LOG_FILE", Path.home() / ".adjutantvoice" / "server.log")))),
            Item("Open config", lambda *_: _open(Path.home() / ".adjutantvoice" / ".env")),
            Menu.SEPARATOR,
            Item("Quit tray icon", self._quit),
        )

    # --- polling -----------------------------------------------------------------------------

    def _refresh(self):
        if self.icon is None:
            return
        self.icon.icon = icon_image(state_of(self.status))
        self.icon.title = tooltip(self.status)
        self.icon.update_menu()

    def _poll(self):
        last = object()
        while not self._stop.is_set():
            self.status = self.client.status()
            key = json.dumps(self.status, sort_keys=True, default=str)
            if key != last:
                last = key
                self._refresh()
            self._stop.wait(1.0)

    def run(self):
        import pystray

        self.status = self.client.status()
        try:
            from adjutantvoice.tray_flyout import Flyout

            self.flyout = Flyout(get_status=lambda: self.status, send=self._send,
                                 start_server=self._restart_server if sys.platform == "win32" else None)
        except Exception:  # no tkinter / no display: menu only
            logger.warning("Volume panel unavailable; left-click will toggle pause", exc_info=True)
            self.flyout = None
        self.icon = pystray.Icon("AdjutantVoice", icon_image(state_of(self.status)),
                                 tooltip(self.status), menu=self._menu())
        threading.Thread(target=self._poll, name="adjutantvoice-tray-poll", daemon=True).start()
        if self.flyout is not None:
            _watch_show_requests(self.flyout.request_show)
        if self.flyout is None:
            self.icon.run()
            return
        # Tk needs the main thread; the tray icon runs its own message loop on another.
        threading.Thread(target=self.icon.run, name="adjutantvoice-tray-icon", daemon=True).start()
        self.flyout.run()
        self._stop.set()
        self.icon.stop()

    def _send(self, action, body=None):
        self._do(action, body)
        return self.status


def _label(h: dict) -> str:
    text = h["text"] if len(h["text"]) <= 50 else h["text"][:47] + "…"
    return text.replace("&", "&&")  # Windows menus treat & as a mnemonic marker


def main() -> None:
    if not claim_single_instance():
        logger.info("The tray icon is already running; asked it to show its panel.")
        return
    settings.tray_quit_marker.unlink(missing_ok=True)  # starting again means it's wanted
    Tray(ControlClient(f"http://127.0.0.1:{settings.mcp_port}")).run()


if __name__ == "__main__":
    main()
