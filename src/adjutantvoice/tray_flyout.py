"""
The tray's flyout panel: a volume slider plus pause, skip and mute, shown next
to the tray icon on left-click (tray menus can't hold sliders).

Tk runs on the main thread; the tray icon (pystray) runs on its own thread and
asks for the panel through :meth:`Flyout.request_toggle`, which is thread-safe.
"""

from __future__ import annotations

import queue
import sys
import time
from typing import Callable, Optional

WIDTH, HEIGHT = 320, 214
MARGIN = 12

LIGHT = {"bg": "#f9f9fb", "fg": "#1d2330", "muted": "#677085", "line": "#e2e5eb",
         "accent": "#2f6fde", "button": "#ffffff", "button_active": "#eef1f6"}
DARK = {"bg": "#202227", "fg": "#e6e9ef", "muted": "#959cab", "line": "#33373f",
        "accent": "#6d9cf2", "button": "#2b2e35", "button_active": "#363a42"}


def place_near(cursor: tuple[int, int], size: tuple[int, int],
               work_area: tuple[int, int, int, int]) -> tuple[int, int]:
    """Top-left corner for a panel of *size* next to *cursor*, kept inside *work_area*.

    The tray sits at a screen edge, so the panel goes on the side of the cursor
    with more room (above it for a bottom taskbar, like the Windows volume flyout).
    """
    (cx, cy), (w, h), (left, top, right, bottom) = cursor, size, work_area
    x = cx - w + MARGIN if cx + w // 2 > right else cx - w // 2
    y = cy - h - MARGIN if cy - top > bottom - cy else cy + MARGIN
    x = min(max(x, left + MARGIN), right - w - MARGIN)
    y = min(max(y, top + MARGIN), bottom - h - MARGIN)
    return x, y


def _work_area(root) -> tuple[int, int, int, int]:
    """The desktop minus the taskbar (Windows), else the whole screen."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        rect = wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):  # SPI_GETWORKAREA
            return rect.left, rect.top, rect.right, rect.bottom
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()


def _dark_mode() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
            return winreg.QueryValueEx(key, "AppsUseLightTheme")[0] == 0
    except OSError:
        return False


class Flyout:
    """The panel. ``get_status`` returns the latest player status (or None);
    ``send(action, body=None)`` posts a control action and returns the new status;
    ``start_server()``, if given, starts the server when it isn't reachable."""

    def __init__(self, get_status: Callable[[], Optional[dict]], send: Callable,
                 start_server: Optional[Callable[[], None]] = None):
        import tkinter as tk
        from tkinter import ttk

        if sys.platform == "win32":
            try:  # crisp text on high-DPI screens
                import ctypes
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except (AttributeError, OSError):
                pass

        self._get_status, self._send, self._start_server = get_status, send, start_server
        self._requests: "queue.Queue[str]" = queue.Queue()
        self._dragging_until = 0.0
        self._volume_job = None
        self._shown_at = 0.0
        self._hidden_at = 0.0
        c = DARK if _dark_mode() else LIGHT

        self.root = root = tk.Tk()
        root.withdraw()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg=c["line"])  # 1px border around the body frame

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Fly.TFrame", background=c["bg"])
        style.configure("Fly.TLabel", background=c["bg"], foreground=c["fg"], font=("Segoe UI", 10))
        style.configure("Title.TLabel", background=c["bg"], foreground=c["fg"], font=("Segoe UI Semibold", 11))
        style.configure("Muted.TLabel", background=c["bg"], foreground=c["muted"], font=("Segoe UI", 9))
        style.configure("Fly.TButton", background=c["button"], foreground=c["fg"], bordercolor=c["line"],
                        lightcolor=c["button"], darkcolor=c["button"], focusthickness=0, padding=(10, 4),
                        font=("Segoe UI", 10))
        style.map("Fly.TButton", background=[("active", c["button_active"]), ("disabled", c["bg"])],
                  foreground=[("disabled", c["muted"])])
        style.configure("Fly.Horizontal.TScale", background=c["accent"], troughcolor=c["line"],
                        bordercolor=c["bg"], lightcolor=c["accent"], darkcolor=c["accent"])

        body = ttk.Frame(root, style="Fly.TFrame", padding=(14, 12))
        body.pack(fill="both", expand=True, padx=1, pady=1)
        self.title = ttk.Label(body, text="AdjutantVoice", style="Title.TLabel")
        self.title.pack(anchor="w")
        self.now = ttk.Label(body, text="", style="Muted.TLabel", wraplength=WIDTH - 40)
        self.now.pack(anchor="w", pady=(2, 8), fill="x")

        row = ttk.Frame(body, style="Fly.TFrame")
        row.pack(fill="x")
        ttk.Label(row, text="Volume", style="Fly.TLabel").pack(side="left")
        self.volume_label = ttk.Label(row, text="100%", style="Fly.TLabel", width=5, anchor="e")
        self.volume_label.pack(side="right")
        self.volume = tk.DoubleVar(value=100)
        self.scale = ttk.Scale(row, from_=0, to=100, orient="horizontal", variable=self.volume,
                               style="Fly.Horizontal.TScale", command=self._on_slide)
        self.scale.pack(side="left", fill="x", expand=True, padx=10)

        buttons = ttk.Frame(body, style="Fly.TFrame")
        buttons.pack(fill="x", pady=(12, 0))
        self.pause = ttk.Button(buttons, text="Pause", style="Fly.TButton", command=lambda: self._do("toggle"))
        self.skip = ttk.Button(buttons, text="Skip", style="Fly.TButton", command=lambda: self._do("skip"))
        self.mute = ttk.Button(buttons, text="Mute", style="Fly.TButton", command=lambda: self._do("toggle-mute"))
        for b in (self.pause, self.skip, self.mute):
            b.pack(side="left", padx=(0, 6))

        model = ttk.Frame(body, style="Fly.TFrame")
        model.pack(fill="x", pady=(12, 0))
        self.model = ttk.Label(model, text="", style="Muted.TLabel")
        self.model.pack(side="left")
        self.model_button = ttk.Button(model, text="Free memory", style="Fly.TButton", command=self._model_action)
        self.model_button.pack(side="right")

        root.bind("<Escape>", lambda _e: self.hide())
        root.after(50, self._tick)

    # --- thread-safe entry point --------------------------------------------------------

    def request_toggle(self) -> None:
        self._requests.put("toggle")

    def request_show(self) -> None:
        self._requests.put("show")

    def request_quit(self) -> None:
        self._requests.put("quit")

    # --- Tk thread ---------------------------------------------------------------------------

    def run(self) -> None:
        self.root.mainloop()

    def show(self) -> None:
        x, y = place_near(self.root.winfo_pointerxy(), (WIDTH, HEIGHT), _work_area(self.root))
        self.root.geometry(f"{WIDTH}x{HEIGHT}+{x}+{y}")
        self._refresh(force_volume=True)
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()
        self._shown_at = time.monotonic()

    def hide(self) -> None:
        if self.visible():
            self._hidden_at = time.monotonic()
        self.root.withdraw()

    def visible(self) -> bool:
        return self.root.state() != "withdrawn"

    def _tick(self) -> None:
        try:
            while True:
                request = self._requests.get_nowait()
                if request == "quit":
                    self.root.destroy()
                    return
                if request == "show":
                    self.show()
                elif self.visible():
                    self.hide()
                elif time.monotonic() - self._hidden_at > 0.4:
                    # (a click on the tray icon first takes focus and closes the panel;
                    # that same click shouldn't reopen it)
                    self.show()
        except queue.Empty:
            pass
        if self.visible():
            # Close when another window takes focus (allow a moment for our own focus to land).
            if time.monotonic() - self._shown_at > 0.4 and self.root.focus_displayof() is None:
                self.hide()
            else:
                self._refresh()
        self.root.after(100, self._tick)

    def _refresh(self, force_volume: bool = False) -> None:
        status = self._get_status()
        up = status is not None
        for b in (self.pause, self.skip, self.mute):
            b.state(["!disabled"] if up else ["disabled"])
        self.scale.state(["!disabled"] if up else ["disabled"])
        if not up:
            self.title.configure(text="AdjutantVoice — server not reachable")
            self.now.configure(text="")
            self.model.configure(text="")
            self.model_button.configure(text="Start server")
            self.model_button.state(["!disabled"] if self._start_server else ["disabled"])
            return
        from adjutantvoice.tray import can_free, model_text

        self.model.configure(text=f"Model: {model_text(status)}")
        self.model_button.configure(text="Free memory")
        self.model_button.state(["!disabled"] if can_free(status) else ["disabled"])
        queued = len(status["queue"])
        self.title.configure(text=f"AdjutantVoice — {status['state']}" + (f", {queued} queued" if queued else ""))
        current = status["current"]["text"] if status["current"] else ""
        self.now.configure(text=f"“{current[:110]}”" if current else "")
        self.pause.configure(text="Resume" if status["paused"] else "Pause")
        self.mute.configure(text="Unmute" if status["muted"] else "Mute")
        self.skip.state(["!disabled"] if status["current"] else ["disabled"])
        if force_volume or time.monotonic() > self._dragging_until:
            pct = round(status["volume"] * 100)
            self.volume.set(pct)
            self.volume_label.configure(text=f"{pct}%")

    def _on_slide(self, _value) -> None:
        pct = round(self.volume.get())
        self.volume_label.configure(text=f"{pct}%")
        self._dragging_until = time.monotonic() + 1.0  # don't let polling yank the slider back
        if self._volume_job is not None:
            self.root.after_cancel(self._volume_job)
        self._volume_job = self.root.after(120, lambda: self._send("volume", {"value": pct / 100}))

    def _model_action(self) -> None:
        if self._get_status() is None:
            if self._start_server:
                self._start_server()
                self.model.configure(text="Starting the server…")
        else:
            self._do("free-memory")

    def _do(self, action: str) -> None:
        self._send(action)
        self._refresh()
