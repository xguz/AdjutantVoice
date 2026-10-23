"""Tests for the tray's pure helpers (no tray icon is shown)."""

import pytest

from adjutantvoice import tray


def status(**over):
    base = {"state": "idle", "paused": False, "muted": False, "volume": 0.5,
            "current": None, "queue": [], "history": []}
    return {**base, **over}


def test_state_of_unreachable_server_is_down():
    assert tray.state_of(None) == "down"
    assert tray.state_of(status(state="paused")) == "paused"


def test_tooltip_summarises_and_fits_windows_limit():
    text = tray.tooltip(status(state="speaking", queue=[{}, {}],
                               current={"text": "x" * 500}))
    assert text.startswith("AdjutantVoice: speaking, 2 queued, volume 50%")
    assert len(text) <= 127
    assert tray.tooltip(None) == "AdjutantVoice: server not reachable"


def test_menu_labels_escape_ampersands_and_truncate():
    assert tray._label({"text": "R&D update"}) == "R&&D update"
    assert len(tray._label({"text": "y" * 200})) == 48


@pytest.mark.parametrize("state", list(tray.COLORS))
def test_icon_drawn_for_every_state(state):
    pytest.importorskip("PIL")
    img = tray.icon_image(state)
    assert img.size == (64, 64)


# ---------------------------------------------------------------------------
# flyout panel
# ---------------------------------------------------------------------------

from adjutantvoice.tray_flyout import place_near  # noqa: E402

SCREEN = (0, 0, 1920, 1032)  # work area above a bottom taskbar


def test_panel_opens_above_a_bottom_tray_and_stays_on_screen():
    x, y = place_near((1850, 1060), (320, 172), SCREEN)
    assert y + 172 <= 1032 - 12          # above the taskbar
    assert x + 320 <= 1920 - 12          # not off the right edge
    assert x < 1850                      # extends left from the cursor


def test_panel_opens_below_a_top_taskbar():
    x, y = place_near((1850, 10), (320, 172), (0, 40, 1920, 1080))
    assert y >= 40 + 12


def test_panel_centred_on_cursor_when_there_is_room():
    x, _ = place_near((900, 1060), (320, 172), SCREEN)
    assert x == 900 - 160


def test_flyout_builds_and_refreshes():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk(); root.destroy()
    except tk.TclError:
        pytest.skip("no display")
    from adjutantvoice.tray_flyout import Flyout

    sent = []
    status = {"state": "paused", "paused": True, "muted": False, "volume": 0.4,
              "current": {"text": "Hello"}, "queue": [{}], "history": []}
    f = Flyout(get_status=lambda: status, send=lambda a, b=None: sent.append((a, b)) or status)
    try:
        f._refresh(force_volume=True)
        assert f.pause.cget("text") == "Resume"
        assert round(f.volume.get()) == 40
        assert "paused, 1 queued" in f.title.cget("text")
        f._do("skip")
        assert sent == [("skip", None)]
    finally:
        f.root.destroy()


def test_quit_leaves_a_marker_and_starting_removes_it(monkeypatch, tmp_path):
    from adjutantvoice.config import settings

    marker = tmp_path / "tray.quit"
    monkeypatch.setattr(settings, "tray_quit_marker", marker)
    t = tray.Tray(tray.ControlClient("http://127.0.0.1:1"))

    class FakeIcon:
        stopped = False
        def stop(self):
            self.stopped = True

    icon = FakeIcon()
    t._quit(icon, None)
    assert marker.exists() and icon.stopped

    monkeypatch.setattr(tray.Tray, "run", lambda self: None)
    tray.main()
    assert not marker.exists()
