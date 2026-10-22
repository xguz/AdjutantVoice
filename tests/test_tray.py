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
