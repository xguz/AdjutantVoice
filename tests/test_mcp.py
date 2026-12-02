"""Tests for the adjutantvoice.mcp tool functions.

`@mcp.tool(...)` leaves the underlying function directly callable, so these
tests call `tts_file` / `tts_stream` / `tts_speak` as plain functions rather
than going through a real MCP transport. `tts.synthesize` itself is mocked
directly (see test_tts.py for coverage of that layer).
"""

import subprocess

import pytest

from adjutantvoice import mcp as mcp_module
from adjutantvoice import tts


@pytest.fixture(autouse=True)
def fake_synthesize(monkeypatch):
    monkeypatch.setattr(tts, "synthesize", lambda text: b"FAKE_MP3")
    monkeypatch.setattr(tts, "synthesize_with_duration", lambda text: (b"FAKE_MP3", 3.2))


# ---------------------------------------------------------------------------
# tts_file
# ---------------------------------------------------------------------------

def test_tts_file_writes_mp3_to_output_dir(tmp_settings, tmp_path):
    # In production, mcp.py's lifespan creates tts_output_dir on startup
    # (see _lifespan in mcp.py) — replicate that here since we call the
    # tool function directly without going through the real lifespan.
    tmp_settings.tts_output_dir.mkdir(parents=True, exist_ok=True)

    text_file = tmp_path / "notes.txt"
    text_file.write_text("hello there", encoding="utf-8")

    out_path_str = mcp_module.tts_file(str(text_file), ctx=None)

    out_path = tmp_path
    assert out_path_str.endswith(".mp3")
    from pathlib import Path
    written = Path(out_path_str)
    assert written.exists()
    assert written.read_bytes() == b"FAKE_MP3"
    assert written.parent == tmp_settings.tts_output_dir.resolve()


def test_tts_file_raises_if_missing(tmp_settings):
    with pytest.raises(FileNotFoundError):
        mcp_module.tts_file("/nonexistent/path/notes.txt", ctx=None)


# ---------------------------------------------------------------------------
# tts_stream
# ---------------------------------------------------------------------------

def test_tts_stream_returns_raw_bytes():
    result = mcp_module.tts_stream("hello there", ctx=None)
    assert result == b"FAKE_MP3"


# ---------------------------------------------------------------------------
# start
# ---------------------------------------------------------------------------

def test_start_http_uses_selector_loop_on_windows(monkeypatch):
    calls = []
    monkeypatch.setattr(mcp_module.sys, "platform", "win32")
    monkeypatch.setattr(mcp_module.asyncio, "set_event_loop_policy", lambda p: calls.append(type(p).__name__))
    monkeypatch.setattr(mcp_module.asyncio, "WindowsSelectorEventLoopPolicy", type("WindowsSelectorEventLoopPolicy", (), {}), raising=False)
    monkeypatch.setattr(mcp_module.mcp, "run", lambda **kw: calls.append(kw))

    mcp_module.start(transport="streamable-http", port=1234)

    assert calls == ["WindowsSelectorEventLoopPolicy", {"transport": "streamable-http", "port": 1234}]


def test_start_stdio_leaves_event_loop_alone(monkeypatch):
    calls = []
    monkeypatch.setattr(mcp_module.asyncio, "set_event_loop_policy", lambda p: calls.append("policy"))
    monkeypatch.setattr(mcp_module.mcp, "run", lambda **kw: calls.append(kw))

    mcp_module.start(transport="stdio")

    assert calls == [{}]


# ---------------------------------------------------------------------------
# tts_speak (queued playback)
# ---------------------------------------------------------------------------

class _SilentOutput:
    def play(self, samples, rate, ctl):
        pass


@pytest.fixture
def player(monkeypatch, tmp_settings):
    import numpy as np

    from adjutantvoice.player import Player

    p = Player(output=_SilentOutput(), state_path=tmp_settings.player_state_path)
    monkeypatch.setattr(mcp_module, "get_player", lambda: p)
    # fake_synthesize returns b"FAKE_MP3"; pretend it decodes to 0.1 s of audio
    monkeypatch.setattr(mcp_module.sf, "read", lambda *a, **k: (np.zeros((2400, 1), np.float32), 24000))
    return p


def test_tts_speak_returns_once_queued(player):
    player.pause()  # keep it in the queue so we can look at it

    result = mcp_module.tts_speak("hello there", ctx=None)

    assert result == "Queued 3.2 s of audio (playback is paused)."
    assert [c["text"] for c in player.status()["queue"]] == ["hello there"]


def test_tts_speak_reports_clips_ahead(player):
    player.pause()
    mcp_module.tts_speak("first", ctx=None)

    assert mcp_module.tts_speak("second", ctx=None) == \
        "Queued 3.2 s of audio (playback is paused, 1 clip(s) ahead of it)."


def test_tts_speak_while_muted_skips_synthesis(player, monkeypatch):
    player.set_muted(True)
    monkeypatch.setattr(tts, "synthesize_with_duration", lambda text: pytest.fail("synthesized while muted"))

    assert mcp_module.tts_speak("hello", ctx=None) == "Muted: the message was not spoken."


def test_tts_speak_failure_releases_its_place(player, monkeypatch):
    player.pause()

    def _boom(text):
        raise RuntimeError("TTS worker died")

    monkeypatch.setattr(tts, "synthesize_with_duration", _boom)
    with pytest.raises(RuntimeError, match="worker died"):
        mcp_module.tts_speak("hello", ctx=None)

    assert player.status()["queue"] == []
    assert player.status()["history"][0]["status"] == "failed"


# ---------------------------------------------------------------------------
# /control endpoints
# ---------------------------------------------------------------------------

@pytest.fixture
def control(player):
    from starlette.testclient import TestClient

    # No `with`: the MCP lifespan (which loads the model) doesn't run.
    return TestClient(mcp_module.mcp.http_app(), base_url="http://127.0.0.1:8222")


OK = {"X-AdjutantVoice": "1"}


def test_control_status(control):
    r = control.get("/control/status")
    assert r.status_code == 200
    assert r.json()["state"] == "idle"


def test_control_actions_change_the_player(control, player):
    assert control.post("/control/pause", headers=OK).json()["paused"] is True
    assert control.post("/control/toggle", headers=OK).json()["paused"] is False
    assert control.post("/control/volume", headers=OK, json={"value": 0.25}).json()["volume"] == 0.25
    assert control.post("/control/toggle-mute", headers=OK).json()["muted"] is True
    assert player.muted is True


def test_control_status_reports_the_model(control, monkeypatch):
    monkeypatch.setattr(mcp_module.engine, "worker_status",
                        lambda: {"loaded": True, "memory_bytes": 2 * 2**30, "can_free": True})
    assert control.get("/control/status").json()["model"]["loaded"] is True


def test_control_free_memory_stops_the_worker(control, monkeypatch):
    calls = []
    monkeypatch.setattr(mcp_module.engine, "free_memory", lambda: calls.append(1) or True)
    monkeypatch.setattr(mcp_module.engine, "worker_status",
                        lambda: {"loaded": not calls, "memory_bytes": None, "can_free": True})
    r = control.post("/control/free-memory", headers=OK)
    assert r.status_code == 200 and calls == [1]
    assert r.json()["model"]["loaded"] is False
    assert control.post("/control/free-memory").status_code == 403  # header still required


def test_control_post_requires_header(control, player):
    r = control.post("/control/pause")
    assert r.status_code == 403
    assert player.paused is False


def test_control_rejects_non_local_host(control):
    assert control.get("/control/status", headers={"Host": "evil.example"}).status_code == 403
    assert control.post("/control/pause", headers={**OK, "Host": "evil.example"}).status_code == 403


def test_control_bad_requests(control):
    assert control.post("/control/explode", headers=OK).status_code == 404
    assert control.post("/control/volume", headers=OK, json={}).status_code == 400


def test_control_page_is_served(control):
    r = control.get("/control")
    assert r.status_code == 200 and "AdjutantVoice" in r.text
