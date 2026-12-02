"""Tests for adjutantvoice.player with a fake audio output (no sound device needed)."""

import threading
import time

import numpy as np
import pytest

from adjutantvoice.player import Player

RATE = 1000  # samples per second for the fake output


class FakeOutput:
    """'Plays' a clip in real time in small blocks, honouring pause, volume and stop."""

    def __init__(self):
        self.played = []          # (text-tag, start, end, volume, completed)
        self.lock = threading.Lock()

    def play(self, samples, rate, ctl):
        start = time.monotonic()
        pos, block = 0, rate // 50
        while pos < len(samples):
            if ctl.stop.is_set():
                break
            if not ctl.paused:
                pos += block
            time.sleep(block / rate)
        with self.lock:
            self.played.append((int(samples[0]), start, time.monotonic(), ctl.volume, pos >= len(samples)))


def clip(tag, seconds=0.2):
    return np.full(int(RATE * seconds), tag, dtype=np.float32)


def wait_until(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def player(tmp_settings, monkeypatch):
    monkeypatch.setattr(tmp_settings, "speak_gap_seconds", 0.2)
    out = FakeOutput()
    p = Player(output=out, state_path=tmp_settings.player_state_path)
    p.out = out
    return p


def speak(player, tag, seconds=0.2):
    c = player.reserve(str(tag))
    if c is not None:
        player.fill(c, clip(tag, seconds), RATE)
    return c


def test_clips_play_in_reservation_order_with_a_gap(player):
    first = player.reserve("1")
    second = player.reserve("2")
    player.fill(second, clip(2), RATE)   # second is ready first...
    time.sleep(0.1)
    player.fill(first, clip(1), RATE)    # ...but first was reserved first

    assert wait_until(lambda: len(player.out.played) == 2)
    (t1, _, end1, _, _), (t2, start2, _, _, _) = player.out.played
    assert (t1, t2) == (1, 2)
    assert start2 - end1 >= 0.2 - 0.03


def test_cancelled_reservation_does_not_block_the_queue(player):
    stuck = player.reserve("never filled")
    speak(player, 7)
    player.cancel(stuck)

    assert wait_until(lambda: len(player.out.played) == 1)
    assert player.out.played[0][0] == 7
    assert any(h["status"] == "failed" for h in player.status()["history"])


def test_pause_freezes_and_resume_continues(player):
    player.pause()
    speak(player, 3)
    time.sleep(0.3)
    assert player.out.played == [] and player.status()["state"] == "paused"

    player.resume()
    assert wait_until(lambda: len(player.out.played) == 1)
    assert player.out.played[0][4] is True  # played to the end


def test_pause_mid_clip_holds_position(player):
    speak(player, 4, seconds=0.4)
    assert wait_until(lambda: player.status()["state"] == "speaking")
    player.pause()
    time.sleep(0.4)
    assert player.out.played == []          # still holding the clip
    player.resume()
    assert wait_until(lambda: len(player.out.played) == 1)
    _, start, end, _, completed = player.out.played[0]
    assert completed and end - start >= 0.75  # 0.4 s of audio + ~0.4 s paused


def test_skip_stops_current_and_queue_continues(player):
    speak(player, 5, seconds=2.0)
    speak(player, 6)
    assert wait_until(lambda: player.status()["state"] == "speaking")
    player.skip()

    assert wait_until(lambda: len(player.out.played) == 2)
    assert player.out.played[0][0] == 5 and player.out.played[0][4] is False
    assert player.out.played[1][0] == 6


def test_clear_drops_waiting_clips(player):
    player.pause()
    speak(player, 1)
    speak(player, 2)
    player.clear()
    player.resume()
    time.sleep(0.3)

    assert player.out.played == []
    assert [h["status"] for h in player.status()["history"]] == ["dropped", "dropped"]


def test_mute_stops_drops_and_refuses_new_messages(player):
    speak(player, 1, seconds=2.0)
    speak(player, 2)
    assert wait_until(lambda: player.status()["state"] == "speaking")
    player.set_muted(True)

    assert player.reserve("while muted") is None
    assert wait_until(lambda: len(player.out.played) == 1)
    time.sleep(0.3)
    assert len(player.out.played) == 1 and player.out.played[0][4] is False
    assert player.status()["state"] == "muted"


def test_volume_is_applied_and_clamped(player):
    player.set_volume(0.3)
    speak(player, 1)
    assert wait_until(lambda: len(player.out.played) == 1)
    assert player.out.played[0][3] == pytest.approx(0.3)
    player.set_volume(7)
    assert player.volume == 1.0


def test_volume_and_mute_persist(player, tmp_settings):
    player.set_volume(0.4)
    player.set_muted(True)

    again = Player(output=FakeOutput(), state_path=tmp_settings.player_state_path)

    assert again.volume == pytest.approx(0.4) and again.muted is True


def test_replay_requeues_a_played_clip(player):
    speak(player, 9)
    assert wait_until(lambda: len(player.out.played) == 1)
    played_id = player.status()["history"][0]["id"]

    assert player.replay(played_id) is True
    assert wait_until(lambda: len(player.out.played) == 2)
    assert player.out.played[1][0] == 9


def test_fill_reports_clips_ahead(player):
    player.pause()
    speak(player, 1)
    c = player.reserve("2")
    assert player.fill(c, clip(2), RATE) == 1


def test_server_can_start_paused(tmp_settings, monkeypatch):
    from adjutantvoice import player as player_module

    monkeypatch.setattr(player_module, "_player", None)
    monkeypatch.setattr(tmp_settings, "start_paused", True)
    p = player_module.get_player()
    try:
        assert p.paused is True and p.status()["state"] == "paused"
    finally:
        monkeypatch.setattr(player_module, "_player", None)
