"""Tests for backend selection and the OpenVINO TTS module's voice/model resolution."""

import pytest

from adjutantvoice import backends, ov_tts


def test_backend_selects_module(monkeypatch, tmp_settings):
    monkeypatch.setattr(tmp_settings, "backend", "openvino")
    assert backends.tts_module() is ov_tts


def test_unknown_backend_is_rejected(monkeypatch, tmp_settings):
    monkeypatch.setattr(tmp_settings, "backend", "tensorflow")
    with pytest.raises(ValueError, match="Unknown AV_BACKEND"):
        backends.tts_module()


def test_load_without_export_explains_what_to_do(monkeypatch, tmp_settings, tmp_path):
    monkeypatch.setattr(tmp_settings, "openvino_dir", tmp_path / "missing")
    with pytest.raises(RuntimeError, match="av openvino export"):
        ov_tts.load()
    assert ov_tts.is_loaded() is False


def test_voice_resolution_prefers_user_clone(monkeypatch, tmp_settings, tmp_path):
    monkeypatch.setattr(tmp_settings, "openvino_dir", tmp_path / "ov")
    voices = tmp_path / "ov" / "voices"
    voices.mkdir(parents=True)
    tmp_settings.voice_clone_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_settings.voice_clone_path.write_bytes(b"pkl")
    (voices / f"{tmp_settings.voice_clone_path.stem}.npz").write_bytes(b"npz")

    assert ov_tts.voice_npz_path() == voices / f"{tmp_settings.voice_clone_path.stem}.npz"


def test_voice_resolution_falls_back_to_bundled(monkeypatch, tmp_settings, tmp_path):
    monkeypatch.setattr(tmp_settings, "openvino_dir", tmp_path / "ov")
    voices = tmp_path / "ov" / "voices"
    voices.mkdir(parents=True)
    tmp_settings.bundled_voice_clone_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_settings.bundled_voice_clone_path.write_bytes(b"pkl")
    (voices / f"{ov_tts.BUNDLED_VOICE_NAME}.npz").write_bytes(b"npz")

    assert ov_tts.voice_npz_path() == voices / f"{ov_tts.BUNDLED_VOICE_NAME}.npz"


def test_unexported_clone_asks_for_export(monkeypatch, tmp_settings, tmp_path):
    monkeypatch.setattr(tmp_settings, "openvino_dir", tmp_path / "ov")
    tmp_settings.voice_clone_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_settings.voice_clone_path.write_bytes(b"pkl")  # created after the last export

    with pytest.raises(RuntimeError, match="has not been exported"):
        ov_tts.voice_npz_path()


def test_no_clone_anywhere_means_instruct_mode(monkeypatch, tmp_settings, tmp_path):
    monkeypatch.setattr(tmp_settings, "openvino_dir", tmp_path / "ov")
    assert ov_tts.voice_npz_path() is None


def test_synthesize_requires_load():
    with pytest.raises(RuntimeError, match="not loaded"):
        ov_tts.synthesize("hello")
