"""
PyTorch-free OmniVoice inference on OpenVINO.

A port of the inference path of ``omnivoice.models.omnivoice.OmniVoice``
(k2-fsa/OmniVoice, Apache-2.0): prompt construction, duration estimation,
the iterative unmasking decoder, long-text chunking and audio
post-processing. The two neural networks — one LLM decoding step and the
audio decoder — run as OpenVINO models written by
:mod:`adjutantvoice.openvino_export`.

Neither torch nor transformers is imported here. OmniVoice's own torch-free
helpers (duration rules, text chunking, language and voice-design tables)
are loaded straight from their files, because importing the ``omnivoice``
package would pull in torch via its ``__init__``.
"""

from __future__ import annotations

import difflib
import importlib.machinery
import importlib.util
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np


# ---------------------------------------------------------------------------
# OmniVoice's torch-free helpers
# ---------------------------------------------------------------------------

def _omnivoice_util(name: str):
    """Load ``omnivoice/utils/<name>.py`` without running ``omnivoice/__init__.py``."""
    key = f"_adjutantvoice_omnivoice_utils_{name}"
    if key not in sys.modules:
        # PathFinder searches sys.path directly: it neither imports omnivoice nor
        # trusts an already-imported (or stubbed) module in sys.modules.
        spec = importlib.machinery.PathFinder.find_spec("omnivoice")
        if spec is None or not spec.submodule_search_locations:
            raise ImportError("the omnivoice package is required (pip install omnivoice)")
        path = Path(next(iter(spec.submodule_search_locations))) / "utils" / f"{name}.py"
        mod_spec = importlib.util.spec_from_file_location(key, path)
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[key] = module
        mod_spec.loader.exec_module(module)
    return sys.modules[key]


# Same as omnivoice.models.omnivoice._NONVERBAL_PATTERN.
_NONVERBAL_PATTERN = re.compile(
    r"\[(laughter|sigh|confirmation-en|question-en|question-ah|question-oh|"
    r"question-ei|question-yi|surprise-ah|surprise-oh|surprise-wa|"
    r"surprise-yo|dissatisfaction-hnn)\]"
)


def _combine_text(text: str, ref_text: Optional[str] = None) -> str:
    """Port of ``omnivoice.models.omnivoice._combine_text``."""
    full_text = ref_text.strip() + " " + text.strip() if ref_text else text.strip()
    full_text = re.sub(r"[\r\n]+", "", full_text)
    full_text = full_text.replace("（", "(").replace("）", ")")
    full_text = re.sub(r"[ \t]+", " ", full_text)
    chinese_range = r"[一-鿿]"
    return re.sub(rf"(?<={chinese_range})\s+|\s+(?={chinese_range})", "", full_text)


def _resolve_language(language: Optional[str]) -> Optional[str]:
    """Port of ``omnivoice.models.omnivoice._resolve_language`` (unknown -> None)."""
    if language is None or language.lower() == "none":
        return None
    lang_map = _omnivoice_util("lang_map")
    if language in lang_map.LANG_IDS:
        return language
    return lang_map.LANG_NAME_TO_ID.get(language.lower())


def _resolve_instruct(instruct: Optional[str], use_zh: bool = False) -> Optional[str]:
    """Port of ``omnivoice.models.omnivoice._resolve_instruct``.

    Validates and normalises a voice-design instruct such as ``"female, low pitch"``.
    """
    if instruct is None or not instruct.strip():
        return None
    vd = _omnivoice_util("voice_design")
    instruct_str = instruct.strip()
    raw_items = [x for x in re.split(r"\s*[,，]\s*", instruct_str) if x]

    unknown, normalised = [], []
    for raw in raw_items:
        n = raw.strip().lower()
        if n in vd._INSTRUCT_ALL_VALID:
            normalised.append(n)
        else:
            sug = difflib.get_close_matches(n, vd._INSTRUCT_ALL_VALID, n=1, cutoff=0.6)
            unknown.append((raw, n, sug[0] if sug else None))
    if unknown:
        lines = [
            f"  '{raw}' -> '{n}' (unsupported" + (f"; did you mean '{sug}'?)" if sug else ")")
            for raw, n, sug in unknown
        ]
        raise ValueError(
            f"Unsupported instruct items found in {instruct_str}:\n" + "\n".join(lines)
            + "\n\nValid English items: " + ", ".join(sorted(vd._INSTRUCT_VALID_EN))
            + "\nValid Chinese items: " + "，".join(sorted(vd._INSTRUCT_VALID_ZH))
        )

    has_dialect = any(n.endswith("话") for n in normalised)
    has_accent = any(" accent" in n for n in normalised)
    if has_dialect and has_accent:
        raise ValueError("Cannot mix Chinese dialect and English accent in a single instruct.")
    if has_dialect:
        use_zh = True
    elif has_accent:
        use_zh = False

    table = vd._INSTRUCT_EN_TO_ZH if use_zh else vd._INSTRUCT_ZH_TO_EN
    normalised = [table.get(n, n) for n in normalised]

    conflicts = [hits for cat in vd._INSTRUCT_MUTUALLY_EXCLUSIVE
                 if len(hits := [n for n in normalised if n in cat]) > 1]
    if conflicts:
        raise ValueError(
            "Conflicting instruct items within the same category: "
            + "; ".join(" vs ".join(f"'{x}'" for x in group) for group in conflicts)
        )
    has_zh = any(any("一" <= c <= "鿿" for c in n) for n in normalised)
    return ("，" if has_zh else ", ").join(normalised)


# --- audio post-processing: ports of omnivoice.utils.audio (that module imports torch) ---

def _to_segment(audio: np.ndarray, sample_rate: int):
    from pydub import AudioSegment

    audio_int = (audio * 32768.0).clip(-32768, 32767).astype(np.int16)
    if audio_int.shape[0] > 1:
        audio_int = audio_int.T.flatten()
    return AudioSegment(data=audio_int.tobytes(), sample_width=2,
                        frame_rate=sample_rate, channels=audio.shape[0])


def _from_segment(seg) -> np.ndarray:
    data = np.array(seg.get_array_of_samples()).astype(np.float32) / 32768.0
    return data[np.newaxis, :] if seg.channels == 1 else data.reshape(-1, seg.channels).T


def remove_silence(audio: np.ndarray, sampling_rate: int, mid_sil: int = 300,
                   lead_sil: int = 100, trail_sil: int = 300) -> np.ndarray:
    """Remove middle silences longer than *mid_sil* ms and trim edges. ``audio``: (C, T)."""
    from pydub import AudioSegment
    from pydub.silence import detect_leading_silence, split_on_silence

    wave = _to_segment(audio, sampling_rate)
    if mid_sil > 0:
        segments = split_on_silence(wave, min_silence_len=mid_sil, silence_thresh=-50,
                                    keep_silence=mid_sil, seek_step=10)
        wave = AudioSegment.silent(duration=0)
        for seg in segments:
            wave += seg
    start = max(0, detect_leading_silence(wave, silence_threshold=-50) - lead_sil)
    wave = wave[start:].reverse()
    start = max(0, detect_leading_silence(wave, silence_threshold=-50) - trail_sil)
    wave = wave[start:].reverse()
    return _from_segment(wave)


def fade_and_pad_audio(audio: np.ndarray, pad_duration: float = 0.1,
                       fade_duration: float = 0.1, sample_rate: int = 24000) -> np.ndarray:
    """Fade in/out and pad with silence to prevent clicks. ``audio``: (C, T)."""
    if audio.shape[-1] == 0:
        return audio
    fade_samples = int(fade_duration * sample_rate)
    pad_samples = int(pad_duration * sample_rate)
    processed = audio.copy()
    k = min(fade_samples, processed.shape[-1] // 2)
    if k > 0:
        processed[..., :k] *= np.linspace(0, 1, k, dtype=np.float32)[np.newaxis, :]
        processed[..., -k:] *= np.linspace(1, 0, k, dtype=np.float32)[np.newaxis, :]
    if pad_samples > 0:
        silence = np.zeros((processed.shape[0], pad_samples), dtype=processed.dtype)
        processed = np.concatenate([silence, processed, silence], axis=-1)
    return processed


def cross_fade_chunks(chunks: list[np.ndarray], sample_rate: int,
                      silence_duration: float = 0.3) -> np.ndarray:
    """Join (C, T) chunks with a short silence and cross-fades at the seams."""
    if len(chunks) == 1:
        return chunks[0]
    fade_n = int(silence_duration * sample_rate) // 3
    merged = chunks[0].copy()
    for chunk in chunks[1:]:
        fout_n = min(fade_n, merged.shape[-1])
        if fout_n > 0:
            merged[..., -fout_n:] *= np.linspace(1, 0, fout_n, dtype=np.float32)[np.newaxis, :]
        fade_in = chunk.copy()
        fin_n = min(fade_n, fade_in.shape[-1])
        if fin_n > 0:
            fade_in[..., :fin_n] *= np.linspace(0, 1, fin_n, dtype=np.float32)[np.newaxis, :]
        silence = np.zeros((chunks[0].shape[0], fade_n), dtype=np.float32)
        merged = np.concatenate([merged, silence, fade_in], axis=-1)
    return merged


# ---------------------------------------------------------------------------
# Numeric helpers (numpy versions of the torch ones in omnivoice)
# ---------------------------------------------------------------------------

def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _gumbel_sample(logits: np.ndarray, temperature: float, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(logits.shape, dtype=np.float32)
    return logits / temperature - np.log(-np.log(u + 1e-10) + 1e-10)


def _filter_top_k(logits: np.ndarray, ratio: float = 0.1) -> np.ndarray:
    k = math.ceil(ratio * logits.shape[-1])
    idx = np.argpartition(-logits, k - 1, axis=-1)[..., :k]
    out = np.full_like(logits, -np.inf)
    np.put_along_axis(out, idx, np.take_along_axis(logits, idx, axis=-1), axis=-1)
    return out


def _linspace_like_torch(n_points: int) -> np.ndarray:
    """``torch.linspace(0, 1, n_points)`` bit for bit (float32).

    torch fills the first half counting up from the start and the second half
    counting down from the end; np.linspace rounds differently in the last bit,
    which can shift the unmasking schedule by a token.
    """
    if n_points == 1:
        return np.zeros(1, dtype=np.float32)
    step = np.float32(1.0) / np.float32(n_points - 1)
    i = np.arange(n_points, dtype=np.float32)
    up = i * step
    down = np.float32(1.0) - (np.float32(n_points - 1) - i) * step
    return np.where(np.arange(n_points) < n_points // 2, up, down).astype(np.float32)


def _time_steps(num_step: int, t_shift: float) -> list[float]:
    t = _linspace_like_torch(num_step + 1)
    t = np.float32(t_shift) * t / (np.float32(1) + np.float32(t_shift - 1) * t)
    return t.tolist()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@dataclass
class VoicePrompt:
    """A voice clone: reference audio tokens (C, T) plus its transcript and loudness."""
    ref_audio_tokens: np.ndarray
    ref_text: str
    ref_rms: Optional[float]

    @classmethod
    def load(cls, path: Path) -> "VoicePrompt":
        data = np.load(path, allow_pickle=False)
        rms = float(data["ref_rms"])
        return cls(data["ref_audio_tokens"].astype(np.int64), str(data["ref_text"]),
                   None if math.isnan(rms) else rms)


class _OVRunner:
    """Calls a compiled OpenVINO model and returns its first output as a numpy array."""

    def __init__(self, compiled):
        self._request = compiled.create_infer_request()

    def __call__(self, *inputs: np.ndarray) -> np.ndarray:
        return self._request.infer(list(inputs))[0].copy()


class OVOmniVoice:
    """OmniVoice inference without torch.

    Args:
        model_dir: output directory of ``av openvino export``.
        device: OpenVINO device (``"GPU"``, ``"CPU"``, ...).
        cache_dir: OpenVINO compiled-model cache (makes later starts fast).
        llm, decoder, tokenizer, duration_estimator: injectable for tests; built from *model_dir*
            when omitted. ``llm(input_ids, audio_mask, attention_mask) -> logits``
            and ``decoder(codes) -> audio`` take and return numpy arrays.
    """

    def __init__(self, model_dir: Path, device: str = "GPU", cache_dir: Optional[Path] = None,
                 *, llm: Optional[Callable] = None, decoder: Optional[Callable] = None,
                 tokenizer=None, duration_estimator=None,
                 rng: Optional[np.random.Generator] = None):
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.num_codebooks = cfg["num_audio_codebook"]
        self.mask_id = cfg["audio_mask_id"]
        self.frame_rate = cfg["frame_rate"]
        self.sampling_rate = cfg["sampling_rate"]
        self.generation = cfg["generation"]

        if tokenizer is None:
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer = tokenizer

        if llm is None or decoder is None:
            import openvino as ov
            core = ov.Core()
            if cache_dir is not None:
                core.set_property({"CACHE_DIR": str(cache_dir)})
            llm = llm or _OVRunner(core.compile_model(model_dir / "llm.xml", device))
            decoder = decoder or _OVRunner(core.compile_model(model_dir / "decoder.xml", device))
        self._llm = llm
        self._decoder = decoder
        self._duration = duration_estimator or _omnivoice_util("duration").RuleDurationEstimator()
        self._rng = rng or np.random.default_rng()

    # --- public -------------------------------------------------------------------------

    def generate(self, text: str, voice: Optional[VoicePrompt] = None,
                 instruct: Optional[str] = None, language: Optional[str] = None,
                 speed: Optional[float] = None, **overrides) -> np.ndarray:
        """Synthesise *text*; returns a float32 waveform at ``self.sampling_rate``.

        ``overrides`` replace generation-config fields (``num_step``,
        ``guidance_scale``, ``postprocess_output``, ...).
        """
        cfg = {**self.generation, **overrides}
        lang = _resolve_language(language)
        if instruct is not None:
            zh_re = _omnivoice_util("voice_design")._ZH_RE
            instruct = _resolve_instruct(instruct, use_zh=bool(text and zh_re.search(text)))
        ref_text = voice.ref_text if voice else None
        ref_tokens = voice.ref_audio_tokens if voice else None
        speed = speed or 1.0

        target_len = self._estimate_target_tokens(
            text, ref_text, ref_tokens.shape[-1] if ref_tokens is not None else None, speed)
        if target_len <= int(cfg["audio_chunk_threshold"] * self.frame_rate):
            token_chunks = [self._generate_tokens(text, target_len, ref_text, ref_tokens,
                                                  lang, instruct, cfg)]
        else:
            token_chunks = self._generate_chunked(text, target_len, ref_text, ref_tokens,
                                                  lang, instruct, speed, cfg)
        return self._decode_and_post_process(token_chunks, voice.ref_rms if voice else None, cfg)

    # --- prompt -------------------------------------------------------------------------

    def _encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def _tokenize_with_nonverbal_tags(self, text: str) -> list[int]:
        parts, last_end = [], 0
        for m in _NONVERBAL_PATTERN.finditer(text):
            if m.start() > last_end and (ids := self._encode(text[last_end:m.start()], False)):
                parts.append(ids)
            if ids := self._encode(m.group(), False):
                parts.append(ids)
            last_end = m.end()
        if last_end < len(text) and (ids := self._encode(text[last_end:], False)):
            parts.append(ids)
        return [i for p in parts for i in p] if parts else self._encode(text)

    def _estimate_target_tokens(self, text, ref_text, num_ref_audio_tokens, speed=1.0) -> int:
        if num_ref_audio_tokens is None or not ref_text:
            ref_text, num_ref_audio_tokens = "Nice to meet you.", 25
        est = self._duration.estimate_duration(text, ref_text, num_ref_audio_tokens)
        if speed > 0 and speed != 1.0:
            est = est / speed
        return max(1, int(est))

    def _prepare_inputs(self, text, num_target, ref_text, ref_tokens, lang, instruct, denoise):
        """(C, L) input ids and (L,) audio mask: style, text, [reference audio], masked target."""
        style = "<|denoise|>" if denoise and ref_tokens is not None else ""
        style += f"<|lang_start|>{lang or 'None'}<|lang_end|>"
        style += f"<|instruct_start|>{instruct or 'None'}<|instruct_end|>"
        text_ids = self._tokenize_with_nonverbal_tags(
            f"<|text_start|>{_combine_text(text, ref_text)}<|text_end|>")
        row = np.array(self._encode(style) + text_ids, dtype=np.int64)
        parts = [np.tile(row, (self.num_codebooks, 1))]
        if ref_tokens is not None:
            parts.append(ref_tokens.astype(np.int64))
        parts.append(np.full((self.num_codebooks, num_target), self.mask_id, dtype=np.int64))
        input_ids = np.concatenate(parts, axis=1)
        audio_start = input_ids.shape[1] - num_target - (ref_tokens.shape[-1] if ref_tokens is not None else 0)
        audio_mask = np.zeros(input_ids.shape[1], dtype=bool)
        audio_mask[audio_start:] = True
        return input_ids, audio_mask

    # --- iterative decoding -------------------------------------------------------------------

    def _generate_tokens(self, text, target_len, ref_text, ref_tokens, lang, instruct, cfg):
        """Port of ``OmniVoice._generate_iterative`` for one item: (C, target_len) tokens."""
        C, t_len = self.num_codebooks, target_len
        ids, amask = self._prepare_inputs(text, t_len, ref_text, ref_tokens, lang, instruct,
                                          cfg["denoise"])
        c_len = ids.shape[1]

        # Row 0: conditional (full prompt). Row 1: unconditional (target only, padded).
        batch_ids = np.full((2, C, c_len), self.mask_id, dtype=np.int64)
        batch_amask = np.zeros((2, c_len), dtype=bool)
        batch_attn = np.zeros((2, 1, c_len, c_len), dtype=bool)
        batch_ids[0], batch_amask[0], batch_attn[0] = ids, amask, True
        batch_ids[1, :, :t_len] = ids[:, -t_len:]
        batch_amask[1, :t_len] = amask[-t_len:]
        batch_attn[1, :, :t_len, :t_len] = True
        if c_len > t_len:
            pad = np.arange(t_len, c_len)
            batch_attn[1, :, pad, pad] = True

        tokens = np.full((C, t_len), self.mask_id, dtype=np.int64)
        num_step = int(cfg["num_step"])
        steps = _time_steps(num_step, cfg["t_shift"])
        total = rem = t_len * C
        schedule = []
        for step in range(num_step):
            num = rem if step == num_step - 1 else min(math.ceil(total * (steps[step + 1] - steps[step])), rem)
            schedule.append(int(num))
            rem -= int(num)

        layer_penalty = np.arange(C, dtype=np.float32)[:, None] * cfg["layer_penalty_factor"]
        for step in range(num_step):
            logits = self._llm(batch_ids, batch_amask, batch_attn)
            k = schedule[step]
            if k <= 0:
                continue
            c_logits = logits[0, :, c_len - t_len:c_len, :].astype(np.float32)
            u_logits = logits[1, :, :t_len, :].astype(np.float32)
            pred, scores = self._predict_tokens_with_scoring(c_logits, u_logits, cfg)
            scores = scores - layer_penalty
            if cfg["position_temperature"] > 0.0:
                scores = _gumbel_sample(scores, cfg["position_temperature"], self._rng)
            scores[tokens != self.mask_id] = -np.inf
            flat = scores.ravel()
            chosen = np.argpartition(-flat, k - 1)[:k]  # the k highest scores, like torch.topk
            tokens.ravel()[chosen] = pred.ravel()[chosen]
            batch_ids[0, :, c_len - t_len:c_len] = tokens
            batch_ids[1, :, :t_len] = tokens
        return tokens

    def _predict_tokens_with_scoring(self, c_logits, u_logits, cfg):
        if cfg["guidance_scale"] != 0:
            c_lp, u_lp = _log_softmax(c_logits), _log_softmax(u_logits)
            log_probs = _log_softmax(c_lp + cfg["guidance_scale"] * (c_lp - u_lp))
        else:
            log_probs = _log_softmax(c_logits)
        log_probs[..., self.mask_id] = -np.inf
        if cfg["class_temperature"] > 0.0:
            pred = _gumbel_sample(_filter_top_k(log_probs, 0.1), cfg["class_temperature"],
                                  self._rng).argmax(-1)
        else:
            pred = log_probs.argmax(-1)
        return pred, log_probs.max(-1)

    def _generate_chunked(self, text, target_len, ref_text, ref_tokens, lang, instruct, speed, cfg):
        """Port of ``OmniVoice._generate_chunked`` for one item: a list of token chunks."""
        avg_tokens_per_char = target_len / len(text)
        chunk_len = int(cfg["audio_chunk_duration"] * self.frame_rate / avg_tokens_per_char)
        chunks = _omnivoice_util("text").chunk_text_punctuation(
            text=text, chunk_len=chunk_len, min_chunk_len=3)

        def run(chunk, r_text, r_tokens):
            n = self._estimate_target_tokens(
                chunk, r_text, r_tokens.shape[-1] if r_tokens is not None else None, speed)
            return self._generate_tokens(chunk, n, r_text, r_tokens, lang, instruct, cfg)

        if ref_tokens is not None:
            return [run(c, ref_text, ref_tokens) for c in chunks]
        # No reference: the first chunk becomes the reference for the rest.
        first = run(chunks[0], None, None)
        return [first] + [run(c, chunks[0], first) for c in chunks[1:]]

    # --- audio -----------------------------------------------------------------------------

    def _decode_and_post_process(self, token_chunks, ref_rms, cfg) -> np.ndarray:
        waves = []
        for tokens in token_chunks:
            wave = np.asarray(self._decoder(tokens[np.newaxis].astype(np.int64))[0], dtype=np.float32)
            waves.append(wave if wave.ndim == 2 else wave[np.newaxis])
        audio = cross_fade_chunks(waves, self.sampling_rate)

        if cfg["postprocess_output"]:
            audio = remove_silence(audio, self.sampling_rate, mid_sil=500, lead_sil=100, trail_sil=100)
        if ref_rms is not None and ref_rms < 0.1:
            audio = audio * ref_rms / 0.1
        elif ref_rms is None:
            peak = np.abs(audio).max()
            if peak > 1e-6:
                audio = audio / peak * 0.5
        audio = fade_and_pad_audio(audio, pad_duration=cfg["pad_duration"],
                                   fade_duration=cfg["fade_duration"], sample_rate=self.sampling_rate)
        return audio.squeeze(0).astype(np.float32)
