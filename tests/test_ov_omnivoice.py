"""Tests for the torch-free OpenVINO port (adjutantvoice.ov_omnivoice), with fakes.

The real OpenVINO models, tokenizer and omnivoice helper files aren't needed:
OVOmniVoice accepts injected llm / decoder / tokenizer / duration estimator.
Bit-exact parity with OmniVoice itself (same inputs, same tokens, same audio)
was verified against the real model; these tests guard the logic.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from adjutantvoice import ov_omnivoice
from adjutantvoice.ov_omnivoice import OVOmniVoice, VoicePrompt

C, V, MASK = 8, 1025, 1024

# torch: t = torch.linspace(0, 1, 25); (0.1 * t / (1 + (0.1 - 1) * t)).tolist()
TORCH_TIME_STEPS_24 = [
    0.0, 0.004329004790633917, 0.009009009227156639, 0.014084507711231709, 0.019607843831181526,
    0.025641025975346565, 0.03225806728005409, 0.03954802826046944, 0.0476190522313118,
    0.056603774428367615, 0.06666667014360428, 0.07801418751478195, 0.09090909361839294,
    0.10569103807210922, 0.12280701100826263, 0.1428571492433548, 0.166666641831398,
    0.19540229439735413, 0.23076920211315155, 0.2753622233867645, 0.33333325386047363,
    0.41176462173461914, 0.5238094925880432, 0.6969694495201111, 0.9999997615814209,
]


class FakeTokenizer:
    """One token per character (ids 1..), recording what was encoded."""

    def __init__(self):
        self.calls = []

    def encode(self, text, add_special_tokens=True):
        self.calls.append(text)
        return SimpleNamespace(ids=[(ord(ch) % 1000) + 1 for ch in text])


class FakeDuration:
    def __init__(self, tokens):
        self.tokens = tokens

    def estimate_duration(self, text, ref_text, num_ref_audio_tokens):
        return self.tokens


class FakeLLM:
    """Logits that prefer token (position % 1000) everywhere; records call shapes."""

    def __init__(self):
        self.calls = []

    def __call__(self, ids, amask, attn):
        self.calls.append((ids.shape, amask.shape, attn.shape, ids.copy()))
        b, c, l = ids.shape
        logits = np.zeros((b, c, l, V), dtype=np.float32)
        logits[:, :, np.arange(l), np.arange(l) % 1000] = 5.0
        return logits


@pytest.fixture
def model_dir(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "num_audio_codebook": C, "audio_vocab_size": V, "audio_mask_id": MASK,
        "frame_rate": 25, "sampling_rate": 24000,
        "generation": {"num_step": 32, "guidance_scale": 2.0, "t_shift": 0.1,
                       "layer_penalty_factor": 5.0, "position_temperature": 5.0,
                       "class_temperature": 0.0, "denoise": True, "preprocess_prompt": True,
                       "postprocess_output": True, "audio_chunk_duration": 15.0,
                       "audio_chunk_threshold": 30.0, "pad_duration": 0.1, "fade_duration": 0.1},
    }))
    return tmp_path


def make_port(model_dir, target_tokens=20, llm=None, decoder=None):
    return OVOmniVoice(
        model_dir, llm=llm or FakeLLM(), tokenizer=FakeTokenizer(),
        decoder=decoder or (lambda codes: np.ones((1, 1, codes.shape[-1] * 960), dtype=np.float32) * 0.01),
        duration_estimator=FakeDuration(target_tokens), rng=np.random.default_rng(0),
    )


def test_time_steps_match_torch_linspace_bit_for_bit():
    assert ov_omnivoice._time_steps(24, 0.1) == TORCH_TIME_STEPS_24


def test_prepare_inputs_layout_with_voice(model_dir):
    port = make_port(model_dir)
    ref = np.arange(C * 5, dtype=np.int64).reshape(C, 5)

    ids, amask = port._prepare_inputs("Hi there.", 7, "Ref text.", ref, None, None, denoise=True)

    assert "<|denoise|><|lang_start|>None<|lang_end|><|instruct_start|>None<|instruct_end|>" in port._tokenizer.calls
    assert "<|text_start|>Ref text. Hi there.<|text_end|>" in "".join(port._tokenizer.calls)
    assert ids.shape[0] == C
    assert np.all(ids[:, -7:] == MASK)                    # masked target at the end
    assert np.array_equal(ids[:, -12:-7], ref)            # reference audio just before it
    assert not amask[: -12].any() and amask[-12:].all()   # audio mask covers ref + target
    assert np.all(ids[:, : -12] == ids[0, : -12])          # text rows repeated per codebook


def test_no_denoise_token_without_reference_audio(model_dir):
    port = make_port(model_dir)
    port._prepare_inputs("Hi.", 3, None, None, "en", "female", denoise=True)
    assert "<|lang_start|>en<|lang_end|><|instruct_start|>female<|instruct_end|>" in port._tokenizer.calls


def test_decoding_unmasks_every_token_in_num_step_calls(model_dir):
    llm = FakeLLM()
    port = make_port(model_dir, target_tokens=20, llm=llm)

    tokens = port._generate_tokens("Hello.", 20, None, None, None, None,
                                   {**port.generation, "num_step": 6})

    assert tokens.shape == (C, 20)
    assert not (tokens == MASK).any()
    assert len(llm.calls) == 6
    ids_shape, amask_shape, attn_shape, _ = llm.calls[0]
    assert ids_shape[0] == 2 and attn_shape == (2, 1, ids_shape[2], ids_shape[2])  # cond + uncond rows


def test_unconditional_row_holds_only_the_target(model_dir):
    llm = FakeLLM()
    port = make_port(model_dir, llm=llm)
    port._generate_tokens("Hello.", 10, None, None, None, None, {**port.generation, "num_step": 2})

    _, _, _, ids = llm.calls[0]
    assert np.all(ids[1, :, :10] == MASK)    # target (all masked at step 0)
    assert np.all(ids[1, :, 10:] == MASK)    # padding


def test_generate_returns_float_audio_with_padding(model_dir):
    port = make_port(model_dir, target_tokens=10)
    voice = VoicePrompt(np.zeros((C, 4), dtype=np.int64), "Ref.", 0.05)

    audio = port.generate("Hello.", voice=voice, num_step=3, postprocess_output=False)

    assert audio.dtype == np.float32 and audio.ndim == 1
    pad = int(0.1 * 24000)
    assert np.all(audio[:pad] == 0) and np.all(audio[-pad:] == 0)


def test_voice_prompt_roundtrip_without_pickle(tmp_path):
    path = tmp_path / "v.npz"
    np.savez(path, ref_audio_tokens=np.ones((C, 3), dtype=np.int64),
             ref_text=np.array("Hello"), ref_rms=np.array(float("nan")))

    v = VoicePrompt.load(path)

    assert v.ref_text == "Hello" and v.ref_rms is None and v.ref_audio_tokens.shape == (C, 3)


def test_log_softmax_matches_definition():
    x = np.random.default_rng(1).normal(size=(3, 1025)).astype(np.float32) * 5
    expected = x - np.log(np.exp(x).sum(-1, keepdims=True))
    assert np.allclose(ov_omnivoice._log_softmax(x), expected, atol=1e-5)
