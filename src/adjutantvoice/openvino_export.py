"""
One-time export of OmniVoice for the OpenVINO backend (``av openvino export``).

Uses the PyTorch install to convert the two neural networks — one LLM
decoding step and the audio decoder — to OpenVINO IR (fp16 weights), and
writes everything the torch-free runtime (:mod:`adjutantvoice.ov_omnivoice`)
needs next to them:

    llm.xml/.bin, decoder.xml/.bin   OpenVINO models
    tokenizer.json                   text tokenizer
    config.json                      model constants and generation defaults
    voices/*.npz                     voice clones as plain arrays (no pickle)
"""

from __future__ import annotations

import dataclasses
import json
import logging
import shutil
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Optional

from adjutantvoice.config import settings

logger = logging.getLogger(__name__)


def export(out_dir: Optional[Path] = None) -> Path:
    import numpy as np
    import openvino as ov
    import torch
    from huggingface_hub import snapshot_download
    from omnivoice import OmniVoice
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

    from adjutantvoice import ov_tts, tts

    out = Path(out_dir or settings.openvino_dir)
    (out / "voices").mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    logger.info("Loading %s on CPU (fp32) for export …", settings.model_id)
    model = OmniVoice.from_pretrained(settings.model_id, device_map="cpu", dtype=torch.float32).eval()
    # OmniVoice re-runs the full sequence every step; without this, tracing
    # records transformers' KV cache, which OpenVINO can't convert.
    model.llm.config.use_cache = False

    # --- voices: every user clone plus the bundled default -----------------------------
    voices = {}
    if settings.bundled_voice_clone_path.exists():
        voices[ov_tts.BUNDLED_VOICE_NAME] = settings.bundled_voice_clone_path
    if settings.voice_clone_dir.is_dir():
        voices.update({p.stem: p for p in sorted(settings.voice_clone_dir.glob("*.pkl"))})
    prompts = {}
    for name, path in voices.items():
        with open(path, "rb") as fh:
            prompt = tts._CPUUnpickler(fh).load()
        prompts[name] = prompt
        np.savez(
            out / "voices" / f"{name}.npz",
            ref_audio_tokens=prompt.ref_audio_tokens.cpu().numpy().astype(np.int64),
            ref_text=np.array(prompt.ref_text),
            ref_rms=np.array(float("nan") if prompt.ref_rms is None else float(prompt.ref_rms)),
        )
        logger.info("Exported voice %s -> voices/%s.npz", path, name)

    # --- LLM step: trace with real inputs from a 1-step generation ------------------------
    captured = {}
    original_forward = model.forward

    def spy(**kwargs):
        if not captured:
            captured.update({k: v for k, v in kwargs.items() if torch.is_tensor(v)})
        return original_forward(**kwargs)

    example_prompt = next(iter(prompts.values()), None)
    model.forward = spy
    with torch.no_grad():
        if example_prompt is not None:
            model.generate(text="Export example.", voice_clone_prompt=example_prompt, num_step=1)
        else:
            model.generate(text="Export example.", instruct=settings.default_voice_instruct, num_step=1)
    model.forward = original_forward
    # generate() runs under inference_mode; tracing needs ordinary tensors.
    example = tuple(captured[k].clone() for k in ("input_ids", "audio_mask", "attention_mask"))

    class LLMStep(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, audio_mask, attention_mask):
            return self.m(input_ids=input_ids, audio_mask=audio_mask, attention_mask=attention_mask).logits

    codebooks = model.config.num_audio_codebook
    logger.info("Converting the LLM step …")
    ov_llm = ov.convert_model(
        LLMStep(model).eval(), example_input=example,
        input=[ov.PartialShape([-1, codebooks, -1]), ov.PartialShape([-1, -1]),
               ov.PartialShape([-1, 1, -1, -1])],
    )
    ov.save_model(ov_llm, out / "llm.xml")  # compresses weights to fp16
    del ov_llm

    # --- audio decoder ------------------------------------------------------------------------
    class Decoder(torch.nn.Module):
        def __init__(self, tokenizer):
            super().__init__()
            self.tokenizer = tokenizer

        def forward(self, codes):
            return self.tokenizer.decode(codes).audio_values

    codes = torch.randint(0, model.config.audio_vocab_size - 1, (1, codebooks, 50))
    logger.info("Converting the audio decoder …")
    ov_dec = ov.convert_model(Decoder(model.audio_tokenizer).eval(), example_input=(codes,),
                              input=[ov.PartialShape([1, codebooks, -1])])
    ov.save_model(ov_dec, out / "decoder.xml")
    del ov_dec

    # --- tokenizer, constants -------------------------------------------------------------------
    shutil.copyfile(Path(snapshot_download(settings.model_id)) / "tokenizer.json", out / "tokenizer.json")
    (out / "config.json").write_text(json.dumps({
        "model_id": settings.model_id,
        "num_audio_codebook": codebooks,
        "audio_vocab_size": model.config.audio_vocab_size,
        "audio_mask_id": model.config.audio_mask_id,
        "frame_rate": model.audio_tokenizer.config.frame_rate,
        "sampling_rate": model.sampling_rate,
        "generation": dataclasses.asdict(OmniVoiceGenerationConfig()),
        "exported_with": {"omnivoice": version("omnivoice"), "openvino": ov.__version__,
                          "torch": torch.__version__},
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")

    # Compiled-model cache entries belong to the previous export.
    shutil.rmtree(out / "cache", ignore_errors=True)
    logger.info("OpenVINO export done in %.0fs: %s", time.perf_counter() - t0, out)
    return out
