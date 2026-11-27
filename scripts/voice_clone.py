#!/usr/bin/env python3
"""Clone a reference WAV with XTTS and write one styled clip.

The worker passes the spoken text in a file. This process does not put that
text on its own command line. Style changes speed only, so the words stay
the words the validator asked for. Background noise is mixed by the worker.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("COQUI_TOS_AGREED", "1")

MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"


def _install_xtts_cache_fix() -> None:
    """Transformers 5 passes the KV cache as ``cache``, not ``past_key_values``.

    XTTS still reads ``past_key_values``. On the second token that value is
    None and ``get_seq_length`` crashes, so every clip fails.
    """
    import TTS.tts.layers.xtts.gpt_inference as gpt_inference

    original = gpt_inference.GPT2InferenceModel.forward

    def forward(self, *args, **kwargs):
        if kwargs.get("past_key_values") is None and kwargs.get("cache") is not None:
            kwargs["past_key_values"] = kwargs.pop("cache")
        else:
            kwargs.pop("cache", None)
        return original(self, *args, **kwargs)

    gpt_inference.GPT2InferenceModel.forward = forward
SPEED = {
    "neutral": 1.0,
    "surprised": 1.08,
    "excited": 1.18,
    "angry": 0.92,
    "whisper": 0.84,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--text-file", required=True)
    parser.add_argument("--variation", default="neutral")
    parser.add_argument("--language", default="en")
    args = parser.parse_args()

    text = Path(args.text_file).read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit("text file is empty")
    language = (args.language or "en").strip().lower()
    if language == "zh":
        language = "zh-cn"
    speed = SPEED.get(args.variation, 1.0)

    import torch
    from TTS.api import TTS

    _install_xtts_cache_fix()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tts = TTS(MODEL).to(device)
    tts.tts_to_file(
        text=text,
        speaker_wav=args.ref,
        language=language,
        file_path=args.out,
        speed=speed,
    )
    if not Path(args.out).is_file():
        raise SystemExit("XTTS did not write the output wav")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
