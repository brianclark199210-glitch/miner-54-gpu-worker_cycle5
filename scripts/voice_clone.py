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


def _speak(tts, text: str, ref: str, out: str, variation: str, language: str) -> None:
    if language == "zh":
        language = "zh-cn"
    speed = SPEED.get(variation, 1.0)
    tts.tts_to_file(
        text=text,
        speaker_wav=ref,
        language=language,
        file_path=out,
        speed=speed,
    )
    if not Path(out).is_file():
        raise RuntimeError("XTTS did not write the output wav")


def _load_tts():
    import torch
    from TTS.api import TTS

    _install_xtts_cache_fix()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return TTS(MODEL).to(device)


def serve() -> int:
    """Load XTTS once and clone each request from stdin.

    One process per clip was reloading the model five times in a round.
    Protocol lines on stdout start with ``GW ``. Other output is ignored.
    """
    import json
    import sys

    tts = _load_tts()
    sys.stdout.write("GW ready\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "stop":
            return 0
        try:
            req = json.loads(line)
            text = Path(req["text_file"]).read_text(encoding="utf-8").strip()
            if not text:
                raise RuntimeError("text file is empty")
            _speak(
                tts,
                text,
                req["ref"],
                req["out"],
                str(req.get("variation") or "neutral"),
                (req.get("language") or "en").strip().lower(),
            )
        except Exception as exc:
            sys.stdout.write(f"GW err {exc}\n")
            sys.stdout.flush()
            continue
        sys.stdout.write("GW ok\n")
        sys.stdout.flush()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--ref")
    parser.add_argument("--out")
    parser.add_argument("--text-file")
    parser.add_argument("--variation", default="neutral")
    parser.add_argument("--language", default="en")
    args = parser.parse_args()
    if args.serve:
        return serve()
    if not args.ref or not args.out or not args.text_file:
        raise SystemExit("--ref, --out, and --text-file are required")

    text = Path(args.text_file).read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit("text file is empty")
    _speak(
        _load_tts(),
        text,
        args.ref,
        args.out,
        args.variation,
        (args.language or "en").strip().lower(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
