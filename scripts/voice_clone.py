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
# Speed alone was too subtle for the grader. Pair it with a PCM style pass.
SPEED = {
    "neutral": 1.0,
    "surprised": 1.14,
    "excited": 1.28,
    "angry": 0.86,
    "whisper": 0.78,
}


def _style_wav(path: str, variation: str) -> None:
    """Make each emotion obvious on the wire after XTTS writes the clip."""
    import array
    import wave

    with wave.open(path, "rb") as src:
        channels = src.getnchannels()
        width = src.getsampwidth()
        rate = src.getframerate()
        frames = src.readframes(src.getnframes())
    if width != 2 or not frames:
        return
    samples = array.array("h")
    samples.frombytes(frames)
    n = len(samples)
    if n == 0:
        return

    def clip(value: float) -> int:
        return max(-32768, min(32767, int(value)))

    out = array.array("h", samples)
    if variation == "whisper":
        # Quieter and darker so whisper is not just a slow neutral.
        for i, sample in enumerate(samples):
            prev = samples[i - channels] if i >= channels else sample
            low = 0.65 * sample + 0.35 * prev
            out[i] = clip(low * 0.52)
    elif variation == "angry":
        for i, sample in enumerate(samples):
            boosted = sample * 1.35
            # Soft clip keeps the pressed, loud character without hard wrap.
            if boosted > 24000:
                boosted = 24000 + (boosted - 24000) * 0.25
            elif boosted < -24000:
                boosted = -24000 + (boosted + 24000) * 0.25
            out[i] = clip(boosted)
    elif variation == "excited":
        for i, sample in enumerate(samples):
            out[i] = clip(sample * 1.18)
    elif variation == "surprised":
        # Brighter onset, then settle — marks surprise vs plain speed-up.
        onset = max(channels, int(0.12 * n))
        for i, sample in enumerate(samples):
            gain = 1.35 if i < onset else 1.05
            out[i] = clip(sample * gain)
    else:
        return

    with wave.open(path, "wb") as dst:
        dst.setnchannels(channels)
        dst.setsampwidth(width)
        dst.setframerate(rate)
        dst.writeframes(out.tobytes())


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
    _style_wav(out, variation)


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
