#!/usr/bin/env python3
"""Clone a reference WAV with XTTS and write one styled clip.

The worker passes the spoken text in a file. This process does not put that
text on its own command line. The words stay the challenge text. Style is a
small speed change plus a light PCM pass, so the reference speaker remains
the same person. Background noise is mixed by the worker, under the voice.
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
# Stay near 1.0. XTTS speed rescales the whole latent, and a large swing
# (the old 0.78–1.28 range) is a different voice. Emotion is the PCM pass.
SPEED = {
    "neutral": 1.0,
    "surprised": 1.02,
    "excited": 1.08,
    "angry": 0.97,
    "whisper": 0.96,
}
# Lower sampling temperature keeps the clone on the reference speaker.
TEMPERATURE = 0.55
TOP_P = 0.80
TOP_K = 40


def _read_pcm(path: str):
    import wave

    import numpy as np

    with wave.open(path, "rb") as src:
        channels = src.getnchannels()
        width = src.getsampwidth()
        rate = src.getframerate()
        frames = src.readframes(src.getnframes())
    if width != 2 or not frames or channels < 1:
        return None
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32).copy()
    return samples.reshape(-1, channels), rate


def _write_pcm(path: str, audio, rate: int) -> None:
    import wave

    import numpy as np

    clipped = np.clip(np.rint(audio), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as dst:
        dst.setnchannels(audio.shape[1])
        dst.setsampwidth(2)
        dst.setframerate(rate)
        dst.writeframes(clipped.tobytes())


def _lowpass(audio, coeff: float):
    import numpy as np

    out = np.empty_like(audio)
    acc = np.zeros(audio.shape[1], dtype=np.float32)
    for index in range(audio.shape[0]):
        acc = coeff * acc + (1.0 - coeff) * audio[index]
        out[index] = acc
    return out


def _pitch_up_inplace(audio, rate: int, semitones: float, seconds: float) -> None:
    """Raise pitch on the onset only. The rest of the clip stays the clone."""
    import numpy as np

    frames = audio.shape[0]
    onset = min(frames, max(8, int(seconds * rate)))
    ratio = 2.0 ** (semitones / 12.0)
    source = audio[:onset]
    positions = np.clip(np.arange(onset, dtype=np.float32) * ratio, 0, onset - 1)
    left = np.floor(positions).astype(np.int32)
    right = np.minimum(left + 1, onset - 1)
    frac = (positions - left)[:, None]
    shifted = source[left] * (1.0 - frac) + source[right] * frac
    fade = min(onset // 3, max(1, int(0.04 * rate)))
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
        shifted[-fade:] = shifted[-fade:] * (1.0 - ramp) + source[-fade:] * ramp
    audio[:onset] = shifted


def _style_wav(path: str, variation: str) -> None:
    """Mark the named emotion without replacing the speaker.

    Surprise is a short pitch rise at the onset. Excited is a little faster
    (from SPEED) and brighter for the whole clip. Angry is pressed and a bit
    harder in the consonants, not brighter. Whisper is quieter and breathy,
    with the words still present.
    """
    import numpy as np

    loaded = _read_pcm(path)
    if loaded is None:
        return
    audio, rate = loaded
    if audio.size == 0 or variation in {"", "neutral"}:
        return

    if variation == "surprised":
        _pitch_up_inplace(audio, rate, semitones=2.5, seconds=0.18)
    elif variation == "excited":
        # High shelf across the whole clip: energy held up, not a surprise onset.
        bright = audio + 0.22 * (audio - _lowpass(audio, 0.90))
        audio[:] = bright * 1.06
    elif variation == "angry":
        peak = float(np.max(np.abs(audio))) or 1.0
        threshold = 0.45 * peak
        env = np.zeros(audio.shape[1], dtype=np.float32)
        pressed = np.empty_like(audio)
        for index, frame in enumerate(audio):
            level = np.abs(frame)
            env = np.maximum(0.20 * env + 0.80 * level, 0.992 * env)
            gain = np.ones(audio.shape[1], dtype=np.float32)
            hot = env > threshold
            gain[hot] = (threshold + (env[hot] - threshold) / 1.8) / np.maximum(env[hot], 1.0)
            pressed[index] = frame * gain
        edge = pressed - _lowpass(pressed, 0.82)
        audio[:] = pressed * 1.12 + edge * 0.14
    elif variation == "whisper":
        quiet = audio * 0.55
        softened = 0.88 * quiet + 0.12 * _lowpass(quiet, 0.72)
        speech_rms = float(np.sqrt(np.mean(softened ** 2)))
        rng = np.random.default_rng(len(softened) + 17)
        white = rng.standard_normal(softened.shape).astype(np.float32)
        breath = white - _lowpass(white, 0.65)
        breath_rms = float(np.sqrt(np.mean(breath ** 2))) or 1.0
        audio[:] = softened + breath * (0.18 * speech_rms / breath_rms)
    else:
        return

    _write_pcm(path, audio, rate)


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
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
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
