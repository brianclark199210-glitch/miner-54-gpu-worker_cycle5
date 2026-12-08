"""GPU engines.

Image jobs call the MIID miner stack (FLUX on CUDA) when GW_IMAGE_ENGINE=miid.
Voice jobs run the operator's CUDA command, then this process mixes the
background-noise level the validator assigned. GW_IMAGE_ENGINE=stub only
exists so the queue can be tested without a GPU.
"""

from __future__ import annotations

import io
import logging
import math
import random
import shlex
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

from gpu_worker.config import Settings
from gpu_worker.jobs import face_prompt, strongest_intensity

log = logging.getLogger("gpu_worker.engines")

NOISE_AMPLITUDE = {
    "none": 0.0,
    "light": 0.03,
    "high": 0.16,
}


class EngineError(RuntimeError):
    pass


class ImageEngine:
    name = "image"

    def generate(self, image_bytes: bytes, spec: dict[str, Any]) -> bytes:
        raise NotImplementedError


class VoiceEngine:
    name = "voice"

    def generate(self, wav_bytes: bytes, spec: dict[str, Any]) -> bytes:
        raise NotImplementedError


class StubImageEngine(ImageEngine):
    """Returns the seed bytes. Results are tagged engine=stub and must not be submitted."""

    name = "stub"

    def generate(self, image_bytes: bytes, spec: dict[str, Any]) -> bytes:
        if not image_bytes:
            raise EngineError("empty seed image")
        return image_bytes


class StubVoiceEngine(VoiceEngine):
    name = "stub"

    def generate(self, wav_bytes: bytes, spec: dict[str, Any]) -> bytes:
        tone = _tone_wav(text=spec.get("target_text") or "", variation=spec["variation_type"])
        if spec.get("apply_noise", True):
            return mix_noise(tone, spec["noise"])
        return tone


class _ImageRequest:
    """Same fields the miner reads: type, intensity, description, detail."""

    def __init__(self, variation_type: str, intensity: str, description: str, detail: str):
        self.type = variation_type
        self.intensity = intensity
        self.description = description
        self.detail = detail


def image_request(spec: dict[str, Any], *, keep_current_expression: bool = False) -> _ImageRequest:
    """Build the object miner.generate_variations expects for one edit."""
    variation = str(spec.get("variation_type") or "")
    intensity = str(spec.get("intensity") or "medium")
    if variation == "screen_replay":
        return _ImageRequest(
            variation_type=variation,
            intensity="medium",
            description=str(spec.get("description") or ""),
            detail=str(spec.get("detail") or ""),
        )
    # Klein ignores guidance. The prompt text is what sets the edit and its strength.
    # One bin still goes on the request so the miner does not drop the type.
    return _ImageRequest(
        variation_type=variation,
        intensity=strongest_intensity(intensity),
        description=face_prompt(
            variation,
            intensity,
            description=str(spec.get("description") or ""),
            detail=str(spec.get("detail") or ""),
            keep_current_expression=keep_current_expression,
        ),
        detail="",
    )


class MiidImageEngine(ImageEngine):
    """One variation per call. The MIID pipeline stays loaded between jobs."""

    name = "miid"

    def __init__(self, settings: Settings):
        root = Path(settings.miid_subnet_root)
        if not root.is_dir():
            raise EngineError(f"MIID_SUBNET_ROOT is not a directory: {root}")
        root_str = str(root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        try:
            import torch
        except ImportError as exc:
            raise EngineError(
                "torch is not installed. Run the worker from the miner virtualenv."
            ) from exc
        if settings.flux_device == "cuda" and not torch.cuda.is_available():
            raise EngineError(
                "FLUX_DEVICE=cuda but this process cannot see a CUDA device. "
                "Check the NVIDIA driver on the VPS."
            )
        if torch.cuda.is_available():
            log.info("CUDA device: %s", torch.cuda.get_device_name(0))
        from MIID.miner.generate_variations import generate_variations

        self._generate = generate_variations
        log.info("image engine=miid device=%s", settings.flux_device)

    def preload(self) -> bool:
        """Load FLUX while the queue is empty so the next face does not pay for it."""
        from MIID.miner import generate_variations as variations

        if variations._cached_pipeline is not None:
            return False
        try:
            variations._get_pipeline(variations._select_model())
        except Exception as exc:
            log.warning("image pipeline preload failed: %s", exc)
            return False
        return True

    def release(self) -> None:
        """Drop the FLUX pipeline so a voice-clone process can use the GPU."""
        import gc

        import torch
        from MIID.miner import generate_variations as variations

        variations._cached_pipeline = None
        variations._cached_model_key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log.info("released image pipeline from GPU")

    def render(self, image_bytes: bytes, spec: dict[str, Any]):
        """Run FLUX only. Identity restore is CPU work and overlaps the next image."""
        from PIL import Image

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        request = image_request(spec)
        log.info("edit %s %s", request.type, request.intensity)
        if request.type in {"background_in", "background_out"}:
            # Outdoor identity is the bit that fails after the scene change is
            # already visible. Start with more of the face kept, and pull skin
            # chroma back toward the seed before the check. Paste/duplicate
            # still gets one hard wipe.
            edited = None
            reason = "start"
            tried_hard = False
            ladder = ("light", "edge", "lock") if request.type == "background_out" else (
                "moderate", "light", "edge", "lock"
            )
            for strength in ladder:
                edited, reason = self._background_once(image, request, strength)
                log.info("background attempt strength=%s reason=%s", strength, reason)
                if reason == "ok":
                    break
                if reason in {"duplicate-identity", "pixel-paste"} and not tried_hard:
                    tried_hard = True
                    edited, reason = self._background_once(image, request, "hard")
                    log.info("background attempt strength=hard reason=%s", reason)
                    if reason == "ok":
                        break
            if reason != "ok" or edited is None:
                raise EngineError(
                    f"background result failed quality check ({reason}); not uploading"
                )
        elif "+" in request.type:
            # One Klein pass spends itself on the louder edit. Expression goes
            # first, pose second while that expression is held, lighting last
            # as pixels so a head turn cannot paint the light back out.
            edited = self._staged_edit(image, spec)
        else:
            from gpu_worker.identity import loosen_reference

            # Distilled 4-step Klein often leaves a single edit unchanged (-2).
            # A loosened reference lets it move; identity restore still runs
            # in encode when cosine falls under 0.6.
            condition = loosen_reference(image, request.intensity)
            edited = self._one(condition, request)
        return image, edited, request.type

    def _background_once(self, seed, request, strength: str):
        from gpu_worker.identity import background_quality, break_studio_backdrop, keep_skin_tone

        condition = break_studio_backdrop(seed, request.type, strength=strength)
        edited = self._one(condition, request)
        if request.type == "background_out":
            toned = keep_skin_tone(seed, edited)
            toned_reason = background_quality(seed, toned, kind=request.type)
            log.info("background skin-tone strength=%s reason=%s", strength, toned_reason)
            if toned_reason == "ok":
                return toned, "ok"
        return edited, background_quality(seed, edited, kind=request.type)

    def _staged_edit(self, image, spec: dict[str, Any]):
        from gpu_worker.identity import loosen_reference, pose_landed
        from gpu_worker.jobs import intensity_pairs, pose_retry_prompt

        levels = dict(intensity_pairs(spec.get("variation_type") or "", spec.get("intensity") or ""))
        current = image
        keep_expr = False
        if "expression_edit" in levels:
            level = levels["expression_edit"]
            # A light expression on a sharp reference does not move. Loosen
            # one bin above "light" so the mouth can change, and let the
            # prompt keep it a closed-mouth smile rather than a laugh.
            loosen = {"light": "medium", "medium": "medium", "far": "far"}.get(level, level)
            log.info("expression pass %s", level)
            current = self._one(
                loosen_reference(image, loosen),
                image_request({"variation_type": "expression_edit", "intensity": level}),
            )
            keep_expr = True
        if "pose_edit" in levels:
            level = levels["pose_edit"]
            src = current if keep_expr else image
            # Holding a finished expression means a very small loosen. A full
            # blur here is how the smile gets wiped by the head turn.
            loosen = "hold" if keep_expr else {"light": "medium", "medium": "medium", "far": "far"}.get(level, level)
            log.info("pose pass %s hold_expression=%s", level, keep_expr)
            request = image_request(
                {"variation_type": "pose_edit", "intensity": level},
                keep_current_expression=keep_expr,
            )
            current = self._one(loosen_reference(src, loosen), request)
            if not pose_landed(image, current, level):
                log.info("pose missed %s; retrying", level)
                retry = image_request(
                    {"variation_type": "pose_edit", "intensity": level},
                    keep_current_expression=keep_expr,
                )
                retry.description = pose_retry_prompt(level, keep_expression=keep_expr)
                # Do not loosen harder while an expression is being held.
                # Missing expression is the larger miss; a missed light pose is smaller.
                retry_loosen = "hold" if keep_expr else "far"
                current = self._one(loosen_reference(src, retry_loosen), retry)
        # Lighting is applied in encode, after identity restore, so a swap
        # cannot put the original light back and a pose pass cannot erase it.
        return current

    def _one(self, image, request):
        results = self._generate(image, [request])
        if not results:
            raise EngineError("MIID returned no image")
        return results[0]["image"]

    def encode(self, seed, edited, variation: str, spec: dict[str, Any] | None = None) -> bytes:
        # A background is a new photograph. Swapping the seed face back on
        # is the pasted portrait that scores -5. Screen and other face edits
        # still need identity >= 0.6 or the grader scores -3.
        if variation not in {"", "background_in", "background_out"}:
            from gpu_worker.identity import lock_attributes, restore_identity

            drawn = edited
            edited = restore_identity(seed, edited)
            # The swap puts the seed expression and the seed light back.
            # Put the requested expression and lighting on after it.
            if spec and variation != "screen_replay":
                edited = lock_attributes(seed, edited, spec, drawn=drawn)
        out = io.BytesIO()
        edited.save(out, format="PNG")
        return out.getvalue()

    def generate(self, image_bytes: bytes, spec: dict[str, Any]) -> bytes:
        seed, edited, variation = self.render(image_bytes, spec)
        return self.encode(seed, edited, variation, spec)


class MissingVoiceEngine(VoiceEngine):
    """Image jobs can run before a voice command is configured."""

    name = "unconfigured"

    def generate(self, wav_bytes: bytes, spec: dict[str, Any]) -> bytes:
        raise EngineError(
            "voice engine is not configured. Set GW_VOICE_COMMAND to the CUDA clone command."
        )


class CommandVoiceEngine(VoiceEngine):
    """Run a CUDA voice clone command supplied by the operator.

    Placeholders: {ref} {out} {text_file} {variation_type} {noise} {language}.
    The spoken text is written to {text_file}. It is not placed on the command line.
    voice_clone.py stays running across the clips in one round so XTTS loads once.
    """

    name = "command"

    def __init__(self, settings: Settings):
        if not settings.voice_command.strip():
            raise EngineError("GW_VOICE_COMMAND is empty")
        self.template = settings.voice_command
        self.timeout = settings.voice_timeout_seconds
        self.apply_noise = settings.voice_apply_noise
        self._proc: subprocess.Popen | None = None

    def _serve_argv(self) -> list[str] | None:
        argv = shlex.split(self.template)
        for arg in argv[1:]:
            if arg.endswith("voice_clone.py"):
                return [argv[0], arg, "--serve"]
        return None

    def warmup(self) -> None:
        """Load XTTS before the first clip. No-op for a one-shot command."""
        if self._serve_argv() is None:
            return
        self._ensure()

    def release(self) -> None:
        """Stop the voice process so the image model can use the GPU."""
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write("stop\n")
                proc.stdin.flush()
            if proc.poll() is None:
                proc.wait(timeout=5)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)
        finally:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    stream.close()
        log.info("released voice model")

    def _ensure(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        argv = self._serve_argv()
        if argv is None:
            raise EngineError("voice serve command is missing")
        log.info("loading voice model once: %s", " ".join(argv))
        self._proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        line = self._read_gw()
        if line != "ready":
            self.release()
            raise EngineError(f"voice model did not start: {line}")
        log.info("voice model ready")
        return self._proc

    def _read_gw(self) -> str:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise EngineError("voice process is not running")
        import select

        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.release()
                raise EngineError(f"voice command timed out after {self.timeout}s")
            readable, _, _ = select.select([proc.stdout], [], [], remaining)
            if not readable:
                self.release()
                raise EngineError(f"voice command timed out after {self.timeout}s")
            line = proc.stdout.readline()
            if not line:
                self.release()
                raise EngineError("voice process closed")
            if line.startswith("GW "):
                return line[3:].strip()

    def _clone_with_server(self, ref: Path, out: Path, text: Path, spec: dict[str, Any]) -> None:
        import json

        payload = {
            "ref": str(ref),
            "out": str(out),
            "text_file": str(text),
            "variation": spec["variation_type"],
            "language": spec["language"],
        }
        last_error: Exception | None = None
        for _attempt in (1, 2):
            try:
                proc = self._ensure()
                assert proc.stdin is not None
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
                line = self._read_gw()
            except (BrokenPipeError, EngineError) as exc:
                last_error = exc
                self.release()
                continue
            if line != "ok":
                raise EngineError(line.removeprefix("err ").strip() or "voice clone failed")
            return
        raise EngineError(str(last_error or "voice process closed"))

    def generate(self, wav_bytes: bytes, spec: dict[str, Any]) -> bytes:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="gw-voice-") as folder:
            root = Path(folder)
            ref = root / "ref.wav"
            out = root / "out.wav"
            text = root / "text.txt"
            ref.write_bytes(wav_bytes)
            text.write_text(spec["target_text"], encoding="utf-8")
            if self._serve_argv() is not None:
                self._clone_with_server(ref, out, text, spec)
            else:
                self._clone_once(ref, out, text, spec)
            if not out.is_file():
                raise EngineError("voice command did not write {out}")
            audio = out.read_bytes()
        if self.apply_noise:
            audio = mix_noise(audio, spec["noise"])
        return audio

    def _clone_once(self, ref: Path, out: Path, text: Path, spec: dict[str, Any]) -> None:
        rendered = self.template.format(
            ref=str(ref),
            out=str(out),
            text_file=str(text),
            variation_type=spec["variation_type"],
            noise=spec["noise"],
            language=spec["language"],
        )
        argv = shlex.split(rendered)
        log.info("voice command: %s", " ".join(argv))
        try:
            completed = subprocess.run(
                argv,
                check=False,
                timeout=self.timeout,
                capture_output=True,
            )
        except subprocess.TimeoutExpired as exc:
            raise EngineError(f"voice command timed out after {self.timeout}s") from exc
        if completed.returncode != 0:
            err = completed.stderr.decode("utf-8", "replace")[-500:]
            raise EngineError(f"voice command exited {completed.returncode}: {err}")


def build_engines(settings: Settings) -> tuple[ImageEngine, VoiceEngine]:
    if settings.image_engine == "stub":
        image: ImageEngine = StubImageEngine()
    elif settings.image_engine == "miid":
        image = MiidImageEngine(settings)
    else:
        raise EngineError(f"unknown GW_IMAGE_ENGINE {settings.image_engine!r}")

    if settings.voice_command:
        voice: VoiceEngine = CommandVoiceEngine(settings)
    elif settings.image_engine == "stub":
        voice = StubVoiceEngine()
    else:
        voice = MissingVoiceEngine()
    return image, voice


def mix_noise(wav_bytes: bytes, level: str) -> bytes:
    """Mix a noise floor under a 16-bit PCM WAV. Other encodings pass through."""
    amplitude = NOISE_AMPLITUDE.get(level)
    if amplitude is None:
        raise EngineError(f"unknown noise level {level!r}")
    if amplitude == 0.0:
        return wav_bytes
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as src:
            channels = src.getnchannels()
            width = src.getsampwidth()
            rate = src.getframerate()
            frames = src.readframes(src.getnframes())
    except wave.Error:
        log.warning("voice output is not PCM WAV; noise level %s was not applied", level)
        return wav_bytes
    if width != 2 or not frames:
        log.warning("voice output is not 16-bit PCM; noise level %s was not applied", level)
        return wav_bytes
    count = len(frames) // 2
    samples = list(struct.unpack("<" + "h" * count, frames))
    rng = random.Random(level)
    mixed = []
    for sample in samples:
        noise = int(rng.uniform(-1.0, 1.0) * amplitude * 32767)
        mixed.append(max(-32768, min(32767, sample + noise)))
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setnchannels(channels)
        dst.setsampwidth(2)
        dst.setframerate(rate)
        dst.writeframes(struct.pack("<" + "h" * len(mixed), *mixed))
    return out.getvalue()


def _tone_wav(text: str, variation: str, seconds: float = 0.4) -> bytes:
    """Short audible stub so tests can tell variations apart. Not a voice clone."""
    rate = 16000
    freq = {
        "neutral": 220.0,
        "surprised": 330.0,
        "excited": 440.0,
        "angry": 180.0,
        "whisper": 520.0,
    }.get(variation, 240.0)
    gain = 0.08 if variation == "whisper" else 0.25
    n = int(rate * seconds)
    samples = []
    for i in range(n):
        value = int(gain * 32767 * math.sin(2 * math.pi * freq * (i / rate)))
        samples.append(value)
    # Fold a bit of the prompt in so identical styles with different text differ.
    salt = sum(text.encode("utf-8")) % 50
    if samples:
        samples[0] = salt
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setnchannels(1)
        dst.setsampwidth(2)
        dst.setframerate(rate)
        dst.writeframes(struct.pack("<" + "h" * len(samples), *samples))
    return out.getvalue()
