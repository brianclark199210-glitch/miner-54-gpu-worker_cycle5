"""Producer used by the miner process.

Upload the seed and the reference WAV first, then enqueue one job per output.
The axon should wait with a deadline under the 120s synapse timeout and submit
whatever has finished. Face jobs are queued ahead of voice, so they land first.
"""

from __future__ import annotations

import time
from typing import Any, Iterable

from gpu_worker.config import Settings
from gpu_worker.fileclient import FileClient
from gpu_worker.jobs import FACE_TYPES, VOICE_TYPES, build_job
from gpu_worker.queue import JobQueue


class WorkerClient:
    def __init__(self, redis_client: Any, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.queue = JobQueue(redis_client, self.settings)
        self.files = FileClient(self.settings.file_api_url, self.settings.file_api_token)

    def submit_face(
        self,
        *,
        challenge_id: str,
        image: bytes,
        variation_type: str,
        intensity: str,
        description: str = "",
        detail: str = "",
        filename: str = "seed.png",
    ) -> str:
        uploaded = self.files.put(image, "image/png", filename=filename)
        job = build_job(
            challenge_id=challenge_id,
            kind="face",
            input_file_id=uploaded["file_id"],
            spec={
                "variation_type": variation_type,
                "intensity": intensity,
                "description": description,
                "detail": detail,
            },
        )
        return self.queue.enqueue(job)

    def submit_screen(
        self,
        *,
        challenge_id: str,
        image: bytes,
        device: str,
        cues: list[str],
        description: str = "",
        detail: str = "",
        filename: str = "seed.png",
    ) -> str:
        uploaded = self.files.put(image, "image/png", filename=filename)
        job = build_job(
            challenge_id=challenge_id,
            kind="screen",
            input_file_id=uploaded["file_id"],
            spec={
                "device": device,
                "cues": cues,
                "description": description,
                "detail": detail,
            },
        )
        return self.queue.enqueue(job)

    def submit_voice(
        self,
        *,
        challenge_id: str,
        wav: bytes,
        variation_type: str,
        noise: str,
        target_text: str,
        language: str = "en",
        target_words: list[str] | None = None,
        detail: str = "",
        filename: str = "reference.wav",
    ) -> str:
        uploaded = self.files.put(wav, "audio/wav", filename=filename)
        job = build_job(
            challenge_id=challenge_id,
            kind="voice",
            input_file_id=uploaded["file_id"],
            spec={
                "variation_type": variation_type,
                "noise": noise,
                "language": language,
                "target_text": target_text,
                "target_words": target_words or [],
                "detail": detail,
            },
        )
        return self.queue.enqueue(job)

    def submit_round(
        self,
        *,
        challenge_id: str,
        image: bytes,
        face_requests: Iterable[dict[str, Any]],
        screen_request: dict[str, Any] | None,
        wav: bytes | None,
        voice_requests: Iterable[dict[str, Any]] | None,
        image_filename: str = "seed.png",
        voice_filename: str = "reference.wav",
    ) -> list[str]:
        """Enqueue a Cycle 2 round. The same seed file id is reused for every image job."""
        image_meta = self.files.put(image, "image/png", filename=image_filename)
        voice_meta = None
        if wav and voice_requests:
            voice_meta = self.files.put(wav, "audio/wav", filename=voice_filename)
        job_ids: list[str] = []
        for request in face_requests:
            job = build_job(
                challenge_id=challenge_id,
                kind="face",
                input_file_id=image_meta["file_id"],
                spec=request,
            )
            job_ids.append(self.queue.enqueue(job))
        if screen_request:
            job = build_job(
                challenge_id=challenge_id,
                kind="screen",
                input_file_id=image_meta["file_id"],
                spec=screen_request,
            )
            job_ids.append(self.queue.enqueue(job))
        if voice_meta and voice_requests:
            for request in voice_requests:
                job = build_job(
                    challenge_id=challenge_id,
                    kind="voice",
                    input_file_id=voice_meta["file_id"],
                    spec=request,
                )
                job_ids.append(self.queue.enqueue(job))
        return job_ids

    def wait(self, job_ids: list[str], timeout: float) -> dict[str, dict[str, Any]]:
        """Block until every job has a result, or the deadline passes."""
        deadline = time.time() + timeout
        pending = set(job_ids)
        done: dict[str, dict[str, Any]] = {}
        while pending and time.time() < deadline:
            for job_id in list(pending):
                result = self.queue.get_result(job_id)
                if result and result.get("status") in {"done", "failed"}:
                    done[job_id] = result
                    pending.remove(job_id)
            if pending:
                time.sleep(0.25)
        return done

    def fetch(self, result: dict[str, Any]) -> bytes:
        """Download one processed file the worker sent back."""
        if result.get("status") != "done" or not result.get("output_file_id"):
            raise RuntimeError(result.get("error") or "job has no output")
        if result.get("engine") == "stub":
            raise RuntimeError("stub output is not a submission")
        data, _content_type = self.files.get(result["output_file_id"])
        return data

    def collect(self, job_ids: list[str], timeout: float) -> dict[str, Any]:
        """Wait, then return the image and voice files for the miner to submit."""
        results = self.wait(job_ids, timeout)
        images: list[dict[str, Any]] = []
        voices: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []
        for job_id in job_ids:
            result = results.get(job_id)
            if not result or result.get("status") != "done":
                failed.append(result or {"id": job_id, "status": "pending"})
                continue
            job = self.queue.load(job_id) or {}
            spec = job.get("spec") or {}
            item = {
                "id": job_id,
                "kind": result["kind"],
                "data": self.fetch(result),
                "sha256": result.get("sha256") or "",
                "content_type": result.get("content_type") or "",
                "spec": spec,
            }
            if result["kind"] == "voice":
                voices.append(item)
            else:
                images.append(item)
        return {"images": images, "voices": voices, "failed": failed}


def demo_round_specs() -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """A full Cycle 2 shape for a local smoke test. Noise cycles through all three levels."""
    faces = [
        {"variation_type": variation, "intensity": "medium"}
        for variation in FACE_TYPES
    ]
    screen = {
        "device": "phone",
        "cues": ["moire_pixel_grid", "screen_glare_hotspots"],
    }
    noises = ("none", "light", "high", "none", "light")
    voices = [
        {
            "variation_type": variation,
            "noise": noises[index],
            "language": "en",
            "target_text": "three orange book apple",
        }
        for index, variation in enumerate(VOICE_TYPES)
    ]
    return faces, screen, voices
