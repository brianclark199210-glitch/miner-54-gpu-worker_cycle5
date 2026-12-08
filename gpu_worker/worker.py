"""Worker loop. One challenge at a time. The GPU runs one model at a time.

Face restore is CPU work, so it runs while the GPU starts the next image.
XTTS stays loaded across the voice clips, then exits before the next image.
Two models on this GPU at once run out of memory, so image and voice do not
overlap each other.

The worker downloads an input from the file API, writes a new image or WAV,
and uploads that file to the same API. That upload is the handoff back to the
miner. The miner sends the files to the validator. This process does not.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any
from urllib.parse import urlparse

from gpu_worker.config import Settings
from gpu_worker.engines import EngineError, build_engines
from gpu_worker.fileclient import FileClient, FileClientError
from gpu_worker.queue import JobQueue

log = logging.getLogger("gpu_worker.worker")


class WorkerStop(RuntimeError):
    """The claimed job was returned to the queue. The process should exit."""


IMAGE_KINDS = {"face", "screen"}


def _redis_target(url: str) -> str:
    """Host and database only. The password stays out of the log."""
    parsed = urlparse(url)
    host = parsed.hostname or ""
    port = parsed.port or 6379
    db = (parsed.path or "/0").lstrip("/") or "0"
    return f"{host}:{port}/{db}"


def handle_job(
    job: dict[str, Any],
    *,
    files: FileClient,
    image_engine: Any,
    voice_engine: Any,
) -> dict[str, Any]:
    """Download one file, process it, and upload the result for the miner."""
    kind = job["kind"]
    spec = job["spec"]
    if kind not in IMAGE_KINDS and kind != "voice":
        raise EngineError(f"gpu-worker only processes image and voice files, not {kind}")
    data, _content_type = files.get(job["input_file_id"])
    base = {
        "id": job["id"],
        "kind": kind,
        "challenge_id": job["challenge_id"],
        "status": "done",
        "error": "",
    }
    if kind in IMAGE_KINDS:
        png = image_engine.generate(data, spec)
        uploaded = files.put(png, "image/png", filename=f"{kind}.png")
        base.update(
            {
                "output_file_id": uploaded["file_id"],
                "sha256": uploaded["sha256"],
                "content_type": "image/png",
                "engine": image_engine.name,
                "variation_type": spec.get("variation_type") or kind,
            }
        )
        return base
    release = getattr(image_engine, "release", None)
    if release is not None:
        release()
    wav = voice_engine.generate(data, spec)
    uploaded = files.put(wav, "audio/wav", filename=f"{spec['variation_type']}.wav")
    base.update(
        {
            "output_file_id": uploaded["file_id"],
            "sha256": uploaded["sha256"],
            "content_type": "audio/wav",
            "engine": voice_engine.name,
            "variation_type": spec["variation_type"],
            "noise": spec["noise"],
        }
    )
    return base


def run_once(queue: JobQueue, files: FileClient, image_engine: Any, voice_engine: Any, settings: Settings) -> bool:
    """Process a single job. Returns False when the queue was empty."""
    requeued = queue.reap(settings.worker_id)
    if requeued:
        log.info("requeued %s stalled job(s)", requeued)
    job = queue.claim_next(settings.worker_id)
    if job is None:
        queue.wait_for_work(timeout=2)
        return False
    log.info(
        "job %s kind=%s challenge=%s attempt=%s",
        job["id"],
        job["kind"],
        job["challenge_id"],
        job["attempt"],
    )
    try:
        result = handle_job(
            job,
            files=files,
            image_engine=image_engine,
            voice_engine=voice_engine,
        )
    except (EngineError, FileClientError) as exc:
        log.error("job %s failed: %s", job["id"], exc)
        result = {
            "id": job["id"],
            "kind": job["kind"],
            "challenge_id": job["challenge_id"],
            "status": "failed",
            "error": str(exc),
            "engine": "",
        }
    except Exception as exc:
        log.exception("job %s crashed; returning it to the queue", job["id"])
        queue.release(job)
        raise WorkerStop(str(exc)) from exc
    queue.finish(job["id"], result)
    log.info(
        "sent %s %s to miner file %s",
        result["kind"],
        result["status"],
        (result.get("output_file_id") or "")[:12],
    )
    return True


class Overlap:
    """One CPU task in flight while the caller does the next GPU task."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cpu-finish")
        self._pending: Future | None = None

    def handoff(self, fn, *args) -> None:
        self._pending = self._pool.submit(fn, *args)

    def wait(self) -> None:
        pending = self._pending
        self._pending = None
        if pending is not None:
            pending.result()

    def close(self) -> None:
        self.wait()
        self._pool.shutdown(wait=True)


def serve(settings: Settings | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    cfg = settings or Settings.from_env()
    if not cfg.file_api_token:
        raise SystemExit("FILE_API_TOKEN is required")
    from gpu_worker.queue import connect

    redis_client = connect(cfg.redis_url)
    queue = JobQueue(redis_client, cfg)
    files = FileClient(cfg.file_api_url, cfg.file_api_token)
    image_engine, voice_engine = build_engines(cfg)
    # Importing the MIID stack raises this logger to CRITICAL.
    logging.getLogger("gpu_worker").setLevel(logging.INFO)
    log.setLevel(logging.INFO)
    log.info(
        "worker %s online image=%s voice=%s device=%s file_api=%s redis=%s",
        cfg.worker_id,
        image_engine.name,
        voice_engine.name,
        cfg.flux_device,
        cfg.file_api_url,
        _redis_target(cfg.redis_url),
    )
    if not hasattr(image_engine, "render"):
        while True:
            try:
                if not run_once(queue, files, image_engine, voice_engine, cfg):
                    continue
            except KeyboardInterrupt:
                log.info("worker stopping")
                return
            except WorkerStop:
                log.error("worker stopping so it does not claim more jobs")
                return
            except Exception:
                log.exception("worker loop error")
                time.sleep(2)
        return

    redis_lock = threading.Lock()
    overlap = Overlap()

    def claim():
        with redis_lock:
            requeued = queue.reap(cfg.worker_id)
            if requeued:
                log.info("requeued %s stalled job(s)", requeued)
            return queue.claim_next(cfg.worker_id)

    def finish(job: dict[str, Any], result: dict[str, Any], started: float) -> None:
        with redis_lock:
            queue.finish(job["id"], result)
        log.info(
            "sent %s %s to miner file %s in %.0fs",
            result["kind"],
            result["status"],
            (result.get("output_file_id") or "")[:12],
            time.monotonic() - started,
        )

    def finish_image(job, seed, edited, variation: str, started: float) -> None:
        try:
            png = image_engine.encode(seed, edited, variation, job["spec"])
            uploaded = files.put(png, "image/png", filename=f"{job['kind']}.png")
            result = {
                "id": job["id"],
                "kind": job["kind"],
                "challenge_id": job["challenge_id"],
                "status": "done",
                "error": "",
                "output_file_id": uploaded["file_id"],
                "sha256": uploaded["sha256"],
                "content_type": "image/png",
                "engine": image_engine.name,
                "variation_type": job["spec"].get("variation_type") or job["kind"],
            }
        except Exception as exc:
            log.error("job %s failed: %s", job["id"], exc)
            result = {
                "id": job["id"],
                "kind": job["kind"],
                "challenge_id": job["challenge_id"],
                "status": "failed",
                "error": str(exc),
                "engine": "",
            }
        finish(job, result, started)

    def run_voice(job: dict[str, Any]) -> None:
        started = time.monotonic()
        # Free the image weights, then load XTTS while the last face restore finishes.
        release = getattr(image_engine, "release", None)
        if release is not None:
            release()
        loader = threading.Thread(target=getattr(voice_engine, "warmup", lambda: None), name="voice-load")
        loader.start()
        try:
            overlap.wait()
            loader.join()
            data, _content_type = files.get(job["input_file_id"])
            spec = job["spec"]
            wav = voice_engine.generate(data, spec)
            uploaded = files.put(wav, "audio/wav", filename=f"{spec['variation_type']}.wav")
            result = {
                "id": job["id"],
                "kind": job["kind"],
                "challenge_id": job["challenge_id"],
                "status": "done",
                "error": "",
                "output_file_id": uploaded["file_id"],
                "sha256": uploaded["sha256"],
                "content_type": "audio/wav",
                "engine": voice_engine.name,
                "variation_type": spec["variation_type"],
                "noise": spec["noise"],
            }
        except (EngineError, FileClientError) as exc:
            loader.join()
            log.error("job %s failed: %s", job["id"], exc)
            result = {
                "id": job["id"],
                "kind": job["kind"],
                "challenge_id": job["challenge_id"],
                "status": "failed",
                "error": str(exc),
                "engine": "",
            }
        finish(job, result, started)

    try:
        while True:
            job = None
            try:
                job = claim()
                if job is None:
                    overlap.wait()
                    # Voice still holds the GPU after the last clip. Drop it and
                    # load the image model now, outside the validator's clock.
                    release_voice = getattr(voice_engine, "release", None)
                    if release_voice is not None:
                        release_voice()
                    preload = getattr(image_engine, "preload", None)
                    if preload is not None and preload():
                        log.info("image pipeline ready for the next face")
                    queue.wait_for_work(timeout=2)
                    continue
                log.info(
                    "job %s kind=%s challenge=%s attempt=%s",
                    job["id"],
                    job["kind"],
                    job["challenge_id"],
                    job["attempt"],
                )
                if job["kind"] == "voice":
                    run_voice(job)
                    continue
                if job["kind"] not in IMAGE_KINDS:
                    overlap.wait()
                    raise EngineError(f"gpu-worker only processes image and voice files, not {job['kind']}")
                release_voice = getattr(voice_engine, "release", None)
                if release_voice is not None:
                    release_voice()
                started = time.monotonic()
                data, _content_type = files.get(job["input_file_id"])
                seed, edited, variation = image_engine.render(data, job["spec"])
                overlap.handoff(finish_image, job, seed, edited, variation, started)
            except (EngineError, FileClientError) as exc:
                if job is None:
                    log.error("worker loop error: %s", exc)
                    time.sleep(2)
                    continue
                log.error("job %s failed: %s", job["id"], exc)
                finish(
                    job,
                    {
                        "id": job["id"],
                        "kind": job["kind"],
                        "challenge_id": job["challenge_id"],
                        "status": "failed",
                        "error": str(exc),
                        "engine": "",
                    },
                    time.monotonic(),
                )
            except KeyboardInterrupt:
                log.info("worker stopping")
                return
            except Exception as exc:
                if job is None:
                    log.exception("worker loop error")
                    time.sleep(2)
                    continue
                log.exception("job %s crashed; returning it to the queue", job["id"])
                with redis_lock:
                    queue.release(job)
                raise WorkerStop(str(exc)) from exc
    except WorkerStop:
        log.error("worker stopping so it does not claim more jobs")
    finally:
        overlap.close()
