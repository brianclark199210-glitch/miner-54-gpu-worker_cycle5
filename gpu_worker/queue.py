"""Redis job queue.

Lists are FIFO within a kind. Pop order is face image, screen image, then
voice. A job id is moved onto gw:processing with LMOVE so a crash can be
requeued. File bytes are never written here.
"""

from __future__ import annotations

import json
import time
from typing import Any

from gpu_worker.config import (
    POP_ORDER,
    PROCESSING_KEY,
    QUEUE_KEYS,
    WAKE_KEY,
    Settings,
    challenge_key,
    job_key,
    result_key,
)
from gpu_worker.jobs import build_job


ACTIVE = {"queued", "running", "done"}


def connect(url: str):
    import redis

    return redis.Redis.from_url(url, decode_responses=True, socket_timeout=30)


class JobQueue:
    def __init__(self, redis_client: Any, settings: Settings | None = None):
        self.redis = redis_client
        self.settings = settings or Settings.from_env()

    def enqueue(self, job: dict[str, Any]) -> str:
        """Push a job. A live duplicate of the same id is returned as-is."""
        record = build_job(
            challenge_id=job["challenge_id"],
            kind=job["kind"],
            input_file_id=job["input_file_id"],
            spec=job.get("spec") or {},
            slot=job.get("slot"),
            job_id=job.get("id"),
        )
        key = job_key(record["id"])
        existing = self.redis.hgetall(key)
        if existing and existing.get("status") in ACTIVE:
            return record["id"]
        queue = QUEUE_KEYS[record["kind"]]
        mapping = {
            "id": record["id"],
            "kind": record["kind"],
            "challenge_id": record["challenge_id"],
            "input_file_id": record["input_file_id"],
            "spec": json.dumps(record["spec"]),
            "status": "queued",
            "attempt": "0",
            "created_at": str(record["created_at"]),
            "claimed_at": "",
            "worker": "",
            "error": "",
            "queue": queue,
        }
        pipe = self.redis.pipeline()
        pipe.hset(key, mapping=mapping)
        pipe.expire(key, self.settings.result_ttl_seconds)
        pipe.rpush(queue, record["id"])
        pipe.sadd(challenge_key(record["challenge_id"]), record["id"])
        pipe.expire(challenge_key(record["challenge_id"]), self.settings.result_ttl_seconds)
        pipe.lpush(WAKE_KEY, "1")
        pipe.execute()
        return record["id"]

    def load(self, job_id: str) -> dict[str, Any] | None:
        raw = self.redis.hgetall(job_key(job_id))
        if not raw:
            return None
        spec = json.loads(raw.get("spec") or "{}")
        return {
            "id": raw["id"],
            "kind": raw["kind"],
            "challenge_id": raw["challenge_id"],
            "input_file_id": raw["input_file_id"],
            "spec": spec,
            "status": raw.get("status") or "",
            "attempt": int(raw.get("attempt") or 0),
            "created_at": int(raw.get("created_at") or 0),
            "claimed_at": int(raw["claimed_at"]) if raw.get("claimed_at") else 0,
            "worker": raw.get("worker") or "",
            "error": raw.get("error") or "",
            "queue": raw.get("queue") or QUEUE_KEYS.get(raw.get("kind", ""), ""),
        }

    def claim_next(self, worker_id: str) -> dict[str, Any] | None:
        """Move the next job onto the processing list, face queue first."""
        for queue in POP_ORDER:
            job_id = self.redis.lmove(queue, PROCESSING_KEY, "LEFT", "RIGHT")
            if not job_id:
                continue
            job = self._mark_running(job_id, worker_id)
            if job is None:
                self.redis.lrem(PROCESSING_KEY, 1, job_id)
                continue
            return job
        return None

    def wait_for_work(self, timeout: int = 2) -> None:
        self.redis.blpop(WAKE_KEY, timeout=timeout)

    def _mark_running(self, job_id: str, worker_id: str) -> dict[str, Any] | None:
        job = self.load(job_id)
        if job is None:
            return None
        attempt = job["attempt"] + 1
        now = int(time.time())
        self.redis.hset(
            job_key(job_id),
            mapping={
                "status": "running",
                "attempt": str(attempt),
                "claimed_at": str(now),
                "worker": worker_id,
                "error": "",
            },
        )
        job["status"] = "running"
        job["attempt"] = attempt
        job["claimed_at"] = now
        job["worker"] = worker_id
        return job

    def release(self, job: dict[str, Any]) -> None:
        """Put a claimed job back at the head of its queue.

        Used when the worker crashes after LMOVE and before a result exists.
        The attempt counter is undone so a startup failure does not burn a try.
        """
        job_id = job["id"]
        attempt = max(0, int(job.get("attempt") or 0) - 1)
        queue = job.get("queue") or QUEUE_KEYS[job["kind"]]
        pipe = self.redis.pipeline()
        pipe.lrem(PROCESSING_KEY, 1, job_id)
        pipe.hset(
            job_key(job_id),
            mapping={
                "status": "queued",
                "attempt": str(attempt),
                "claimed_at": "",
                "worker": "",
                "error": "",
            },
        )
        pipe.lpush(queue, job_id)
        pipe.lpush(WAKE_KEY, "1")
        pipe.execute()

    def finish(self, job_id: str, result: dict[str, Any]) -> None:
        body = json.dumps(result)
        pipe = self.redis.pipeline()
        pipe.set(result_key(job_id), body, ex=self.settings.result_ttl_seconds)
        pipe.hset(
            job_key(job_id),
            mapping={"status": result.get("status") or "done", "error": result.get("error") or ""},
        )
        pipe.lrem(PROCESSING_KEY, 1, job_id)
        pipe.execute()

    def reap(self, worker_id: str) -> int:
        """Requeue jobs whose worker died before writing a result."""
        now = int(time.time())
        requeued = 0
        for job_id in self.redis.lrange(PROCESSING_KEY, 0, -1) or []:
            job = self.load(job_id)
            if job is None:
                self.redis.lrem(PROCESSING_KEY, 1, job_id)
                continue
            if job["status"] in {"done", "failed"}:
                self.redis.lrem(PROCESSING_KEY, 1, job_id)
                continue
            claimed = job["claimed_at"]
            # claimed_at == 0 means the worker died between LMOVE and the running stamp.
            if claimed and (now - claimed) < self.settings.visibility_seconds:
                continue
            self.redis.lrem(PROCESSING_KEY, 1, job_id)
            if job["attempt"] >= self.settings.max_attempts:
                self.finish(
                    job_id,
                    {
                        "id": job_id,
                        "kind": job["kind"],
                        "challenge_id": job["challenge_id"],
                        "status": "failed",
                        "error": "visibility timeout exceeded",
                        "engine": "",
                    },
                )
                continue
            self.redis.hset(job_key(job_id), mapping={"status": "queued", "claimed_at": "", "worker": ""})
            self.redis.rpush(job["queue"], job_id)
            self.redis.lpush(WAKE_KEY, "1")
            requeued += 1
        return requeued

    def get_result(self, job_id: str) -> dict[str, Any] | None:
        raw = self.redis.get(result_key(job_id))
        if not raw:
            return None
        return json.loads(raw)

    def challenge_job_ids(self, challenge_id: str) -> list[str]:
        return list(self.redis.smembers(challenge_key(challenge_id)) or [])
