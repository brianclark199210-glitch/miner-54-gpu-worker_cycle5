"""Redis job queue.

The oldest open challenge is drained before a newer one starts. Inside that
challenge the order is face image, screen image, then voice. A job id is
moved onto gw:processing so a crash can be requeued. File bytes are never
written here.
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
    """Redis client that survives the idle gap while the GPU is busy.

    A face or voice job holds no Redis socket for a minute or more. The VPS
    then closes it. The next command must open a new socket instead of failing
    the finished job.
    """
    import socket

    import redis
    from redis.backoff import ExponentialBackoff
    from redis.exceptions import ConnectionError, TimeoutError
    from redis.retry import Retry

    keepalive: dict[int, int] = {}
    for name, value in (("TCP_KEEPIDLE", 20), ("TCP_KEEPINTVL", 10), ("TCP_KEEPCNT", 3)):
        flag = getattr(socket, name, None)
        if flag is not None:
            keepalive[flag] = value
    return redis.Redis.from_url(
        url,
        decode_responses=True,
        socket_timeout=15,
        socket_connect_timeout=10,
        socket_keepalive=True,
        socket_keepalive_options=keepalive or None,
        health_check_interval=20,
        retry=Retry(ExponentialBackoff(cap=4, base=0.2), 8),
        retry_on_error=[ConnectionError, TimeoutError],
    )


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
        sequence = int(self.redis.incr("gw:seq"))
        mapping = {
            "id": record["id"],
            "kind": record["kind"],
            "challenge_id": record["challenge_id"],
            "input_file_id": record["input_file_id"],
            "spec": json.dumps(record["spec"]),
            "status": "queued",
            "attempt": "0",
            "created_at": str(record["created_at"]),
            "enqueue_seq": str(sequence),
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
            "enqueue_seq": int(raw["enqueue_seq"]) if raw.get("enqueue_seq") else 0,
            "claimed_at": int(raw["claimed_at"]) if raw.get("claimed_at") else 0,
            "worker": raw.get("worker") or "",
            "error": raw.get("error") or "",
            "queue": raw.get("queue") or QUEUE_KEYS.get(raw.get("kind", ""), ""),
        }

    def claim_next(self, worker_id: str) -> dict[str, Any] | None:
        """Claim the next job of the oldest open challenge.

        A newer face request must not cut in front of screen or voice jobs
        that the current round still has queued. The miner collects one
        round at a time, and a cut-in leaves that round short of 100%.
        """
        for _ in range(2):
            challenge_id = self._oldest_queued_challenge()
            if not challenge_id:
                return None
            for queue in POP_ORDER:
                job = self._take(queue, challenge_id, worker_id)
                if job is not None:
                    return job
        return None

    def _oldest_queued_challenge(self) -> str | None:
        """Challenge whose earliest queued job has been waiting the longest."""
        best_id: str | None = None
        best_rank: tuple[int, int] | None = None
        for queue in POP_ORDER:
            for job_id in self.redis.lrange(queue, 0, -1) or []:
                job = self.load(job_id)
                if job is None or job["status"] not in {"queued", ""}:
                    continue
                rank = self._challenge_rank(job)
                challenge_id = job["challenge_id"]
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_id = challenge_id
        return best_id

    def _challenge_rank(self, job: dict[str, Any]) -> tuple[int, int]:
        """Arrival order. Jobs from before the sequence existed stay first."""
        sequence = int(job.get("enqueue_seq") or 0)
        if sequence:
            return (1, sequence)
        return (0, int(job.get("created_at") or 0))

    def _take(self, queue: str, challenge_id: str, worker_id: str) -> dict[str, Any] | None:
        """Move the first queued job of this challenge onto the processing list."""
        for job_id in list(self.redis.lrange(queue, 0, -1) or []):
            job = self.load(job_id)
            if job is None:
                self.redis.lrem(queue, 1, job_id)
                continue
            if job["status"] not in {"queued", ""}:
                self.redis.lrem(queue, 1, job_id)
                continue
            if job["challenge_id"] != challenge_id:
                continue
            if not self.redis.lrem(queue, 1, job_id):
                continue
            self.redis.rpush(PROCESSING_KEY, job_id)
            marked = self._mark_running(job_id, worker_id)
            if marked is None:
                self.redis.lrem(PROCESSING_KEY, 1, job_id)
                continue
            return marked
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

    def _execute(self, build) -> None:
        """Run a pipeline, opening a fresh socket if the idle one has died."""
        import time

        from redis.exceptions import ConnectionError, TimeoutError

        delay = 0.5
        last: Exception | None = None
        for attempt in range(6):
            try:
                build().execute()
                return
            except (ConnectionError, TimeoutError, OSError) as exc:
                last = exc
                pool = getattr(self.redis, "connection_pool", None)
                if pool is not None:
                    try:
                        pool.disconnect(inuse_connections=True)
                    except Exception:
                        pass
                if attempt == 5:
                    break
                time.sleep(delay)
                delay = min(delay * 2, 5)
        assert last is not None
        raise last

    def release(self, job: dict[str, Any]) -> None:
        """Put a claimed job back at the head of its queue.

        Used when the worker crashes after LMOVE and before a result exists.
        The attempt counter is undone so a startup failure does not burn a try.
        """
        job_id = job["id"]
        attempt = max(0, int(job.get("attempt") or 0) - 1)
        queue = job.get("queue") or QUEUE_KEYS[job["kind"]]

        def build():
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
            return pipe

        self._execute(build)

    def finish(self, job_id: str, result: dict[str, Any]) -> None:
        body = json.dumps(result)
        status = result.get("status") or "done"
        error = result.get("error") or ""

        def build():
            pipe = self.redis.pipeline()
            pipe.set(result_key(job_id), body, ex=self.settings.result_ttl_seconds)
            pipe.hset(job_key(job_id), mapping={"status": status, "error": error})
            pipe.lrem(PROCESSING_KEY, 1, job_id)
            return pipe

        self._execute(build)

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
