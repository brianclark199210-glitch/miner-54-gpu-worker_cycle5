"""Environment configuration for the queue, the file API, and the GPU worker."""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    redis_url: str
    file_api_url: str
    file_api_token: str
    file_root: str
    file_api_host: str
    file_api_port: int
    max_upload_bytes: int
    miid_subnet_root: str
    image_engine: str
    flux_device: str
    voice_command: str
    voice_apply_noise: bool
    voice_timeout_seconds: int
    visibility_seconds: int
    max_attempts: int
    worker_id: str
    result_ttl_seconds: int

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            redis_url=_env("REDIS_URL", "redis://127.0.0.1:6379/0"),
            file_api_url=_env("FILE_API_URL", "http://127.0.0.1:8088").rstrip("/"),
            file_api_token=_env("FILE_API_TOKEN", ""),
            file_root=_env("FILE_ROOT", "data/files"),
            file_api_host=_env("FILE_API_HOST", "0.0.0.0"),
            file_api_port=int(_env("FILE_API_PORT", "8088")),
            max_upload_bytes=int(_env("FILE_MAX_BYTES", str(64 * 1024 * 1024))),
            miid_subnet_root=_env(
                "MIID_SUBNET_ROOT",
                "/root/bittensor/vegabond/MIID-subnet",
            ),
            image_engine=_env("GW_IMAGE_ENGINE", "miid"),
            flux_device=_env("FLUX_DEVICE", "cuda"),
            voice_command=_env("GW_VOICE_COMMAND", ""),
            voice_apply_noise=_flag("GW_VOICE_APPLY_NOISE", True),
            voice_timeout_seconds=int(_env("GW_VOICE_TIMEOUT", "90")),
            visibility_seconds=int(_env("GW_VISIBILITY_SECONDS", "900")),
            max_attempts=int(_env("GW_MAX_ATTEMPTS", "2")),
            worker_id=_env("GW_WORKER_ID", socket.gethostname()),
            result_ttl_seconds=int(_env("GW_RESULT_TTL", "86400")),
        )


# Redis key layout. Payloads stay small: file bytes live on the file API.
QUEUE_KEYS = {
    "face": "gw:q:face",
    "screen": "gw:q:screen",
    "voice": "gw:q:voice",
}
# Inside one challenge: face images, then the screen image, then voice clips.
POP_ORDER = ("gw:q:face", "gw:q:screen", "gw:q:voice")
PROCESSING_KEY = "gw:processing"
WAKE_KEY = "gw:wake"


def job_key(job_id: str) -> str:
    return f"gw:job:{job_id}"


def result_key(job_id: str) -> str:
    return f"gw:result:{job_id}"


def challenge_key(challenge_id: str) -> str:
    return f"gw:challenge:{challenge_id}"
