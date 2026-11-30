"""Command line.

    python -m gpu_worker file-api
    python -m gpu_worker worker
    python -m gpu_worker enqueue --challenge demo --image seed.png --voice ref.wav
    python -m gpu_worker wait --challenge demo --timeout 100
    python -m gpu_worker check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gpu_worker.config import Settings
from gpu_worker.fileserver import serve as serve_files
from gpu_worker.worker import serve as serve_worker


def _settings() -> Settings:
    cfg = Settings.from_env()
    if not cfg.file_api_token:
        raise SystemExit("Set FILE_API_TOKEN before starting.")
    return cfg


def _client(cfg: Settings):
    from gpu_worker.client import WorkerClient
    from gpu_worker.queue import connect

    return WorkerClient(connect(cfg.redis_url), cfg)


def _cmd_enqueue(cfg: Settings, args: argparse.Namespace) -> int:
    from gpu_worker.client import demo_round_specs

    image = Path(args.image).read_bytes()
    wav = Path(args.voice).read_bytes() if args.voice else None
    faces, screen, voices = demo_round_specs()
    if args.text:
        for voice in voices:
            voice["target_text"] = args.text
    client = _client(cfg)
    job_ids = client.submit_round(
        challenge_id=args.challenge,
        image=image,
        face_requests=faces,
        screen_request=screen,
        wav=wav,
        voice_requests=voices if wav else None,
        image_filename=Path(args.image).name,
        voice_filename=Path(args.voice).name if args.voice else "reference.wav",
    )
    print(json.dumps({"challenge_id": args.challenge, "jobs": job_ids}, indent=2))
    return 0


def _cmd_wait(cfg: Settings, args: argparse.Namespace) -> int:
    client = _client(cfg)
    job_ids = client.queue.challenge_job_ids(args.challenge)
    if not job_ids:
        print(f"no jobs for challenge {args.challenge}", file=sys.stderr)
        return 1
    done = client.wait(job_ids, timeout=args.timeout)
    pending = [job_id for job_id in job_ids if job_id not in done]
    print(json.dumps({"done": done, "pending": pending}, indent=2))
    return 0 if not pending else 2


def _cmd_check(cfg: Settings) -> int:
    from urllib.error import URLError
    from urllib.request import urlopen

    from gpu_worker.queue import connect

    health_url = cfg.file_api_url + "/health"
    try:
        with urlopen(health_url, timeout=5) as response:
            health = response.read().decode()
    except URLError as exc:
        print(f"file API {health_url} failed: {exc.reason}", file=sys.stderr)
        return 1
    try:
        connect(cfg.redis_url).ping()
    except Exception as exc:
        print(f"redis ping failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"file_api": json.loads(health), "redis": "pong"}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gpu-worker")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("file-api", help="serve seed images and reference audio")
    sub.add_parser("worker", help="pull jobs and run them on CUDA")
    sub.add_parser("check", help="ping Redis and the file API")

    enqueue = sub.add_parser("enqueue", help="upload a round and push eleven jobs")
    enqueue.add_argument("--challenge", required=True)
    enqueue.add_argument("--image", required=True, help="seed face image")
    enqueue.add_argument("--voice", help="reference WAV")
    enqueue.add_argument("--text", default="three orange book apple")

    wait = sub.add_parser("wait", help="wait until a challenge's jobs finish")
    wait.add_argument("--challenge", required=True)
    wait.add_argument("--timeout", type=float, default=100)

    args = parser.parse_args(argv)
    cfg = _settings()
    if args.command == "file-api":
        serve_files(cfg)
        return 0
    if args.command == "worker":
        serve_worker(cfg)
        return 0
    if args.command == "check":
        return _cmd_check(cfg)
    if args.command == "enqueue":
        return _cmd_enqueue(cfg, args)
    if args.command == "wait":
        return _cmd_wait(cfg, args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
