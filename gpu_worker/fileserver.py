"""Disk-backed file store and the download API.

The miner uploads a seed image or a reference WAV. The worker downloads it
with GET /v1/files/{file_id}. Redis only stores the id.
"""

from __future__ import annotations

import hashlib
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from gpu_worker.config import Settings


FILE_ID_RE = re.compile(r"^[a-f0-9]{32}$")


class FileStoreError(Exception):
    pass


class FileStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, data: bytes, content_type: str, filename: str = "") -> dict[str, Any]:
        if not data:
            raise FileStoreError("empty file")
        digest = hashlib.sha256(data).hexdigest()
        file_id = digest[:32]
        folder = self.root / file_id[:2]
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / file_id
        meta_path = folder / f"{file_id}.json"
        if not target.exists():
            tmp = folder / f".{file_id}.partial"
            tmp.write_bytes(data)
            tmp.replace(target)
        meta = {
            "file_id": file_id,
            "sha256": digest,
            "size": len(data),
            "content_type": content_type or "application/octet-stream",
            "filename": Path(filename).name if filename else "",
        }
        meta_path.write_text(json.dumps(meta))
        return meta

    def read(self, file_id: str) -> tuple[bytes, dict[str, Any]]:
        if not FILE_ID_RE.match(file_id or ""):
            raise FileStoreError("bad file id")
        target = self.root / file_id[:2] / file_id
        meta_path = self.root / file_id[:2] / f"{file_id}.json"
        if not target.is_file():
            raise FileStoreError("not found")
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {
            "file_id": file_id,
            "content_type": "application/octet-stream",
            "size": target.stat().st_size,
        }
        return target.read_bytes(), meta


def _token_ok(header: str | None, expected: str) -> bool:
    import hmac

    if not expected or not header:
        return False
    prefix = "Bearer "
    if not header.startswith(prefix):
        return False
    given = header[len(prefix):].strip()
    return hmac.compare_digest(given, expected)


def make_handler(store: FileStore, settings: Settings):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep tokens and bodies out of the access log.
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def _authorized(self) -> bool:
            if _token_ok(self.headers.get("Authorization"), settings.file_api_token):
                return True
            self._json(401, {"error": "unauthorized"})
            return False

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/health":
                self._json(200, {"ok": True})
                return
            if not self._authorized():
                return
            prefix = "/v1/files/"
            if not path.startswith(prefix):
                self._json(404, {"error": "not found"})
                return
            file_id = path[len(prefix):]
            try:
                data, meta = store.read(file_id)
            except FileStoreError:
                self._json(404, {"error": "not found"})
                return
            self._send(200, data, meta.get("content_type") or "application/octet-stream")

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path != "/v1/files":
                self._json(404, {"error": "not found"})
                return
            if not self._authorized():
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._json(400, {"error": "bad content length"})
                return
            if length <= 0:
                self._json(400, {"error": "empty file"})
                return
            if length > settings.max_upload_bytes:
                self._json(413, {"error": "file too large"})
                return
            data = self.rfile.read(length)
            if len(data) != length:
                self._json(400, {"error": "short read"})
                return
            content_type = (self.headers.get("Content-Type") or "application/octet-stream").split(";")[0]
            filename = self.headers.get("X-Filename") or ""
            try:
                meta = store.save(data, content_type.strip(), filename)
            except FileStoreError as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(201, meta)

    return Handler


def serve(settings: Settings | None = None) -> None:
    cfg = settings or Settings.from_env()
    if not cfg.file_api_token:
        raise SystemExit("FILE_API_TOKEN is required")
    store = FileStore(cfg.file_root)
    server = ThreadingHTTPServer((cfg.file_api_host, cfg.file_api_port), make_handler(store, cfg))
    print(f"file api listening on {cfg.file_api_host}:{cfg.file_api_port}", flush=True)
    server.serve_forever()
