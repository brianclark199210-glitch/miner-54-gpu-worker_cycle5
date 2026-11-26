"""Client for the file API. The worker uses this to pull inputs and push outputs."""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class FileClientError(RuntimeError):
    pass


class FileClient:
    def __init__(self, base_url: str, token: str, timeout: float = 60.0):
        if not token:
            raise FileClientError("FILE_API_TOKEN is required")
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _request(self, method: str, path: str, data: bytes | None = None, headers: dict | None = None) -> tuple[int, dict[str, str], bytes]:
        req_headers = {"Authorization": f"Bearer {self.token}"}
        if headers:
            req_headers.update(headers)
        request = Request(self.base_url + path, data=data, headers=req_headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read()
                return response.status, dict(response.headers.items()), body
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise FileClientError(f"{method} {path} failed: {exc.code} {detail}") from exc
        except URLError as exc:
            raise FileClientError(f"{method} {path} failed: {exc.reason}") from exc

    def put(self, data: bytes, content_type: str, filename: str = "") -> dict[str, Any]:
        headers = {"Content-Type": content_type}
        if filename:
            headers["X-Filename"] = filename
        status, _headers, body = self._request("POST", "/v1/files", data=data, headers=headers)
        if status != 201:
            raise FileClientError(f"upload returned {status}")
        return json.loads(body.decode())

    def get(self, file_id: str) -> tuple[bytes, str]:
        status, headers, body = self._request("GET", f"/v1/files/{file_id}")
        if status != 200:
            raise FileClientError(f"download returned {status}")
        content_type = headers.get("Content-Type") or headers.get("content-type") or "application/octet-stream"
        return body, content_type.split(";")[0].strip()
