"""Client for the file API. The worker uses this to pull inputs and push outputs."""

from __future__ import annotations

import json
import time
from collections import OrderedDict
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
        # The miner deletes an input after it has collected the early results.
        # Later jobs in the same round still name that file id.
        self._inputs: OrderedDict[str, tuple[bytes, str]] = OrderedDict()

    def _request(self, method: str, path: str, data: bytes | None = None, headers: dict | None = None) -> tuple[int, dict[str, str], bytes]:
        req_headers = {"Authorization": f"Bearer {self.token}"}
        if headers:
            req_headers.update(headers)
        request = Request(self.base_url + path, data=data, headers=req_headers, method=method)
        delay = 1.0
        last: Exception | None = None
        for attempt in range(4):
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    body = response.read()
                    return response.status, dict(response.headers.items()), body
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")
                raise FileClientError(f"{method} {path} failed: {exc.code} {detail}") from exc
            except (URLError, TimeoutError, OSError) as exc:
                last = exc
                if attempt == 3:
                    break
                time.sleep(delay)
                delay = min(delay * 2, 8)
        reason = getattr(last, "reason", None) or last
        raise FileClientError(f"{method} {path} failed: {reason}") from last

    def put(self, data: bytes, content_type: str, filename: str = "") -> dict[str, Any]:
        headers = {"Content-Type": content_type}
        if filename:
            headers["X-Filename"] = filename
        status, _headers, body = self._request("POST", "/v1/files", data=data, headers=headers)
        if status != 201:
            raise FileClientError(f"upload returned {status}")
        return json.loads(body.decode())

    def _remember(self, file_id: str, payload: tuple[bytes, str]) -> None:
        self._inputs[file_id] = payload
        self._inputs.move_to_end(file_id)
        while len(self._inputs) > 8:
            self._inputs.popitem(last=False)

    def get(self, file_id: str) -> tuple[bytes, str]:
        try:
            status, headers, body = self._request("GET", f"/v1/files/{file_id}")
        except FileClientError as exc:
            cached = self._inputs.get(file_id)
            if cached is not None and "404" in str(exc):
                return cached
            raise
        if status != 200:
            raise FileClientError(f"download returned {status}")
        content_type = headers.get("Content-Type") or headers.get("content-type") or "application/octet-stream"
        payload = (body, content_type.split(";")[0].strip())
        self._remember(file_id, payload)
        return payload
