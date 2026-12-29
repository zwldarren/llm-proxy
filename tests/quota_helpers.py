"""Shared offline doubles for provider quota unit and router tests."""

import json
from dataclasses import dataclass
from typing import Any

from llm_proxy.security.base64url import b64url_encode


class FakeResponse:
    """Minimal pooled-session response stand-in."""

    def __init__(self, status_code: int, payload: Any = None, *, json_error: bool = False) -> None:
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error

    def json(self) -> Any:
        if self._json_error:
            raise ValueError("invalid json")
        return self._payload


class FakeHttpClient:
    """Offline stand-in for the pooled AsyncSession; routes by exact URL."""

    def __init__(self, responses: dict[str, Any]) -> None:
        self._responses = dict(responses)
        self.calls: list[dict[str, Any]] = []

    async def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "GET", "url": url, **kwargs})
        return self._resolve(url)

    async def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "POST", "url": url, **kwargs})
        return self._resolve(url)

    def _resolve(self, url: str) -> FakeResponse:
        if url not in self._responses:
            raise AssertionError(f"unexpected URL {url}")
        value = self._responses[url]
        if isinstance(value, list):
            value = value.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


@dataclass
class FakeConfigRow:
    key: str
    value: Any = None
    description: str | None = None


class FakeServerConfigRepository:
    """In-memory ``server_config`` repository double."""

    store: dict[str, FakeConfigRow] = {}

    def __init__(self, _session: Any = None) -> None:
        self.store = type(self).store

    async def get_server_config(
        self, key: str, *, populate_existing: bool = False
    ) -> FakeConfigRow | None:
        return self.store.get(key)

    async def set_server_config(
        self, key: str, value: Any, description: str | None = None
    ) -> FakeConfigRow:
        row = FakeConfigRow(key=key, value=value, description=description)
        self.store[key] = row
        return row

    async def delete_server_config(self, key: str) -> bool:
        return self.store.pop(key, None) is not None


def make_jwt(payload: dict[str, Any]) -> str:
    header = b64url_encode(b'{"alg":"none"}')
    body = b64url_encode(json.dumps(payload).encode())
    return f"{header}.{body}.sig"
