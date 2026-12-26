from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from engine.config import settings
from engine.fetch import Fetcher, _tavily_key_cooldown_until
from engine.llm import optional_llm_json, reset_llm_state


def test_llm_rotates_on_429_to_fallback_key(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_llm_state()
    monkeypatch.setattr(settings, "enable_llm", True)
    monkeypatch.setattr(settings, "llm_api_url", "https://example.invalid/v1/chat/completions")
    monkeypatch.setattr(settings, "llm_api_key", "key-primary")
    monkeypatch.setattr(settings, "llm_api_keys", ("key-primary", "key-fallback"))
    monkeypatch.setattr(settings, "llm_model", "test-model")
    monkeypatch.setattr(settings, "llm_timeout_s", 4.0)

    seen_auth: list[str] = []

    async def fake_post(url, json=None, headers=None, timeout=None):
        seen_auth.append(headers["Authorization"])
        req = httpx.Request("POST", url)
        if headers["Authorization"] == "Bearer key-primary":
            return httpx.Response(429, request=req)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"synonyms": ["crisis"]}'}}]},
            request=req,
        )

    fake_client = MagicMock()
    fake_client.post = AsyncMock(side_effect=fake_post)
    with patch("engine.llm._get_client", return_value=fake_client):
        res = asyncio.run(optional_llm_json("sys", "data"))
    assert res == {"synonyms": ["crisis"]}
    assert seen_auth == ["Bearer key-primary", "Bearer key-fallback"]


def test_tavily_extract_rotates_on_429(monkeypatch: pytest.MonkeyPatch) -> None:
    _tavily_key_cooldown_until.clear()
    monkeypatch.setattr(settings, "tavily_api_key", "tvly-primary")
    monkeypatch.setattr(settings, "tavily_api_keys", ("tvly-primary", "tvly-fallback"))

    seen_keys: list[str] = []

    async def fake_post(url, json=None, timeout=None):
        seen_keys.append(json["api_key"])
        req = httpx.Request("POST", url)
        if json["api_key"] == "tvly-primary":
            return httpx.Response(429, request=req)
        return httpx.Response(
            200,
            json={"results": [{"raw_content": "Extracted real content " * 10}]},
            request=req,
        )

    from engine.cache import EngineCache
    from engine.record import FlightRecorder

    f = Fetcher(EngineCache(), FlightRecorder())
    f._client = MagicMock()
    f._client.post = AsyncMock(side_effect=fake_post)
    out = asyncio.run(f.extract_public_url("https://example.org/doc", deadline_at=1e12))
    assert out and "Extracted real content" in out
    assert seen_keys == ["tvly-primary", "tvly-fallback"]
