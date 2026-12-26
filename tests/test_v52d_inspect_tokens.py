from __future__ import annotations

import httpx
import pytest

import server
from engine.fetch import FetchedPage
from engine.slice import _make_slice_id


def test_v52d_compact_slice_id_deterministic_and_short():
    sid1 = _make_slice_id("https://example.org/long/path", "section", "A Very Long Section Heading Name", "body text content", 0)
    sid2 = _make_slice_id("https://example.org/long/path", "section", "A Very Long Section Heading Name", "body text content", 0)
    sid3 = _make_slice_id("https://example.org/long/path", "table", "A Very Long Section Heading Name", "body text content", 0)
    assert sid1 == sid2
    assert sid1 != sid3
    assert len(sid1) == 12
    assert sid1.startswith("s-")


@pytest.mark.asyncio
async def test_v52d_inspect_outline_cap_preserves_ugc_and_trims_prose(monkeypatch):
    prose_html = (
        "<html><head><title>Reference Manual</title></head><body>"
        + "".join(
            f"<h2>Section {i} Details and Background Overview</h2><p>Measurement note {i} reports latency {10 + i} ms with standard configuration parameters for benchmark verification.</p>"
            for i in range(1, 9)
        )
        + "</body></html>"
    )
    ugc_html = (
        "<html><head><title>Product Page</title></head><body>"
        "<h2>Overview</h2><p>Standard extract product specifications and brewing guidance details.</p>"
        "<section class='reviews'>"
        + "".join(
            f"<article class='review'><h3>Review {i}</h3><p>Reviewer {i} feedback about lot {100 + i} and batch quality observations for testing purposes.</p></article>"
            for i in range(1, 8)
        )
        + "</section></body></html>"
    )

    async def fake_fetch(url, **kwargs):
        body = ugc_html if "ugc" in url else prose_html
        return FetchedPage(url=url, final_url=url, status_code=200, content_type="text/html", body_text=body, elapsed_ms=5, fetch_via="http")

    server.cache.clear()
    monkeypatch.setattr(server.fetcher, "fetch", fake_fetch)
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as client:
        r_prose = await client.post(
            "/inspect",
            json={"contract": "agent-search/1", "url": "https://example.org/manual", "query": "latency measurement"},
        )
        assert r_prose.status_code == 200
        ol_prose = r_prose.json()["outline"]
        assert 1 <= len(ol_prose) <= 3
        assert all(len(x["slice_id"]) == 12 for x in ol_prose)
        assert all(len(x["title"]) <= 72 for x in ol_prose)

        r_ugc = await client.post(
            "/inspect",
            json={"contract": "agent-search/1", "url": "https://example.org/ugc", "query": "lot feedback"},
        )
        assert r_ugc.status_code == 200
        ol_ugc = r_ugc.json()["outline"]
        assert len(ol_ugc) >= 4
