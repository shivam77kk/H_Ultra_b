from __future__ import annotations

import json
from fastapi.testclient import TestClient

import server


def test_v49_pricing_numeric_free_tier_and_security_optionality_merged(monkeypatch):
    from engine.fetch import FetchedPage

    pricing_html = """
    <html><head><title>Widget Cloud Pricing</title></head><body>
    <h1>Widget Cloud Pricing</h1>
    <p>Widget functions are priced per request and duration. The free tier includes one million requests and 400,000 GB-seconds per month for standard workloads.</p>
    <h2>Example</h2>
    <p>The monthly request price is $0.20 per one million requests and the free tier provides 1 million requests per month. Remaining requests are billed normally.</p>
    </body></html>
    """
    sec_html = """
    <html><head><title>Securing Environment Variables</title></head><body>
    <h1>Securing Environment Variables</h1>
    <p>Widget always encrypts environment variables at rest with a default managed key. If you prefer, you can provide a customer managed key instead for rotation control.</p>
    <h2>Setup procedure</h2>
    <ul><li>Expand encryption configuration settings.</li><li>(Optional) Specify your customer managed key for encryption at rest.</li></ul>
    </body></html>
    """

    async def fake_fetch(url, account=None, deadline_at=None, **kwargs):
        html = pricing_html if "pricing" in url else sec_html
        return FetchedPage(
            url=url,
            final_url=url,
            status_code=200,
            content_type="text/html",
            body_text=html,
            raw_bytes=html.encode(),
            fetch_via="http",
            elapsed_ms=5,
        )

    monkeypatch.setattr(server.fetcher, "fetch", fake_fetch)
    server.cache.clear()
    server.cache.remember_role("https://example.org/pricing", "anon", "finance", rank_idx=0)
    server.cache.remember_role("https://example.org/security", "anon", "security", rank_idx=0)

    client = TestClient(server.app)
    r_ins_p = client.post(
        "/inspect",
        json={"contract": "agent-search/1", "url": "https://example.org/pricing", "query": "Widget Cloud review"},
    )
    assert r_ins_p.status_code == 200
    s0_p = r_ins_p.json()["outline"][0]["slice_id"]
    r_open_p = client.post(
        "/open",
        json={"contract": "agent-search/1", "url": "https://example.org/pricing", "slice_id": s0_p},
    )
    assert "1 million requests per month" in r_open_p.json()["content"]
    assert "$0.20" in r_open_p.json()["content"]

    r_ins_s = client.post(
        "/inspect",
        json={"contract": "agent-search/1", "url": "https://example.org/security", "query": "Widget Cloud review"},
    )
    assert r_ins_s.status_code == 200
    s0_s = r_ins_s.json()["outline"][0]["slice_id"]
    r_open_s = client.post(
        "/open",
        json={"contract": "agent-search/1", "url": "https://example.org/security", "slice_id": s0_s},
    )
    assert "optional" in r_open_s.json()["content"].lower()
    assert "customer managed key" in r_open_s.json()["content"].lower()
