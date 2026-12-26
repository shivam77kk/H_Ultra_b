from __future__ import annotations

import httpx
import pytest

from engine.fetch import Fetcher
from engine.rank import HybridRanker
from engine.slice import PageSlice, analyze_page


def test_v53_proceedings_total_beats_theme_track_subset_and_general_chair():
    r = HybridRanker()
    slices = [
        PageSlice(
            slice_id="gc",
            kind="section",
            title="[PDF] Proceedings front matter (p.1)",
            content="Message from the General Chair. It is my great pleasure and honor to welcome you to the 63rd Annual Meeting held in Vienna.",
            tokens=30,
            raw_order=0,
        ),
        PageSlice(
            slice_id="subset",
            kind="section",
            title="[PDF] Proceedings front matter (p.8)",
            content="We received 124 submissions to the special theme track during the review phase. Among these, 29 papers were accepted to the main conference and a further 27 to the Findings.",
            tokens=40,
            raw_order=1,
        ),
        PageSlice(
            slice_id="p5",
            kind="section",
            title="[PDF] Proceedings front matter (p.5)",
            content="I want to express my deepest thanks to our Program Chairs. Overall, we received more than 12,148 submissions and accepted 2,296 at the main conference and 2,163 as findings.",
            tokens=40,
            raw_order=2,
        ),
        PageSlice(
            slice_id="total",
            kind="section",
            title="[PDF] Proceedings front matter (p.7)",
            content="In total, there are 2,296 papers accepted to the Main Conference and 2,163 papers accepted to Findings. In total, we had 12,148 unique submissions. The acceptance rate is 18.9% for Main Conference papers.",
            tokens=45,
            raw_order=3,
        ),
    ]
    order = r.rank_slices("most recent ACL main conference proceedings front matter: papers accepted", slices)
    assert slices[order[0]].slice_id == "p5"
    assert slices[order[1]].slice_id == "total"
    assert slices[order[-1]].slice_id in {"subset", "gc"}


def test_v53_table_header_footnote_markers_stripped_preserving_data_and_years():
    html = """
    <html><head><title>Pricing</title></head><body>
    <table>
      <caption>Service Plan</caption>
      <thead><tr><th>Plan</th><th>Requests <sup>1, 2, 3, 4</sup></th><th>FY 2023</th><th>Latency</th></tr></thead>
      <tbody>
        <tr><td>Free</td><td>100,000 per day</td><td>2023 baseline</td><td>10 ms</td></tr>
        <tr><td>Paid</td><td>10 million included +$0.30/M</td><td>2023 baseline</td><td>5 min</td></tr>
      </tbody>
    </table>
    <p>1. Footnote about billing terms and regional allocation details.</p>
    </body></html>
    """
    an = analyze_page(html, "https://example.org/pricing")
    tbl = [s for s in an.slices if s.kind == "table"]
    assert tbl
    joined = "\n".join(s.content for s in tbl)
    assert "Requests 1, 2, 3, 4" not in joined
    assert "| Requests |" in joined
    assert "FY 2023" in joined


@pytest.mark.asyncio
async def test_v53_pdf_fetch_retries_transient_timeout(monkeypatch):
    import server

    fetcher = server.fetcher
    calls = {"n": 0}

    async def fake_http_get(url, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("simulated transient timeout")
        return (200, url, "application/pdf", "", {}, b"%PDF-1.4 dummy")

    server.cache.clear()
    monkeypatch.setattr(fetcher, "_http_get", fake_http_get)
    pg = await fetcher.fetch("https://example.org/2025.proc-long.0.pdf")
    assert calls["n"] == 2
    assert pg.status_code == 200
    assert pg.raw_bytes.startswith(b"%PDF")
    assert pg.error is None


@pytest.mark.asyncio
async def test_v53_pricing_slice_filter_via_inspect_and_open(monkeypatch):
    import httpx as _hx
    import server
    from engine.fetch import FetchedPage

    # Two distinct sections so pricing overview gets merged with numeric free-tier sentence from the second section
    html = """
    <html><head><title>Function Pricing</title></head><body>
      <h2>Event Functions Pricing</h2>
      <p>Event Functions are priced based on the number of requests served and duration measured in GB-seconds.
      The free tier includes one million requests and 400,000 GB-seconds per month.
      On-demand duration pricing tiers apply to aggregate monthly usage across the same architecture and region within the account.
      If you use consolidated billing across multiple organizations, pricing tiers apply across every linked account in the organization.
      Billing aggregation rules govern how sub-accounts combine capacity allocations during each calendar invoice cycle and settlement window.
      You can allocate any amount of memory between 128 MB and 10,240 MB, in 1 MB increments.
      Standard invoicing reports aggregate meter readings for enterprise finance teams reviewing quarterly spend breakdowns and allocations.
      Regional capacity reservations follow separate contractual agreements negotiated with account representatives outside standard utility metering.</p>
      <h2>Request Charge Summary</h2>
      <p>The monthly request price is $0.20 per one million requests and the free tier provides 1 million requests per month.</p>
    </body></html>
    """

    async def fake_fetch(url, **kwargs):
        return FetchedPage(url=url, final_url=url, status_code=200, content_type="text/html", body_text=html, elapsed_ms=5, fetch_via="http")

    server.cache.clear()
    server.cache.remember_role("https://example.org/fn-pricing", "anon", "finance", rank_idx=0)
    monkeypatch.setattr(server.fetcher, "fetch", fake_fetch)
    transport = _hx.ASGITransport(app=server.app)
    async with _hx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as client:
        ri = await client.post(
            "/inspect",
            json={"contract": "agent-search/1", "url": "https://example.org/fn-pricing", "query": "Event Functions launch review"},
        )
        assert ri.status_code == 200
        ol = ri.json()["outline"]
        assert ol
        ro = await client.post(
            "/open",
            json={"contract": "agent-search/1", "url": "https://example.org/fn-pricing", "slice_id": ol[0]["slice_id"]},
        )
        assert ro.status_code == 200
        body = ro.json()["content"]
        assert "one million requests" in body
        assert "1 million requests per month" in body
        assert "128 MB and 10,240 MB" in body
        assert "consolidated billing" not in body
