from __future__ import annotations

import httpx
import pytest

import server
from engine.dates import extract_document_date
from engine.fetch import SearchHit
from engine.multihop import SubQuestion, select_covering_set
from engine.rank import HybridRanker
from engine.safety import sanitize_html


def test_v54_gov_with_fact_beats_org_brochure_on_dedication_query():
    r = HybridRanker()
    docs = [
        {
            "url": "https://www.nationalparks.org/explore/parks/example-monument",
            "title": "Example National Monument",
            "text": "The monument is a symbol of freedom and opportunity visited by millions every year.",
            "date": None,
        },
        {
            "url": "https://www.nps.gov/exmp/",
            "title": "Example National Monument (U.S. National Park Service)",
            "text": "It was dedicated by President Example on October 28, 1886.",
            "date": None,
        },
    ]
    ranked = r.rank_documents("Example monument dedication year National Park Service history", docs)
    assert docs[ranked[0].index]["url"] == "https://www.nps.gov/exmp/"


def test_v54_htmldate_lifespan_death_date_returns_null():
    bio_html = (
        "<html><head><title>Jane Doe - Encyclopedia</title></head><body>"
        "<p>Jane Doe (19 October 1910 – 21 August 1995) was a physicist who studied stellar structure.</p>"
        "</body></html>"
    )
    assert extract_document_date(bio_html, url="https://en.wikipedia.org/wiki/Jane_Doe") is None

    meta_html = (
        '<html><head><meta property="article:published_time" content="2024-05-12T00:00:00Z"></head>'
        "<body><p>Jane Doe (19 October 1910 – 21 August 1995).</p></body></html>"
    )
    assert extract_document_date(meta_html, url="https://en.wikipedia.org/wiki/Jane_Doe") == "2024-05-12"

    edgar_html = "<html><body><p>Balance Sheet</p></body></html>"
    assert (
        extract_document_date(edgar_html, url="https://www.sec.gov/Archives/edgar/data/12345/000001234524000001/co-20231231.htm")
        == "2023-12-31"
    )


def test_v54_multihop_stops_padding_after_full_coverage():
    docs = [
        {"url": "https://a.example.org/1", "title": "Alpha tower namesake", "text": "Alpha tower is named after Jane Doe.", "date": None},
        {"url": "https://b.example.org/2", "title": "Jane Doe birth", "text": "Jane Doe was born in 1832.", "date": None},
        {"url": "https://c.example.org/3", "title": "Blog post one", "text": "General trivia about towers and travel.", "date": None},
        {"url": "https://d.example.org/4", "title": "Blog post two", "text": "More unrelated tourism background notes.", "date": None},
        {"url": "https://e.example.org/5", "title": "Blog post three", "text": "Extra sightseeing tips and hotel deals.", "date": None},
    ]
    sub_qs = [
        SubQuestion(label="namesake", query="Alpha tower namesake", key_terms={"alpha", "tower", "namesake"}),
        SubQuestion(label="birth", query="Jane Doe birth", key_terms={"jane", "doe", "birth"}),
    ]
    chosen, _, report = select_covering_set(docs, [5.0, 4.8, 1.0, 0.9, 0.8], sub_qs, max_results=5)
    assert all(c["score"] >= 0.15 for c in report)
    # 2 covering docs + at most 1 backup = <= 3 (no 5-doc padding!)
    assert len(chosen) <= 3


@pytest.mark.asyncio
async def test_v54_prize_facts_dedups_sibling_biographical(monkeypatch):
    async def fake_search(query, **kwargs):
        return (
            [
                SearchHit(
                    url="https://www.nobelprize.org/prizes/medicine/1945/sample/facts/",
                    title="Sample Laureate – Biographical",
                    snippet="Sample Laureate Nobel Prize in Medicine 1945 Born 1898 Adelaide",
                    date=None,
                    source="mock",
                ),
                SearchHit(
                    url="https://www.nobelprize.org/prizes/medicine/1945/sample/biographical/",
                    title="Sample Laureate – Biographical",
                    snippet="Long biographical essay born 1898 Adelaide Australia medicine",
                    date=None,
                    source="mock",
                ),
            ],
            [],
            "mock",
        )

    async def fake_fetch(url, **kwargs):
        from engine.fetch import FetchedPage
        return FetchedPage(url=url, final_url=url, status_code=404, content_type="", body_text="", elapsed_ms=1, fetch_via="http", error="skip")

    server.cache.clear()
    monkeypatch.setattr(server.fetcher, "search_open_web", fake_search)
    monkeypatch.setattr(server.fetcher, "fetch", fake_fetch)
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as client:
        r = await client.post(
            "/find",
            json={"contract": "agent-search/1", "query": "Sample laureate Adelaide birth", "role": None, "freshness": None},
        )
        assert r.status_code == 200
        urls = [x["url"] for x in r.json()["results"]]
        assert "https://www.nobelprize.org/prizes/medicine/1945/sample/facts/" in urls
        assert "https://www.nobelprize.org/prizes/medicine/1945/sample/biographical/" not in urls


def test_v54_large_html_emits_partial_safety_warning():
    big_html = "<html><body>" + ("<p>data</p>" * 1_100_000) + "</body></html>"
    assert len(big_html) > 12_000_000
    rep = sanitize_html(big_html)
    assert any(w.code == "partial" and ">12 MB" in w.detail for w in rep.warnings)
