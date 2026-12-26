from __future__ import annotations

import pytest

from engine.multihop import decompose_query, pick_hop_links, select_covering_set
from engine.rank import ranker


def test_different_roles_produce_different_first_results():
    ranker.load()
    docs = [
        {
            "title": "Cloud Platform Pricing",
            "text": "Paid plan minimum monthly charge is $5 per month. Extra requests cost $0.30 per million requests with billing invoices.",
            "date": "2026-08-01",
            "provenance": "official",
        },
        {
            "title": "Cloud Runtime Resource Limits",
            "text": "Each request isolate can use 128 MB memory and up to 50 ms CPU time with automatic horizontal scaling and runtime metrics.",
            "date": "2026-08-01",
            "provenance": "official",
        },
        {
            "title": "Cloud Isolation Architecture",
            "text": "Customer workloads run inside separate V8 isolates with strict memory sandboxing. Security patches and V8 zero-day fixes are deployed within hours.",
            "date": "2026-08-01",
            "provenance": "official",
        },
    ]
    q = "serverless platform paid plan details"
    r_fin = ranker.rank_documents(q, docs, role="finance manager reviewing monthly budget and billing costs")
    r_eng = ranker.rank_documents(q, docs, role="backend engineer checking CPU time and memory limits")
    r_sec = ranker.rank_documents(q, docs, role="security auditor verifying tenant isolation and patching")

    top_indices = [r_fin[0].index, r_eng[0].index, r_sec[0].index]
    assert top_indices == [0, 1, 2], f"Expected [0,1,2], got {top_indices} (ml_ready={ranker.ml_ready})"


async def test_multihop_decompose_link_follow_and_mmr_coverage():
    q = "How old was Alpha University when the person whom the longest river located entirely within Northland is named after was born?"
    subs = await decompose_query(q)
    assert len(subs) >= 2

    html = """<html><body>
      <p>The longest river entirely within Northland is the <a href="http://example.org/river">Vesper River</a>, named after explorer <a href="http://example.org/explorer">Arthur Vesper</a>.</p>
      <p>Unrelated link: <a href="http://example.org/weather">Local weather forecast</a>.</p>
    </body></html>"""
    links = pick_hop_links(html, "http://example.org/start", subs, {"http://example.org/start"}, hop=1)
    assert any(l.url.endswith("/explorer") or l.url.endswith("/river") for l in links)

    docs = [
        {"url": "http://example.org/univ", "title": "Alpha University History", "text": "Alpha University was founded in 1636 in the eastern colony.", "date": "2025-01-01"},
        {"url": "http://example.org/river", "title": "Vesper River", "text": "The longest river located entirely within Northland is named after explorer Arthur Vesper.", "date": "2025-02-01"},
        {"url": "http://example.org/explorer", "title": "Arthur Vesper Biography", "text": "Explorer Arthur Vesper was born in 1762 and mapped the northern watershed.", "date": "2025-03-01"},
        {"url": "http://example.org/noise", "title": "Tourism", "text": "Hotels and restaurants near the river valley offer weekend tours.", "date": "2025-04-01"},
    ]
    chosen, labels, report = select_covering_set(docs, [0.7, 0.8, 0.75, 0.3], subs, max_results=3)
    chosen_urls = {docs[i]["url"] for i in chosen}
    assert "http://example.org/univ" in chosen_urls
    assert "http://example.org/river" in chosen_urls or "http://example.org/explorer" in chosen_urls
    assert len(report) == len(subs)
