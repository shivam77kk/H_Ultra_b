from __future__ import annotations

import time

import engine.fetch as fetch_mod
from engine.rank import HybridRanker
from engine.slice import PageSlice


def test_tavily_cooldown_active_helper():
    fetch_mod._provider_cooldown_until["tavily"] = time.monotonic() + 60.0
    assert time.monotonic() < fetch_mod._provider_cooldown_until.get("tavily", 0.0)
    fetch_mod._provider_cooldown_until.clear()


def test_security_role_prefers_isolation_heading_over_intro_fluff():
    rk = HybridRanker()
    slices = [
        PageSlice(slice_id="fluff", kind="section", title="[Official] Security model (3/4)", content="While these early design decisions have proven effective, Cloudflare is continuing to add defense-in-depth.", tokens=30, raw_order=0),
        PageSlice(slice_id="iso", kind="section", title="[Official] Architectural overview > Isolation", content="Workers execute inside V8 isolates providing memory isolation and sandboxing across tenants.", tokens=35, raw_order=1),
    ]
    idx = rk.rank_slices("Cloudflare Workers paid plan", slices, role="security", max_items=2)
    assert slices[idx[0]].slice_id == "iso"


def test_video_paths_and_news_archive_filtered():
    rk = HybridRanker()
    docs = [
        {"url": "https://infinite.mit.edu/video/i-m-pei-designing-louvre-pyramid", "title": "I. M. Pei video", "text": "Louvre Pyramid architect design"},
        {"url": "https://en.wikipedia.org/wiki/Louvre_Pyramid", "title": "Louvre Pyramid", "text": "Louvre glass entrance pyramid architect design I. M. Pei"},
    ]
    r = rk.rank_documents("Louvre glass entrance pyramid architect design", docs, dedup=False)
    assert [docs[x.index]["url"] for x in r] == ["https://en.wikipedia.org/wiki/Louvre_Pyramid"]

    docs_sql = [
        {"url": "https://www.sqlite.org/news.html", "title": "SQLite News", "text": "SQLite official release news"},
        {"url": "https://www.sqlite.org/changes.html", "title": "SQLite Changes", "text": "SQLite official release changes"},
        {"url": "https://www.sqlite.org/chronology.html", "title": "History Of SQLite Releases", "text": "SQLite official release chronology"},
    ]
    rs = rk.rank_documents("newest SQLite 3.x minor series initial release as of June 1 2025", docs_sql, dedup=False)
    assert docs_sql[rs[0].index]["url"] == "https://www.sqlite.org/chronology.html"
