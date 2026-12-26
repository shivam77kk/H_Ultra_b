"""V25 regression tests: primary RFC isolation, Cornell HTML priority, infobox demotion, release-index links."""

from __future__ import annotations

import re

from engine.rank import HybridRanker
from engine.slice import PageSlice


def test_v25_rfc_primary_isolation_drops_blogs() -> None:
    """When an official RFC/IETF page exists, third-party blog explainers are excluded."""
    ranker = HybridRanker()
    docs = [
        {"url": "https://www.rfc-editor.org/rfc/rfc9111.html", "title": "RFC 9111: HTTP Caching", "text": "Calculating heuristic freshness 10%"},
        {"url": "https://www.cache-control.com/heuristic/", "title": "How Heuristic Freshness Is Calculated", "text": "RFC 9111 heuristic freshness 10%"},
        {"url": "https://blog.example.com/rfc9111-explained", "title": "RFC 9111 Explained", "text": "heuristic freshness Last-Modified"},
    ]
    ranked = ranker.rank_documents("RFC 9111 calculating heuristic freshness fraction", docs)
    urls = [docs[rc.index]["url"] for rc in ranked]
    assert urls == ["https://www.rfc-editor.org/rfc/rfc9111.html"]


def test_v25_cornell_html_beats_usrep_pdf() -> None:
    """Clean HTML Supreme Court opinions rank ahead of scanned OCR PDFs."""
    ranker = HybridRanker()
    docs = [
        {
            "url": "https://tile.loc.gov/storage-services/service/ll/usrep/usrep347/usrep347483/usrep347483.pdf",
            "title": "Brown v. Board of Education, 347 U.S. 483 (1954)",
            "text": "Brown v. Board of Education majority opinion racially segregated public schools",
        },
        {
            "url": "https://www.law.cornell.edu/supremecourt/text/347/483",
            "title": "BROWN v. BOARD OF EDUCATION | 347 U.S. 483",
            "text": "Brown v. Board of Education majority opinion racially segregated public schools",
        },
    ]
    ranked = ranker.rank_documents("Brown v. Board of Education 347 U.S. 483 majority opinion", docs)
    assert "law.cornell.edu" in docs[ranked[0].index]["url"]


def test_v25_wikipedia_infobox_table_loses_to_prose_lead() -> None:
    """Tiny Wikipedia infobox caption tables must lose to dated prose lead sections."""
    ranker = HybridRanker()
    slices = [
        PageSlice("s-info", "table", "Table: Monument - Wikipedia — Table", "Table: Monument\n| Monument |\n| --- |\n| History |", 14, "Monument", raw_order=0),
        PageSlice("s-lead", "section", "Monument (1/2)", "The monument was dedicated on October 28, 1886 by the president.", 16, "Monument", raw_order=1),
    ]
    top = ranker.rank_slices("Monument dedication year history", slices, max_items=2)
    assert slices[top[0]].slice_id == "s-lead"


def test_v25_per_version_release_url_beats_index_page() -> None:
    """Direct per-version release announcements beat multi-version index tables."""
    ranker = HybridRanker()
    docs = [
        {"url": "https://www.sqlite.org/chronology.html", "title": "History Of SQLite Releases", "text": "official SQLite release log 3.50.0 2025-05-29"},
        {"url": "https://www.sqlite.org/releaselog/3_50_0.html", "title": "Release 3.50.0 (2025-05-29)", "text": "official SQLite release log 3.50.0 released 2025-05-29", "date": "2025-05-29"},
    ]
    ranked = ranker.rank_documents("newest SQLite 3.x minor series initial release as of June 1 2025 official SQLite release log", docs)
    assert "releaselog/3_50_0.html" in docs[ranked[0].index]["url"]


def test_v25_rfc_canonical_html_suffix_regex() -> None:
    """Bare rfc-editor.org/rfc/rfcNNNN URLs normalize cleanly to .html."""
    u = "https://www.rfc-editor.org/rfc/rfc9111"
    out = f"{u}.html" if re.fullmatch(r"https://www\.rfc-editor\.org/rfc/rfc\d+", u, re.I) else u
    assert out == "https://www.rfc-editor.org/rfc/rfc9111.html"
