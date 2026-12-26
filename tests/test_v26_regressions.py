"""V26 regression tests: PDF line join, RFC datatracker filter, Ruby/Go release announcements, ACL long."""

from __future__ import annotations

from engine.rank import HybridRanker
from engine.slice import PageSlice
from engine.verify import split_sentences


def test_v26_pdf_mid_sentence_newline_joined() -> None:
    """Single PDF mid-sentence line breaks must not chop off the sentence subject."""
    sents = split_sentences("The person\nof ordinary skill in the art is deemed to read the claim term in context.")
    assert any("The person of ordinary skill in the art" in s for s in sents)


def test_v26_rfc_isolation_excludes_datatracker_stub() -> None:
    """RFC primary isolation excludes datatracker metadata pages when rfc-editor.org is present."""
    ranker = HybridRanker()
    docs = [
        {"url": "https://www.rfc-editor.org/rfc/rfc9111.html", "title": "RFC 9111: HTTP Caching", "text": "Heuristic freshness 10%"},
        {"url": "https://datatracker.ietf.org/doc/rfc9111/", "title": "RFC 9111 - HTTP Caching", "text": "Heuristic freshness 10%"},
    ]
    ranked = ranker.rank_documents("RFC 9111 heuristic freshness fraction", docs)
    assert [docs[rc.index]["url"] for rc in ranked] == ["https://www.rfc-editor.org/rfc/rfc9111.html"]


def test_v26_per_version_announcement_beats_index_and_drops_previews() -> None:
    """Direct announcement beats index; preview/dev pages dropped on official stable queries."""
    ranker = HybridRanker()
    docs = [
        {"url": "https://www.ruby-lang.org/en/downloads/releases/", "title": "Ruby Releases", "text": "Ruby 3.4.0 2024-12-25"},
        {"url": "https://www.ruby-lang.org/en/news/2024/12/25/ruby-3-4-0-released/", "title": "Ruby 3.4.0 Released", "text": "official Ruby 3.4.0 released 2024-12-25", "date": "2024-12-25"},
        {"url": "https://www.ruby-lang.org/en/news/2025/12/18/ruby-4-0-0-preview3-released/", "title": "Ruby 4.0.0-preview3", "text": "official Ruby preview"},
    ]
    ranked = ranker.rank_documents("newest Ruby 3.x initial stable series release as of January 31 2025 official announcement", docs)
    urls = [docs[rc.index]["url"] for rc in ranked]
    assert "ruby-3-4-0-released" in urls[0]
    assert all("preview3" not in u for u in urls)


def test_v26_release_note_lead_beats_deep_section_and_acl_long_beats_short() -> None:
    """Release note intro beats deep API section; acl-long.0 beats acl-short.0."""
    ranker = HybridRanker()
    slices = [
        PageSlice("s-lead", "section", "Go 1.23 Release Notes", "Go 1.23 arrives in August 2024, six months after Go 1.22.", 15, "Go 1.23", raw_order=0),
        PageSlice("s-deep", "section", "os > Process", "On Linux with pidfd support, Process functions use pidfd internally.", 15, "os", raw_order=8),
    ]
    assert slices[ranker.rank_slices("previous to newest Go first stable series release as of March 1 2025", slices, max_items=2)[0]].slice_id == "s-lead"

    docs_acl = [
        {"url": "https://aclanthology.org/2026.acl-short.0.pdf", "title": "ACL 2026 Short Front Matter", "text": "ACL main conference proceedings front matter"},
        {"url": "https://aclanthology.org/2025.acl-long.0.pdf", "title": "ACL 2025 Long Front Matter", "text": "ACL main conference proceedings front matter accepted papers"},
    ]
    r_acl = ranker.rank_documents("most recent ACL main conference proceedings front matter accepted papers", docs_acl)
    assert "acl-long.0" in docs_acl[r_acl[0].index]["url"]


def test_v26_engineering_cpu_and_memory_table_wins() -> None:
    """On engineering role queries, compact table covering both CPU and Memory beats CPU-only table."""
    ranker = HybridRanker()
    slices = [
        PageSlice("s-cpu", "table", "Table: CPU time", "Table: CPU time\n| Limit | Free | Paid |\n| --- | --- | --- |\n| CPU time | 10 ms | 5 min |", 20, "CPU time", raw_order=0),
        PageSlice("s-both", "table", "Table: Limits", "Table: Limits\n| Limit | Free | Paid |\n| --- | --- | --- |\n| CPU time | 10 ms | 5 min |\n| Memory | 128 MB | 128 MB |", 28, "Limits", raw_order=1),
    ]
    assert slices[ranker.rank_slices("Workers paid plan", slices, role="engineering", max_items=2)[0]].slice_id == "s-both"
