from __future__ import annotations

from engine.dates import parse_query_temporal
from engine.rank import HybridRanker


def test_v45_pep585_beats_pep484_and_filters_pythondiscord():
    ranker = HybridRanker()
    q = "Python built-in collection generics enhancement proposal runtime version future annotations"
    docs = [
        {"url": "https://peps.python.org/pep-0484/", "title": "PEP 484 – Type Hints", "text": "Type hints proposal annotations generics"},
        {"url": "https://peps.python.org/pep-0585/", "title": "PEP 585 – Type Hinting Generics In Standard Collections", "text": "Generics in standard collections runtime future annotations"},
        {"url": "https://peps.pythondiscord.com/pep-0585/", "title": "PEP 585 mirror", "text": "Generics in standard collections runtime"},
    ]
    ranked = ranker.rank_documents(q, docs, dedup=False)
    urls = [docs[r.index]["url"] for r in ranked]
    assert "pythondiscord.com" not in " ".join(urls)
    assert urls[0] == "https://peps.python.org/pep-0585/"


def test_v45_canonical_lts_docs_branch_beats_mismatched_branch():
    ranker = HybridRanker()
    q = "Framework latest LTS series as of December 31, 2025 official release notes original release date"
    docs = [
        {"url": "https://docs.example.org/en/6.0/releases/5.2/", "title": "Release 5.2 notes", "text": "5.2 LTS release notes", "date": "2025-04-02"},
        {"url": "https://docs.example.org/en/5.2/releases/5.2/", "title": "Release 5.2 notes", "text": "5.2 LTS release notes", "date": "2025-04-02"},
    ]
    ranked = ranker.rank_documents(q, docs, temporal=parse_query_temporal(q), dedup=False)
    assert docs[ranked[0].index]["url"].endswith("/en/5.2/releases/5.2/")


def test_v45_role_demotes_whats_new_and_blogs():
    ranker = HybridRanker()
    q = "Example Service launch review"
    docs = [
        {"url": "https://example.com/about/whats-new/2026/03/memory-32gb/", "title": "Example Service 32 GB", "text": "memory 32 GB launch limits"},
        {"url": "https://example.com/blogs/compute/memory-tuning/", "title": "Blog memory tuning", "text": "memory allocation limits"},
        {"url": "https://docs.example.com/service/limits.html", "title": "Service quotas and limits", "text": "Function memory allocation 128 MB to 10,240 MB"},
    ]
    ranked = ranker.rank_documents(q, docs, role="engineering", dedup=False)
    assert docs[ranked[0].index]["url"] == "https://docs.example.com/service/limits.html"


def test_v45_original_designer_beats_completion_bio():
    ranker = HybridRanker()
    q = "biography birth year of the original Harbor Bridge designer as distinct from who completed it"
    docs = [
        {
            "url": "https://en.wikipedia.org/wiki/Alex_Completer",
            "title": "Alex Completer - Wikipedia",
            "text": "Alex Completer (1843-1903) was known for contributions over 10 years to the completion of the Harbor Bridge.",
        },
        {
            "url": "https://www.britannica.com/biography/Sam-Originator",
            "title": "Sam Originator | Bridge Builder",
            "text": "Sam Originator (1806-1869) designed the Harbor Bridge original designer.",
        },
    ]
    ranked = ranker.rank_documents(q, docs, dedup=False)
    assert docs[ranked[0].index]["url"].endswith("/Sam-Originator")
