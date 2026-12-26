from __future__ import annotations

from engine.cache import EngineCache
from engine.dates import parse_query_temporal
from engine.rank import HybridRanker


def test_v44_role_priority_lock():
    cache = EngineCache()
    url = "https://example.org/pricing/"
    cache.remember_role(url, "anon", "finance", rank_idx=0)
    # Lower-ranked hit from another role must NOT clobber rank 0's role!
    cache.remember_role(url, "anon", "engineering", rank_idx=2)
    assert cache.recall_role(url, "anon") == "finance"
    # Equal or better rank (0) can update cleanly
    cache.remember_role(url, "anon", "security", rank_idx=0)
    assert cache.recall_role(url, "anon") == "security"


def test_v44_blocked_host_does_not_disable_10k_filter():
    ranker = HybridRanker()
    q = "Example Corp FY2022 Form 10-K Consolidated Balance Sheets Total current assets as of December 31, 2022"
    docs = [
        {
            "url": "https://www.sec.gov/Archives/edgar/data/12345/000001234522000038/exco-20221001.htm",
            "title": "exco-20221001.htm",
            "text": "Example Corp Consolidated Condensed Balance Sheets Total current assets 50000",
            "blocked_host": True,
        },
        {
            "url": "https://www.sec.gov/Archives/edgar/data/12345/000001234523000006/exco-20221231.htm",
            "title": "exco-20221231.htm",
            "text": "Example Corp Form 10-K Consolidated Balance Sheets Total current assets 50407",
            "blocked_host": True,
        },
        {
            "url": "https://www.sec.gov/Archives/edgar/data/12345/000001234519000007/exco-20181231.htm",
            "title": "exco-20181231.htm",
            "text": "Example Corp Form 10-K December 31, 2018",
            "blocked_host": True,
        },
    ]
    ranked = ranker.rank_documents(q, docs, temporal=parse_query_temporal(q), dedup=True)
    assert ranked
    assert docs[ranked[0].index]["url"].endswith("exco-20221231.htm")


def test_v44_regional_cn_and_2char_hl_filtered():
    ranker = HybridRanker()
    q = "Example Cloud Run production review"
    docs = [
        {"url": "https://docs.cloud.google.cn/run/docs/securing/security", "title": "Cloud Run security CN", "text": "Cloud Run security isolation"},
        {"url": "https://docs.amazonaws.cn/en_us/lambda/latest/dg/limits.html", "title": "Lambda limits CN", "text": "Cloud Run memory limits"},
        {"url": "https://docs.cloud.google.com/serverless?hl=he", "title": "Serverless HE", "text": "Cloud Run serverless pricing"},
        {"url": "https://docs.cloud.google.com/run/docs/securing/security", "title": "Cloud Run security", "text": "Cloud Run security isolation boundary VMM"},
    ]
    ranked = ranker.rank_documents(q, docs, role="security", dedup=True)
    urls = [docs[r.index]["url"] for r in ranked]
    assert urls == ["https://docs.cloud.google.com/run/docs/securing/security"]


def test_v44_alt_legal_companion_survives_gov_court_filter():
    ranker = HybridRanker()
    q = "Alpha v. Beta, 536 F.3d 853 (8th Cir. 2008) Fifth Amendment claim"
    docs = [
        {
            "url": "https://www.govinfo.gov/content/pkg/USCOURTS-ca8-07-01317/pdf/USCOURTS-ca8-07-01317-0.pdf",
            "title": "Alpha v. Beta (07-01317)",
            "text": "Official opinion caption verified Alpha v. Beta 07-01317",
            "docket_verified": True,
        },
        {
            "url": "https://www.courtlistener.com/opinion/1400508/alpha-v-beta/",
            "title": "Alpha v. Beta - CourtListener",
            "text": "Alpha v. Beta 536 F.3d 853 opinion text",
            "alt_legal_companion": True,
        },
    ]
    ranked = ranker.rank_documents(q, docs, dedup=False)
    urls = [docs[r.index]["url"] for r in ranked]
    assert len(urls) == 2
    assert urls[0].startswith("https://www.govinfo.gov/")
    assert urls[1].startswith("https://www.courtlistener.com/")


def test_v44_releaselog_beats_chronology_table():
    ranker = HybridRanker()
    q = "newest SQLite 3.x minor series initial release as of June 1 2025 official SQLite release log"
    docs = [
        {"url": "https://www.sqlite.org/chronology.html", "title": "History Of SQLite Releases", "text": "SQLite releases chronology 3.50.0 2025-05-29"},
        {
            "url": "https://www.sqlite.org/releaselog/3_50_0.html",
            "title": "SQLite Release 3.50.0 On 2025-05-29",
            "text": "SQLite version 3.50.0 released 2025-05-29 official release log",
            "date": "2025-05-29",
            "exact_release_match": True,
        },
    ]
    ranked = ranker.rank_documents(q, docs, temporal=parse_query_temporal(q), dedup=True)
    assert docs[ranked[0].index]["url"].endswith("releaselog/3_50_0.html")


def test_v44_namesake_subject_beats_bio_without_named_after():
    ranker = HybridRanker()
    q = "Harbor Spire namesake engineer history"
    docs = [
        {
            "url": "https://en.wikipedia.org/wiki/Jean_Dupont",
            "title": "Jean Dupont - Wikipedia",
            "text": "Jean Dupont (1832-1923) was a civil engineer best known for Harbor Spire.",
        },
        {
            "url": "https://en.wikipedia.org/wiki/Harbor_Spire",
            "title": "Harbor Spire - Wikipedia",
            "text": "The Harbor Spire is a landmark tower named after the engineer Jean Dupont.",
        },
    ]
    ranked = ranker.rank_documents(q, docs, dedup=False)
    assert docs[ranked[0].index]["url"].endswith("/Harbor_Spire")


def test_v44_nobel_summary_outranks_biographical_on_discovery():
    ranker = HybridRanker()
    q = "Nobel sample discovery Scottish born laureate date birth"
    docs = [
        {
            "url": "https://www.nobelprize.org/prizes/medicine/1945/alpha/facts/",
            "title": "Dr Alpha — Nobel Prize 1945",
            "text": "Nobel Prize 1945 Born: 1881, Lochfield, Scotland",
            "nobel_api_match": True,
        },
        {
            "url": "https://www.nobelprize.org/prizes/medicine/1945/alpha/biographical/",
            "title": "Dr Alpha — Biographical",
            "text": "Born 1881, Lochfield, Scotland biographical",
            "nobel_api_match": True,
        },
        {
            "url": "https://www.nobelprize.org/prizes/medicine/1945/summary/",
            "title": "Nobel Prize in Medicine 1945 — Summary",
            "text": "Shared prize summary: Dr Alpha, Dr Beta, Dr Gamma",
            "nobel_summary_companion": True,
        },
    ]
    ranked = ranker.rank_documents(q, docs, dedup=False)
    urls = [docs[r.index]["url"] for r in ranked]
    assert urls[0].endswith("/alpha/facts/")
    assert urls[1].endswith("/1945/summary/")

