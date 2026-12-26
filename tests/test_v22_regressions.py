from __future__ import annotations

from engine.rank import HybridRanker
from engine.slice import PageSlice


def test_dec31_annual_report_filters_interim_0930_10q():
    rk = HybridRanker()
    docs = [
        {"url": "https://www.sec.gov/Archives/edgar/data/51143/000005114323000032/ibm-20230930.htm", "title": "IBM 2023 interim filing", "text": "IBM deferred taxes September 30 2023 6,168"},
        {"url": "https://www.sec.gov/Archives/edgar/data/51143/000005114324000012/ibm-20231231_d2.htm", "title": "IBM 2023 annual report", "text": "IBM 2023 annual report deferred taxes December 31 2023 6,656"},
    ]
    r = rk.rank_documents("IBM 2023 annual report Consolidated Balance Sheet Deferred taxes December 31 2023", docs, dedup=False)
    urls = [docs[x.index]["url"] for x in r]
    assert urls == ["https://www.sec.gov/Archives/edgar/data/51143/000005114324000012/ibm-20231231_d2.htm"]


def test_ruby_recency_pins_340_on_newest_and_330_on_prior():
    rk = HybridRanker()
    slices = [
        PageSlice(slice_id="r330", kind="table", title="Table row: Ruby 3.3.0 (Ruby releases by version number)", content="Table: Ruby releases\n| Release Version | Release Date |\n| --- | --- |\n| Ruby 3.3.0 | 2023-12-25 |", tokens=40, raw_order=0),
        PageSlice(slice_id="r340", kind="table", title="Table row: Ruby 3.4.0 (Ruby releases by version number)", content="Table: Ruby releases\n| Release Version | Release Date |\n| --- | --- |\n| Ruby 3.4.0 | 2024-12-25 |", tokens=40, raw_order=1),
        PageSlice(slice_id="r343", kind="table", title="Table row: Ruby 3.4.3 (Ruby releases by version number)", content="Table: Ruby releases\n| Release Version | Release Date |\n| --- | --- |\n| Ruby 3.4.3 | 2025-04-14 |", tokens=40, raw_order=2),
    ]
    idx_new = rk.rank_slices("newest Ruby 3.x initial stable series release as of January 31 2025 ruby-lang.org announcement", slices, max_items=3)
    assert slices[idx_new[0]].slice_id == "r340"
    idx_prev = rk.rank_slices("previous to newest Ruby 3.x initial stable series release as of January 31 2025 ruby-lang.org announcement", slices, max_items=3)
    assert slices[idx_prev[0]].slice_id == "r330"


def test_official_query_filters_draft_and_slashdot():
    rk = HybridRanker()
    docs = [
        {"url": "http://www.sqlite.org/draft/chronology.html", "title": "Draft SQLite", "text": "SQLite releases chronology"},
        {"url": "https://developers.slashdot.org/story/26/12/06/0846243/sqlite", "title": "Slashdot SQLite", "text": "SQLite official release news"},
        {"url": "https://www.sqlite.org/chronology.html", "title": "History Of SQLite Releases", "text": "SQLite official chronology"},
    ]
    r = rk.rank_documents("newest SQLite 3.x official release as of June 1 2025", docs, dedup=False)
    urls = [docs[x.index]["url"] for x in r]
    assert urls == ["https://www.sqlite.org/chronology.html"]
