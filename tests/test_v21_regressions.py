from __future__ import annotations

from engine.clean import fast_strip_boilerplate
from engine.verify import classify_sentence_role
from engine.rank import HybridRanker
from engine.slice import PageSlice


def test_clean_preserves_rfc_note_aside_and_strips_sidebar_aside():
    html = """<html><body>
    <aside class="sidebar"><p>Related ads and links</p></aside>
    <article>
      <p>A typical setting of this fraction might be 10%.</p>
      <aside class="note"><p>Note: A previous version (Section 13.9 of RFC2616) prohibited caches from calculating heuristic freshness for URIs with query components.</p></aside>
    </article>
    </body></html>"""
    out = fast_strip_boilerplate(html)
    assert "Related ads and links" not in out
    assert "RFC2616" in out and "prohibited caches" in out


def test_verify_marks_central_argument_was_as_argument():
    sr = classify_sentence_role("Although he raised issues on appeal, the central argument was that separate schools were inherently unequal.")
    assert sr.role == "argument"


def test_finance_role_prefers_workers_pricing_table_over_billing_footnote():
    rk = HybridRanker()
    slices = [
        PageSlice(slice_id="fn", kind="section", title="Note", content="Cloudflare will not bill step and storage usage before the changelog date.", tokens=15, raw_order=0),
        PageSlice(slice_id="fn2", kind="section", title="Note 5", content="5 Duration billing charges for the 128 MB memory allocated.", tokens=15, raw_order=1),
        PageSlice(slice_id="tbl", kind="table", title="Table: Workers", content="Table: Workers\n| Item | Free | Paid ($5/month) | Requests |\n| --- | --- | --- | --- |\n| Workers | 100k/day | 10 million/month | +$0.30/M |", tokens=45, raw_order=2),
    ]
    idx = rk.rank_slices("Cloudflare Workers paid plan", slices, role="finance", max_items=3)
    assert slices[idx[0]].slice_id == "tbl"


def test_rank_docs_prefers_releases_over_branches_and_demotes_census_2021():
    rk = HybridRanker()
    docs_c = [
        {"url": "https://www.stats.gov.nl.ca/census2021/POP_2021.pdf", "title": "2021 Census Population", "text": "2021 census Saskatchewan population"},
        {"url": "https://en.wikipedia.org/wiki/2016_Canadian_census", "title": "2016 Canadian census", "text": "2016 Canadian census Saskatchewan population change"},
    ]
    r_c = rk.rank_documents("2016 Canadian census population Saskatchewan", docs_c, dedup=False)
    assert "2016_Canadian_census" in docs_c[r_c[0].index]["url"]

    docs_r = [
        {"url": "https://www.ruby-lang.org/en/downloads/branches/", "title": "Branches", "text": "Ruby 3.3 3.4 lifecycle"},
        {"url": "https://www.ruby-lang.org/en/downloads/releases/", "title": "Releases", "text": "Ruby 3.4.0 3.3.0 releases"},
    ]
    r_r = rk.rank_documents("newest Ruby 3.x initial stable series release as of January 31 2025", docs_r, dedup=False)
    assert "/downloads/releases/" in docs_r[r_r[0].index]["url"]
