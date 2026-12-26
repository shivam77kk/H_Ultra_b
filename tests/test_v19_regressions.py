from __future__ import annotations

from engine.dates import parse_query_temporal
from engine.rank import HybridRanker
from engine.slice import PageSlice


def test_prior_edition_detects_previous_to_newest_and_pins_second_series():
    qt = parse_query_temporal("previous to newest Go first stable feature series release as of March 1 2025")
    assert qt.wants_prior_edition is True
    assert qt.as_of == "2025-03-01"

    qt2 = parse_query_temporal("Django previous to latest LTS series as of December 31, 2025")
    assert qt2.wants_prior_edition is True

    rk = HybridRanker()
    slices = [
        PageSlice(slice_id="go240", kind="section", title="Release History > go1.24.0 (released 2025-02-11)", content="Go 1.24.0 is a major release of Go.", tokens=20, raw_order=0),
        PageSlice(slice_id="go230", kind="section", title="Release History > go1.23.0 (released 2024-08-13)", content="Go 1.23.0 is a major release of Go.", tokens=20, raw_order=1),
        PageSlice(slice_id="go250", kind="section", title="Release History > go1.25.0 (released 2025-08-12)", content="Go 1.25.0 is a major release of Go.", tokens=20, raw_order=2),
    ]
    idx = rk.rank_slices("previous to newest Go first stable feature series release as of March 1 2025", slices, max_items=3)
    assert slices[idx[0]].slice_id == "go230"


def test_target_fy_prefers_matching_year_balance_sheet_and_filters_index_and_siblings():
    rk = HybridRanker()
    slices = [
        PageSlice(slice_id="fn-2017", kind="table", title="Table row: Property, plant and equipment, net", content="Table: Filing\n| (Dollars in millions) | December 31, 2017 |\n| --- | --- |\n| Property, plant and equipment, net | 12,672 |", tokens=45, raw_order=0),
        PageSlice(slice_id="bs-2018", kind="table", title="Table row: Property, plant and equipment, net", content="Table: Filing\n| Item | 2018 | 2017 |\n| --- | --- | --- |\n| Property, plant and equipment, net | 12,645 | 12,672 |", tokens=50, raw_order=1),
    ]
    idx = rk.rank_slices("FY2018 Form 10-K Consolidated Balance Sheets property plant and equipment net", slices, max_items=2)
    assert slices[idx[0]].slice_id == "bs-2018"

    docs = [
        {"url": "https://developers.cloudflare.com/workers-ai/platform/limits/", "title": "Limits · Workers AI", "text": "Workers AI limits neurons", "date": "2026-12-24"},
        {"url": "https://developers.cloudflare.com/d1/platform/limits/", "title": "Limits · D1", "text": "D1 limits size", "date": "2026-12-24"},
        {"url": "https://developers.cloudflare.com/workers/platform/limits/", "title": "Limits · Workers", "text": "Cloudflare Workers paid plan limits requests", "date": None},
    ]
    r = rk.rank_documents("Cloudflare Workers paid plan", docs, role="engineering", dedup=False)
    assert "/workers/platform/limits/" in docs[r[0].index]["url"]


def test_role_slice_ranking_demotes_nav_fluff_and_boosts_real_prices_and_quotas():
    rk = HybridRanker()
    slices_f = [
        PageSlice(slice_id="nav", kind="section", title="Menu", content="- Accelerate your digital transformation\n- Why Google Cloud\n- Key benefits", tokens=20, raw_order=0),
        PageSlice(slice_id="price", kind="section", title="Pricing", content="Cloud Run charges $0.00002400 per vCPU-second and includes a free tier of 2 million requests per month.", tokens=30, raw_order=1),
    ]
    idx_f = rk.rank_slices("Google Cloud Run production review", slices_f, role="finance", max_items=2)
    assert slices_f[idx_f[0]].slice_id == "price"

    slices_e = [
        PageSlice(slice_id="nav2", kind="section", title="Menu", content="- Learn about capacity providers for Lambda Managed Instances", tokens=15, raw_order=0),
        PageSlice(slice_id="lim", kind="section", title="Quotas", content="Default concurrency limit is 1,000 concurrent executions and max payload is 6 MB with 15 minutes timeout.", tokens=25, raw_order=1),
    ]
    idx_e = rk.rank_slices("AWS Lambda launch review", slices_e, role="engineering", max_items=2)
    assert slices_e[idx_e[0]].slice_id == "lim"


def test_workers_paid_plan_word_boundary_filters_siblings():
    """'paid' contains substring 'ai' — must NOT disable /workers-ai/, /kv/, /d1/ filtering!"""
    rk = HybridRanker()
    docs = [
        {"url": "https://developers.cloudflare.com/workers-ai/platform/pricing/", "title": "Pricing · Workers AI", "text": "Cloudflare Workers paid plan pricing neurons"},
        {"url": "https://developers.cloudflare.com/kv/platform/pricing/", "title": "Pricing · KV", "text": "Cloudflare Workers paid plan kv pricing"},
        {"url": "https://developers.cloudflare.com/workers/platform/pricing/", "title": "Pricing · Workers", "text": "Cloudflare Workers paid plan pricing $5/month"},
    ]
    r = rk.rank_documents("Cloudflare Workers paid plan", docs, role="finance", dedup=True)
    urls = [docs[x.index]["url"] for x in r]
    assert urls == ["https://developers.cloudflare.com/workers/platform/pricing/"], f"Sibling leaked: {urls}"

