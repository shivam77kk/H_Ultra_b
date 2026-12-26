from __future__ import annotations

import asyncio

from engine.cache import EngineCache, canonicalize_url
from engine.rank import HybridRanker
from engine.slice import PageSlice, analyze_page
from engine.verify import analyze_claim_support


def test_b9_role_doc_and_slice_fixes() -> None:
    r = HybridRanker()
    # Cloud Run finance: requests-based free tier beats instance-based even with region list
    s_cr = [
        PageSlice(slice_id="inst", kind="section", title="Services (Instance-based billing)", content="Services with instance-based billing Free tier (based on us-central1 pricing): First 240,000 vCPU-seconds free per month.", tokens=40, heading="Services (Instance-based billing)"),
        PageSlice(slice_id="req", kind="section", title="Services (Requests-based billing)", content="Services with request-based billing Free tier (based on us-central1 active pricing): First 180,000 vCPU-seconds, 360,000 GiB-seconds, First 2 million requests free per month.\n- Belgium (europe-west1)", tokens=50, heading="Services (Requests-based billing)"),
    ]
    assert s_cr[r.rank_slices("Google Cloud Run production review", s_cr, role="finance")[0]].slice_id == "req"

    # Cloudflare Workers engineering: CPU/Memory tables beat Cron Triggers
    s_cf = [
        PageSlice(slice_id="cron", kind="table", title="[Official] Table row: Cron Triggers (Wall time limits by invocation type)", content="Cron Triggers | 15 minutes | Scheduled Workers wall time", tokens=25, heading="Wall time limits by invocation type"),
        PageSlice(slice_id="cpu", kind="table", title="[Official] Table: CPU time", content="CPU time per HTTP request | 10 ms | 5 min (default: 30 seconds)", tokens=25, heading="CPU time"),
    ]
    assert s_cf[r.rank_slices("Cloudflare Workers paid plan", s_cf, role="engineering")[0]].slice_id == "cpu"

    # AWS Lambda finance: multi-dim beats Ephemeral Storage Example 1
    s_lm = [
        PageSlice(slice_id="eph", kind="section", title="Lambda Ephemeral Storage Pricing > Example 1", content="Monthly request charges: $0.20 per one million requests.", tokens=20, heading="Example 1"),
        PageSlice(slice_id="core", kind="table", title="Table: Monthly Request Charges", content="Free tier: 1 million requests and 400,000 GB-seconds per month. Price: $0.20 per 1M requests and $0.0000166667 per GB-second.", tokens=35, heading="Pricing"),
    ]
    assert s_lm[r.rank_slices("AWS Lambda launch review", s_lm, role="finance")[0]].slice_id == "core"

    # Role doc selection: /pricing beats /why-google/no-ops and /whats-new/; /services/memory-limits beats /jobs/
    cr_docs = [
        {"url": "https://cloud.google.com/why-google/no-ops", "title": "No ops", "text": "Cloud Run serverless"},
        {"url": "https://cloud.google.com/run/pricing", "title": "Cloud Run Pricing", "text": "Cloud Run production review free tier"},
    ]
    assert cr_docs[r.rank_documents("Google Cloud Run production review", cr_docs, role="finance")[0].index]["url"].endswith("/pricing")

    eng_docs = [
        {"url": "https://docs.cloud.google.com/run/docs/configuring/jobs/memory-limits", "title": "Jobs memory", "text": "Cloud Run memory limits"},
        {"url": "https://docs.cloud.google.com/run/docs/configuring/services/memory-limits", "title": "Services memory", "text": "Cloud Run memory limits"},
    ]
    assert eng_docs[r.rank_documents("Google Cloud Run production review", eng_docs, role="engineering")[0].index]["url"].endswith("/services/memory-limits")


def test_b1_b2_and_step2_cache_safety() -> None:
    # Tracking params canonicalization
    assert canonicalize_url("https://developers.cloudflare.com/workers/platform/limits?ref=foo.com") == (
        "https://developers.cloudflare.com/workers/platform/limits"
    )
    assert canonicalize_url("https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html?shortFooter=true") == (
        "https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html"
    )

    r = HybridRanker()
    # A1-12: latest same-year FY10-K beats condensed Q3 10-Q
    docs_in = [
        {"url": "https://www.sec.gov/Archives/edgar/data/50863/000005086322000038/intc-20221001.htm", "title": "Intel Q3", "text": "Consolidated Condensed Balance Sheets Unaudited"},
        {"url": "https://www.sec.gov/Archives/edgar/data/50863/000005086323000006/intc-20221231.htm", "title": "Intel FY2022 10-K", "text": "Total current assets December 31 2022"},
    ]
    assert docs_in[r.rank_documents("Intel Corporation FY2022 Form 10-K Total current assets", docs_in)[0].index]["url"].endswith("20221231.htm")

    # A2-08: CAFC erratum PDF filtered
    docs_ph = [
        {"url": "https://www.cafc.uscourts.gov/opinions-orders/03-1269e.pdf", "title": "ERRATUM", "text": "Phillips v. AWH Corp. 415 F.3d 1303"},
        {"url": "https://www.cafc.uscourts.gov/opinions-orders/03-1269.pdf", "title": "Phillips v. AWH Corp.", "text": "Phillips v. AWH Corp. 415 F.3d 1303"},
    ]
    res_ph = r.rank_documents("Phillips v. AWH Corp., 415 F.3d 1303 (Fed. Cir. 2005) majority opinion", docs_ph)
    assert len(res_ph) == 1 and docs_ph[res_ph[0].index]["url"].endswith("03-1269.pdf")

    # A2-10: verify preserves base_score against adversarial CrossEncoder
    passages = [
        ("Opinion", "The District Court found that segregation in public education has a detrimental effect, but denied relief on the ground that the schools were equal."),
        ("Opinion", "Separate educational facilities are inherently unequal. We conclude that the doctrine has no place in public education."),
    ]
    v = analyze_claim_support(
        "Brown v. Board of Education, 347 U.S. 483 (1954) majority opinion racially segregated public schools",
        passages,
        rerank_fn=lambda q, ts: [4.0, -1.0],
    )
    assert "inherently unequal" in (v.deciding_sentence or "").lower()

    # Giant HTML (>900 elements) keeps free-tier / requests-based pricing sections
    filler = "".join(f"<p>Layout spacer line {i} for documentation formatting.</p>" for i in range(950))
    pa_big = analyze_page(
        f"<html><body><h1>Service Pricing</h1>{filler}<h2>Services (Requests-based billing)</h2><p>Free tier: 2 million requests free per month.</p></body></html>",
        "https://example.org/pricing",
        query="Service production review",
    )
    assert any("2 million requests" in s.content.lower() for s in pa_big.slices)

    # Singleflight survives owner cancellation cleanly
    async def _run_sf():
        c = EngineCache()
        started = asyncio.Event()
        gate = asyncio.Event()

        async def work():
            started.set()
            await gate.wait()
            return "ok"

        t1 = asyncio.create_task(c.singleflight("k", work))
        await started.wait()
        t2 = asyncio.create_task(c.singleflight("k", work))
        await asyncio.sleep(0.02)
        t1.cancel()
        gate.set()
        assert await t2 == "ok"

    asyncio.run(_run_sf())
