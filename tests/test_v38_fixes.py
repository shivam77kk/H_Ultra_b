from __future__ import annotations

from engine.rank import HybridRanker
from engine.slice import PageSlice


def test_v38_apple_explicit_period_end_and_userinfo_filter() -> None:
    r = HybridRanker()
    # Explicit "September 30, 2023" must keep aapl-20230930.htm over Q1 FY24 aapl-20231230.htm
    docs = [
        {"url": "https://www.sec.gov/Archives/edgar/data/320193/000032019324000006/aapl-20231230.htm", "title": "Apple Q1 2024", "text": "CONDENSED CONSOLIDATED BALANCE SHEETS Unaudited"},
        {"url": "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm", "title": "Apple FY2023 10-K", "text": "Property, plant and equipment, net September 30, 2023"},
    ]
    res = r.rank_documents("Apple Inc. FY2023 Form 10-K Property, plant and equipment, net September 30, 2023", docs)
    assert len(res) == 1 and docs[res[0].index]["url"].endswith("aapl-20230930.htm")

    # Tracking userinfo@ URLs rejected
    docs_u = [
        {"url": "https://meeting-52:secret@aws.amazon.com/lambda/pricing?c=wa", "title": "Lambda", "text": "AWS Lambda pricing"},
        {"url": "https://aws.amazon.com/lambda/pricing/", "title": "Lambda Pricing", "text": "AWS Lambda pricing free tier"},
    ]
    res_u = r.rank_documents("AWS Lambda launch review", docs_u, role="finance")
    assert len(res_u) == 1 and "@" not in docs_u[res_u[0].index]["url"]


def test_v38_security_patch_gap_cmk_and_second_gen_boundary() -> None:
    r = HybridRanker()
    # Cloudflare security: "under 24 hours" patch gap ranked #0
    s_cf = [
        PageSlice(slice_id="p1", kind="section", title="V8 bugs and the patch gap (1/3)", content="Workers rely heavily on isolation provided by V8.", tokens=20, heading="V8 bugs"),
        PageSlice(slice_id="p3", kind="section", title="V8 bugs and the patch gap (3/3)", content="As a result, the Workers patch gap is now under 24 hours.", tokens=20, heading="V8 bugs"),
    ]
    assert s_cf[r.rank_slices("Cloudflare Workers paid plan", s_cf, role="security")[0]].slice_id == "p3"

    # AWS Lambda security: customer managed key ranked #0
    s_lm = [
        PageSlice(slice_id="def", kind="section", title="Env vars encryption", content="Lambda always provides server-side encryption at rest with an AWS KMS key. By default, Lambda uses an AWS managed key.", tokens=25, heading="Encryption"),
        PageSlice(slice_id="cmk", kind="section", title="Env vars encryption", content="You can optionally choose your own customer managed key to encrypt environment variables.", tokens=20, heading="Encryption"),
    ]
    assert s_lm[r.rank_slices("AWS Lambda launch review", s_lm, role="security")[0]].slice_id == "cmk"

    # Cloud Run security: two-layer hardware-backed boundary beats first-gen gVisor intro
    s_cr = [
        PageSlice(slice_id="g1", kind="section", title="Execution environments (1/2)", content="The first generation execution environment is based on the gVisor container security platform.", tokens=25, heading="Execution environments"),
        PageSlice(slice_id="g2", kind="section", title="Execution environments (2/2)", content="Both of these execution environments use two layers of sandboxing consisting of a hardware-backed layer equivalent to individual microVMs.", tokens=25, heading="Execution environments"),
    ]
    assert s_cr[r.rank_slices("Google Cloud Run production review", s_cr, role="security")[0]].slice_id == "g2"
