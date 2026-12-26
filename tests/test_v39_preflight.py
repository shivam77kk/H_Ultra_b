from __future__ import annotations

from engine.rank import HybridRanker
from engine.slice import PageSlice, analyze_page


def test_v39_leaf_div_slicing_and_role_security_finance_rankers() -> None:
    # Leaf <div> prose on modern cloud pages must not be silently dropped!
    html = """
    <html><body>
      <h2>Service Event Functions Pricing</h2>
      <div class="txt"><div>Event functions are billed per request and duration. The free tier includes one million requests and 400,000 GB-seconds per month.</div></div>
      <div><p>Nested wrapper ignored as leaf.</p></div>
    </body></html>
    """
    pa = analyze_page(html, "https://example.org/pricing")
    assert any("one million requests and 400,000 gb-seconds" in s.content.lower() for s in pa.slices)

    r = HybridRanker()
    # Event functions free tier beats Durable Functions monthly request charges
    s_lm = [
        PageSlice(slice_id="dur", kind="table", title="Table: Monthly Request Charges", content="2 invocations (initial + after wait) × 1,000,000 = 2,000,000", tokens=25, heading="Durable"),
        PageSlice(slice_id="evt", kind="section", title="Event Functions Pricing", content="The free tier includes one million requests and 400,000 GB-seconds per month.", tokens=25, heading="Event Functions"),
    ]
    assert s_lm[r.rank_slices("cloud functions launch review", s_lm, role="finance")[0]].slice_id == "evt"

    # VMM instance boundary beats stacked microVM/seccomp/gVisor intro
    s_cr = [
        PageSlice(slice_id="env", kind="section", title="Execution environments", content="First generation execution environment is based on gVisor; second generation uses Linux microVMs with Sandbox2 Linux namespaces and seccomp.", tokens=35, heading="Execution"),
        PageSlice(slice_id="vmm", kind="section", title="Compute security", content="Each instance is protected (sandboxed) from every other by a boundary enforced by a virtual machine monitor (VMM).", tokens=25, heading="Security"),
    ]
    assert s_cr[r.rank_slices("cloud run production review", s_cr, role="security")[0]].slice_id == "vmm"


def test_v39_official_doc_survives_phrase_hits_and_explicit_period_end_survives_unaudited() -> None:
    r = HybridRanker()
    docs_cf = [
        {"url": "https://blog-a.example.com/cost", "title": "Widget Workers paid plan cost", "text": "Widget Workers paid plan $5"},
        {"url": "https://blog-b.example.com/pricing", "title": "Widget Workers paid plan math", "text": "Widget Workers paid plan details"},
        {"url": "https://developers.example.com/workers/platform/pricing/", "title": "Pricing - Workers", "text": "Workers Paid $5/month 10 million included requests"},
    ]
    res_cf = r.rank_documents("Widget Workers paid plan", docs_cf, role="finance")
    assert docs_cf[res_cf[0].index]["url"] == "https://developers.example.com/workers/platform/pricing/"

    docs_ed = [
        {"url": "https://www.sec.gov/Archives/edgar/data/1/000000000124000006/co-20231230.htm", "title": "Q1 2024", "text": "CONDENSED CONSOLIDATED BALANCE SHEETS (Unaudited)"},
        {"url": "https://www.sec.gov/Archives/edgar/data/1/000000000123000106/co-20230930.htm", "title": "FY2023 10-K", "text": "Form 10-K unaudited footnote"},
    ]
    res_ed = r.rank_documents("Acme FY2023 Form 10-K Consolidated Balance Sheets as of September 30, 2023", docs_ed)
    assert len(res_ed) == 1 and docs_ed[res_ed[0].index]["url"].endswith("co-20230930.htm")
