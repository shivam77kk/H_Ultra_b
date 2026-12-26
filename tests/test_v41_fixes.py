from __future__ import annotations

from engine.rank import HybridRanker
from engine.safety import sanitize_html
from engine.slice import PageSlice


def test_v41_sec_exhibit_and_readthedocs_demoted() -> None:
    r = HybridRanker()
    docs_sec = [
        {
            "url": "https://www.sec.gov/Archives/edgar/data/764478/000076447819000009/bby-2019ex231.htm",
            "title": "Exhibit 23.1",
            "text": "FY2019 Form 10-K consent of independent registered public accounting firm",
        },
        {
            "url": "https://www.sec.gov/Archives/edgar/data/764478/000076447819000009/bby-2019x10k.htm",
            "title": "Form 10-K",
            "text": "Consolidated Balance Sheets Merchandise inventories Total current assets",
        },
    ]
    res_sec = r.rank_documents("Acme FY2019 Form 10-K Consolidated Balance Sheets", docs_sec)
    assert docs_sec[res_sec[0].index]["url"].endswith("bby-2019x10k.htm")

    docs_lts = [
        {
            "url": "https://framework.readthedocs.io/en/latest/releases/5.2/",
            "title": "Release 5.2 notes",
            "text": "LTS release notes 5.2",
        },
        {
            "url": "https://docs.djangoproject.com/en/5.2/releases/5.2/",
            "title": "Release 5.2 notes",
            "text": "Django 5.2 LTS release notes",
        },
    ]
    res_lts = r.rank_documents("Django latest LTS series official release notes", docs_lts)
    assert "docs.djangoproject.com" in docs_lts[res_lts[0].index]["url"]


def test_v41_base_pricing_and_default_cpu_beat_example_one() -> None:
    r = HybridRanker()
    fin_slices = [
        PageSlice(
            slice_id="ex1",
            kind="table",
            title="Table: Example 1",
            content="| Item | Monthly Costs |\n| --- | --- |\n| Subscription | $5.00 |\n| Requests | $1.50 |",
            tokens=30,
            heading="Example 1",
        ),
        PageSlice(
            slice_id="base",
            kind="section",
            title="Workers Paid plan",
            content="The Workers Paid plan includes Workers usage for a minimum charge of $5 USD per month with 10 million requests included.",
            tokens=28,
            heading="Pricing",
        ),
    ]
    assert fin_slices[r.rank_slices("Workers paid plan", fin_slices, role="finance")[0]].slice_id == "base"

    eng_slices = [
        PageSlice(
            slice_id="short",
            kind="table",
            title="Table: Account plan limits",
            content="| Feature | Free | Paid |\n| --- | --- | --- |\n| CPU time | 10 ms | 5 min |",
            tokens=25,
            heading="Limits",
        ),
        PageSlice(
            slice_id="full",
            kind="table",
            title="Table: Limits",
            content="| Limit | Free | Paid |\n| --- | --- | --- |\n| CPU time per HTTP request | 10 ms | 5 min (default: 30 seconds) |",
            tokens=32,
            heading="CPU time",
        ),
    ]
    assert eng_slices[r.rank_slices("Workers paid plan", eng_slices, role="engineering")[0]].slice_id == "full"


def test_v41_data_exfiltration_risk_not_flagged_as_injection() -> None:
    html = """
    <html><body><main>
      <h1>Security overview</h1>
      <p>Services can join a VPC Service Controls perimeter to gate access and mitigate data exfiltration risk.</p>
    </main></body></html>
    """
    rep = sanitize_html(html)
    assert not any(w.code == "injection" for w in rep.warnings)
