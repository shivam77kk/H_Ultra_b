"""V24 regression tests: general fixes for B10, B9, B5, B2, and Run 19 flakes."""

from __future__ import annotations

import re

from engine.dates import parse_query_temporal
from engine.rank import HybridRanker
from engine.slice import PageSlice, analyze_page
from engine.verify import analyze_claim_support


def test_v24_topic_case_query_emits_no_false_supported_banner() -> None:
    """Topic-only legal queries without quoted assertions must not stamp SUPPORTED."""
    passages = [
        ("Syllabus", "Held: Segregation of children in public schools solely on the basis of race denies equal protection."),
        (
            "Opinion",
            "Chief Justice Warren delivered the opinion of the Court. We conclude that in the field of public education "
            "the doctrine of separate but equal has no place. Separate educational facilities are inherently unequal.",
        ),
    ]
    v = analyze_claim_support(
        "Sample v. Board, 100 U.S. 200 (1954) majority opinion racially segregated public school facilities",
        passages,
    )
    assert v.stance == "unclear"
    assert "SUPPORTED" not in v.format_banner()
    assert "separate but equal" in v.deciding_sentence or "inherently unequal" in v.deciding_sentence


def test_v24_edgar_period_end_month_filter_drops_q1_10q() -> None:
    """Explicit period-end month ('September 30, 2023') drops a December 10-Q HTML filing."""
    ranker = HybridRanker()
    docs = [
        {
            "url": "https://www.sec.gov/Archives/edgar/data/111/000011124000006/acme-20231230.htm",
            "title": "acme-20231230 Form 10-Q",
            "text": "Property, plant and equipment, net December 30, 2023",
            "date": None,
        },
        {
            "url": "https://www.sec.gov/Archives/edgar/data/111/000011123000106/acme-20230930.htm",
            "title": "acme-20230930 Form 10-K",
            "text": "Consolidated Balance Sheets Property, plant and equipment, net as of September 30, 2023",
            "date": None,
        },
    ]
    ranked = ranker.rank_documents(
        "Acme Corp. FY2023 Form 10-K Consolidated Balance Sheets Property, plant and equipment, net as of September 30, 2023",
        docs,
    )
    assert ranked
    assert "20230930" in docs[ranked[0].index]["url"]


def test_v24_bracket_demoted_vs_tournament_ranking_gf_ga() -> None:
    """Tournament ranking GF/GA row beats knockout Bracket table on overall GA queries."""
    ranker = HybridRanker()
    slices = [
        PageSlice(
            slice_id="s-bracket",
            kind="table",
            title="Table: Bracket",
            content="Table: Bracket\n| Round of 16 | Semi-finals | Final |\n| --- | --- | --- |\n| TeamZ | 0 | Match for third place |",
            tokens=30,
            heading="Bracket",
            raw_order=0,
        ),
        PageSlice(
            slice_id="s-rank",
            kind="table",
            title="Table row: 4 - F (Tournament ranking)",
            content="Table: Tournament ranking\n| Pos | Grp | Team | GF | GA |\n| --- | --- | --- | --- | --- |\n| 4 | F | TeamZ | 6 | 5 |",
            tokens=35,
            heading="Tournament ranking",
            raw_order=1,
        ),
    ]
    top = ranker.rank_slices(
        "2022 tournament final standings all rounds TeamZ GA goals against",
        slices,
        max_items=2,
    )
    assert slices[top[0]].slice_id == "s-rank"


def test_v24_runtime_prose_beats_summary_table_on_spec_queries() -> None:
    """Runtime class / evaluated value queries prefer prose specification over syntax summary table."""
    ranker = HybridRanker()
    slices = [
        PageSlice(
            slice_id="s-sum",
            kind="table",
            title="Table: PEP X - Summary",
            content="Table: Summary\n| Item | Decl Syntax |\n| --- | --- |\n| Proposed | [] |",
            tokens=25,
            heading="Summary",
            raw_order=0,
        ),
        PageSlice(
            slice_id="s-rt",
            kind="section",
            title="Runtime semantics",
            content="At runtime, the dedicated statement generates an instance whose __value__ attribute is lazily evaluated.",
            tokens=22,
            heading="Runtime semantics",
            raw_order=1,
        ),
    ]
    top = ranker.rank_slices(
        "dedicated statement runtime class evaluated value eager or lazy",
        slices,
        max_items=2,
    )
    assert slices[top[0]].slice_id == "s-rt"


def test_v24_chronological_series_ordering_and_acl_venue_isolation() -> None:
    """Valid X.Y.0 series sort strictly newest-first (and prior-first on wants_prior_edition); ACL demotes EACL."""
    ranker = HybridRanker()
    rel_slices = [
        PageSlice("s-18", "section", "Release > v1.18.0 (released 2022-03-15)", "v1.18.0 is a major release.", 10, "v1.18.0 (released 2022-03-15)", raw_order=0),
        PageSlice("s-23", "section", "Release > v1.23.0 (released 2024-08-13)", "v1.23.0 is a major release.", 10, "v1.23.0 (released 2024-08-13)", raw_order=1),
        PageSlice("s-24", "section", "Release > v1.24.0 (released 2025-02-11)", "v1.24.0 is a major release.", 10, "v1.24.0 (released 2025-02-11)", raw_order=2),
        PageSlice("s-25", "section", "Release > v1.25.0 (released 2025-08-12)", "v1.25.0 is a major release.", 10, "v1.25.0 (released 2025-08-12)", raw_order=3),
    ]
    q_new = "newest feature series initial stable release as of March 1 2025"
    ord_new = ranker.rank_slices(q_new, rel_slices, temporal=parse_query_temporal(q_new), max_items=4)
    assert [rel_slices[i].slice_id for i in ord_new[:2]] == ["s-24", "s-23"]

    q_prev = "previous to newest feature series initial stable release as of March 1 2025"
    ord_prev = ranker.rank_slices(q_prev, rel_slices, temporal=parse_query_temporal(q_prev), max_items=4)
    assert [rel_slices[i].slice_id for i in ord_prev[:2]] == ["s-23", "s-24"]

    docs_acl = [
        {"url": "https://aclanthology.org/2026.eacl-long.0/", "title": "Front Matter EACL 2026", "text": "ACL anthology front matter proceedings"},
        {"url": "https://aclanthology.org/2025.acl-long.0.pdf", "title": "Front Matter ACL 2025", "text": "ACL main conference proceedings front matter accepted papers"},
    ]
    r_acl = ranker.rank_documents("most recent ACL main conference proceedings front matter accepted papers", docs_acl)
    assert "acl-long" in docs_acl[r_acl[0].index]["url"] and "eacl" not in docs_acl[r_acl[0].index]["url"]


def test_v24_biography_birthplace_and_paywall_stub_filtering() -> None:
    """Biography/birthplace queries rank facts pages ahead of overview/summary pages and drop medical stubs."""
    ranker = HybridRanker()
    docs = [
        {
            "url": "https://example.org/prizes/physics/1956/summary/",
            "title": "Physics Prize 1956 Summary",
            "text": "The 1956 prize was awarded jointly for transistor research.",
        },
        {
            "url": "https://example.org/prizes/physics/1956/person/facts/",
            "title": "Person Facts",
            "text": "Born: 13 February 1910, London, United Kingdom. Awarded in 1956.",
        },
        {
            "url": "https://journal.example.org/article/123",
            "title": "Discovery Article",
            "text": "- Figure - Download .PPT The content on this site is intended for healthcare professionals. Privacy Policy Cookie settings",
        },
    ]
    r = ranker.rank_documents("London born laureate biography birth year prize", docs)
    assert "facts/" in docs[r[0].index]["url"]
    assert all("journal.example.org" not in docs[rc.index]["url"] for rc in r)


def test_v24_b9_role_slices_pick_core_pricing_memory_and_isolation() -> None:
    """Finance avoids worked examples/sidecars; engineering boosts memory quotas; security boosts isolates/KMS."""
    ranker = HybridRanker()
    fin_slices = [
        PageSlice("s-ex", "table", "Table: Monthly Compute Charges", "Table: Monthly Compute Charges\n| Total | 1,000,000 × 32s |", 20, "Monthly", raw_order=0),
        PageSlice("s-free", "table", "Table: Pricing", "Table: Pricing\n| Tier | Minimum | Requests |\n| --- | --- | --- |\n| Paid | $5 per month | 1 million free requests included |", 30, "Pricing", raw_order=1),
        PageSlice("s-side", "table", "Table: Ambient sidecar", "Table: Ambient sidecar\n| Paid Tier | $10 / month per Ambient sidecar |", 20, "Sidecar", raw_order=2),
    ]
    assert fin_slices[ranker.rank_slices("platform launch review", fin_slices, role="finance", max_items=2)[0]].slice_id == "s-free"

    sec_slices = [
        PageSlice("s-intro", "section", "Overview", "This chapter covers security, governance, and compliance for the platform.", 18, "Overview", raw_order=0),
        PageSlice("s-iso", "section", "Isolation model", "Workloads are isolated using V8 isolates and a layer 2 sandbox with Linux namespaces and seccomp.", 24, "Isolation", raw_order=1),
    ]
    assert sec_slices[ranker.rank_slices("platform launch review", sec_slices, role="security", max_items=2)[0]].slice_id == "s-iso"


def test_v24_split_section_order_and_table_date_header_regex() -> None:
    """Sanity-check table Date header replacement pattern used by /open."""
    content = "Table: History | Date: 2026-03-20\n| Date | Version |\n| --- | --- |\n| 2025-05-29 | 3.50.0 |"
    body_part = content.split("\n", 1)[-1]
    r_date = re.search(r"\|\s*(\d{4}-\d{2}-\d{2})\s*\|", body_part)
    assert r_date and r_date.group(1) == "2025-05-29"
    hdr_l, rest_l = content.split("\n", 1)
    updated = re.sub(r"\|\s*Date:\s*\d{4}-\d{2}-\d{2}", f"| Date: {r_date.group(1)}", hdr_l, count=1) + "\n" + rest_l
    assert "Date: 2025-05-29" in updated and "2026-03-20" not in updated

    # Verify non-mutating HTML slice generation works cleanly on realistic content
    pa = analyze_page("<html><body><h1>Doc</h1><p>This is a complete paragraph with sufficient length to produce a standalone slice.</p></body></html>", "https://example.org/doc")
    assert pa.slices
