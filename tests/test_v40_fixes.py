from __future__ import annotations

from engine.rank import HybridRanker
from engine.slice import PageSlice


def test_v40_role_docs_beat_vendor_blogs_and_third_party_blogs() -> None:
    r = HybridRanker()
    docs = [
        {
            "url": "https://aws.amazon.com/blogs/aws/service-turns-ten/",
            "title": "Service launch review turns ten",
            "text": "Service launch review blog post history",
        },
        {
            "url": "https://docs.aws.amazon.com/service/latest/dg/limits.html",
            "title": "Service quotas",
            "text": "Function memory allocation 128 MB to 10,240 MB",
        },
    ]
    ranked = r.rank_documents("Service launch review", docs, role="engineering")
    assert docs[ranked[0].index]["url"].startswith("https://docs.aws.amazon.com/")


def test_v40_edgar_comment_letter_and_toc_page_demoted() -> None:
    r = HybridRanker()
    docs = [
        {
            "url": "https://www.sec.gov/Archives/edgar/data/12927/000000000018027767/filename1.pdf",
            "title": "CO 10-K Letter.pdf",
            "text": "FY2018 Form 10-K correspondence comment letter",
        },
        {
            "url": "https://www.sec.gov/Archives/edgar/data/12927/000001292719000010/a201812dec3110k.htm",
            "title": "FORM 10-K",
            "text": "Consolidated Statements of Financial Position Property plant and equipment",
        },
    ]
    ranked = r.rank_documents("Acme FY2018 Form 10-K Consolidated Statements of Financial Position", docs)
    assert docs[ranked[0].index]["url"].endswith("a201812dec3110k.htm")

    slices = [
        PageSlice(
            slice_id="toc",
            kind="table",
            title="Table row: Consolidated Statements of Financial Position",
            content="| Col 1 | Page |\n| --- | --- |\n| Consolidated Statements of Financial Position | 50 |",
            tokens=25,
            heading="TOC",
        ),
        PageSlice(
            slice_id="ppe",
            kind="table",
            title="Table row: Property, plant and equipment, net",
            content="| Item | 2018 | 2017 |\n| --- | --- | --- |\n| Property, plant and equipment, net | 12,645 | 12,672 |",
            tokens=28,
            heading="Balance Sheet",
        ),
    ]
    order = r.rank_slices("Acme FY2018 Form 10-K Consolidated Statements of Financial Position net property plant and equipment", slices)
    assert slices[order[0]].slice_id == "ppe"


def test_v40_bio_lead_beats_later_life_and_edition_before_acl() -> None:
    r = HybridRanker()
    slices = [
        PageSlice(
            slice_id="later",
            kind="section",
            title="Person > Later life",
            content="He settled near town and married in 1820.",
            tokens=15,
            heading="Later life",
            raw_order=8,
        ),
        PageSlice(
            slice_id="lead",
            kind="table",
            title="Person infobox",
            content="| Born | 20 May 1776 |\n| Died | 18 August 1862 |",
            tokens=18,
            heading="Lead",
            raw_order=1,
        ),
    ]
    order = r.rank_slices("explorer birth year biography", slices)
    assert slices[order[0]].slice_id == "lead"

    docs_acl = [
        {"url": "https://aclanthology.org/2026.acl-long.0.pdf", "title": "Front Matter 2026", "text": "ACL 2026 accepted papers"},
        {"url": "https://aclanthology.org/2025.acl-long.0.pdf", "title": "Front Matter 2025", "text": "ACL 2025 accepted papers"},
        {"url": "https://aclanthology.org/2023.acl-long.0.pdf", "title": "Front Matter 2023", "text": "ACL 2023 accepted papers"},
    ]
    ranked = r.rank_documents("ACL main conference proceedings front matter of the edition before", docs_acl)
    assert docs_acl[ranked[0].index]["url"].endswith("2025.acl-long.0.pdf")


def test_v40_wikipedia_ag_and_npplan_filtered_for_namesake() -> None:
    r = HybridRanker()
    docs = [
        {"url": "https://en.wikipedia.org/wiki/AG_Example", "title": "AG Example", "text": "born 1832 engineer"},
        {"url": "https://www.npplan.com/biography/", "title": "Bio", "text": "born 1832 engineer"},
        {"url": "https://en.wikipedia.org/wiki/Jane_Example", "title": "Jane Example", "text": "Jane Example (1832–1923) was a civil engineer."},
    ]
    ranked = r.rank_documents("namesake engineer birth year biography", docs)
    assert docs[ranked[0].index]["url"].endswith("/Jane_Example")
