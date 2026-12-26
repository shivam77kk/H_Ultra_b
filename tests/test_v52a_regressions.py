from __future__ import annotations

from engine.rank import HybridRanker
from engine.slice import PageSlice


def test_v52a_proceedings_accepted_count_beats_acknowledgements():
    ranker = HybridRanker()
    slices = [
        PageSlice(
            slice_id="s-thanks",
            kind="section",
            title="Proceedings (3/100)",
            content="I want to express my deepest thanks to our Program Chairs who have overseen the reviewing and selection process.",
            tokens=22,
            heading="Preface",
            provenance="official",
            date=None,
            raw_order=2,
        ),
        PageSlice(
            slice_id="s-acc",
            kind="section",
            title="Proceedings (4/100)",
            content="Among these, 29 papers were accepted to the main conference and a further 27 to the Findings.",
            tokens=22,
            heading="Preface",
            provenance="official",
            date=None,
            raw_order=3,
        ),
    ]
    order = ranker.rank_slices(
        "most recent proceedings front matter: papers accepted to the main conference",
        slices,
    )
    assert slices[order[0]].slice_id == "s-acc"


def test_v52a_cms_sibling_demoted_below_primary_lts_docs():
    ranker = HybridRanker()
    docs = [
        {
            "url": "https://docs.alpha-cms.org/en/latest/",
            "title": "Unsupported LTS versions - alpha CMS",
            "text": "Alpha 4.2 end of long-term support March 2026 release notes.",
            "date": None,
        },
        {
            "url": "https://docs.alphaproject.com/en/4.2/releases/4.2/",
            "title": "Alpha 4.2 release notes",
            "text": "Alpha 4.2 LTS release notes original release date.",
            "date": "2023-04-03",
        },
    ]
    ranked = ranker.rank_documents(
        "Alpha previous to latest LTS series as of December 31, 2025 official release notes",
        docs,
        role=None,
        dedup=False,
    )
    assert "alphaproject.com" in docs[ranked[0].index]["url"]
