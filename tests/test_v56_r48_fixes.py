from __future__ import annotations

from engine.rank import HybridRanker
from engine.slice import PageSlice


def test_v56_wikipedia_disambiguation_demoted_below_specific_subject():
    r = HybridRanker()
    docs = [
        {
            "url": "https://en.wikipedia.org/wiki/Sample_Explorer",
            "title": "Sample Explorer - Wikipedia",
            "text": "- Sample Explorer (explorer) (1776–1862), Canadian explorer - Sample Explorer (football) (born 1983), player",
            "date": None,
        },
        {
            "url": "https://en.wikipedia.org/wiki/Sample_Explorer_(explorer)",
            "title": "Sample Explorer (explorer) - Wikipedia",
            "text": "Sample Explorer (20 May 1776 – 18 August 1862) was a fur trader and explorer born in New York.",
            "date": None,
        },
    ]
    ranked = r.rank_documents("explorer who gave his name to the longest river birth date", docs)
    assert docs[ranked[0].index]["url"] == "https://en.wikipedia.org/wiki/Sample_Explorer_(explorer)"


def test_v56_wikipedia_maintenance_banner_demoted_below_lead_bio():
    r = HybridRanker()
    slices = [
        PageSlice(
            slice_id="banner",
            kind="section",
            title="Sample Explorer",
            content="This article includes a list of general references but lacks sufficient corresponding inline citations. Please help improve this article by introducing more precise citations.",
            tokens=30,
            raw_order=0,
        ),
        PageSlice(
            slice_id="lead",
            kind="section",
            title="Sample Explorer",
            content="Sample Explorer (20 May 1776 – 18 August 1862) was a fur trader and explorer who mapped much of British Columbia.",
            tokens=28,
            raw_order=1,
        ),
    ]
    order = r.rank_slices("explorer who gave his name to the longest river birth date", slices)
    assert slices[order[0]].slice_id == "lead"


def test_v56b_birth_lifespan_lead_beats_marriage_date_slice():
    r = HybridRanker()
    slices = [
        PageSlice(
            slice_id="married",
            kind="section",
            title="Sample Explorer > Later life",
            content="He settled near Cornwall and married Jane Doe on June 2, 1820.",
            tokens=16,
            raw_order=4,
        ),
        PageSlice(
            slice_id="birth",
            kind="section",
            title="Sample Explorer",
            content="Sample Explorer (May 20, 1776 – August 18, 1862) was a Canadian fur trader and explorer born in New York.",
            tokens=24,
            raw_order=0,
        ),
    ]
    order = r.rank_slices("Sample Explorer explorer birth date", slices)
    assert slices[order[0]].slice_id == "birth"
