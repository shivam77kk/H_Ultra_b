from __future__ import annotations

from engine.rank import HybridRanker
from engine.slice import PageSlice


def test_v57_award_infobox_demoted_below_birth_lead():
    r = HybridRanker()
    slices = [
        PageSlice(
            slice_id="awards",
            kind="section",
            title="Architect",
            content="City, Region\n- Royal Gold Medal\n- AIA Gold Medal\n- Medal of Freedom\n- Pritzker Prize\n- Praemium Imperiale\n- Studio (1955–2019)",
            tokens=30,
            raw_order=0,
        ),
        PageSlice(
            slice_id="birth",
            kind="section",
            title="Architect",
            content="Sample Architect (April 26, 1917 – May 16, 2019) was a prominent modernist architect known for museum entrances.",
            tokens=22,
            raw_order=1,
        ),
    ]
    order = r.rank_slices("biography birth year of the architect who designed the pyramid", slices)
    assert slices[order[0]].slice_id == "birth"
