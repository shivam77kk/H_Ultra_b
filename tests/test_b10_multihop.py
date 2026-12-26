from __future__ import annotations

from engine.rank import HybridRanker
from engine.slice import PageSlice


def test_b10_portal_university_monument_and_redirect_alias_filters() -> None:
    r = HybridRanker()
    docs_c = [
        {"url": "https://en.wikipedia.org/wiki/Portal:Stars/Selected_biography/9", "title": "Portal:Stars", "text": "Subrahmanyan Chandrasekhar 1910"},
        {"url": "https://en.wikipedia.org/wiki/Subrahmanyan_Chandrasekhar", "title": "Subrahmanyan Chandrasekhar", "text": "Subrahmanyan Chandrasekhar (19 October 1910 – 21 August 1995) astrophysicist"},
    ]
    assert r.rank_documents("birth year of the astrophysicist Chandra X-ray Observatory is named for biography", docs_c, dedup=False)[0].index == 1

    docs_e = [
        {"url": "https://en.wikipedia.org/wiki/Gustave_Eiffel_University", "title": "Gustave Eiffel University", "text": "Faculty born 1948"},
        {"url": "https://en.wikipedia.org/w/index.php?title=Gustave_Eiffel&oldid=1348231247", "title": "Gustave Eiffel - Wikipedia", "text": "born 15 December 1832"},
        {"url": "https://en.wikipedia.org/wiki/AG_Eiffel", "title": "Gustave Eiffel - Wikipedia", "text": "Alexandre Gustave Eiffel (15 December 1832 – 27 December 1923)"},
        {"url": "https://en.wikipedia.org/wiki/Gustave_Eiffel", "title": "Gustave Eiffel - Wikipedia", "text": "Alexandre Gustave Eiffel (15 December 1832 – 27 December 1923)"},
    ]
    best = r.rank_documents("biography birth year of the engineer the Eiffel Tower is named for", docs_e, dedup=False)[0]
    assert docs_e[best.index]["url"] == "https://en.wikipedia.org/wiki/Gustave_Eiffel"


def test_b10_naming_over_uses_and_award_year_proximity() -> None:
    r = HybridRanker()
    s_fr = [
        PageSlice(slice_id="uses", kind="section", title="Fraser River > Uses", content="Hydroelectric power near a town named after a local settler.", tokens=20, heading="Uses"),
        PageSlice(slice_id="naming", kind="section", title="Fraser River > Naming", content="The river is named after Simon Fraser, who led an expedition in 1808.", tokens=25, heading="Naming"),
    ]
    assert s_fr[r.rank_slices("longest river located entirely within British Columbia namesake", s_fr)[0]].slice_id == "naming"

    s_jb = [
        PageSlice(slice_id="p3", kind="section", title="John Bardeen (3/8)", content="His Nobel Prize-winning investigations on superconductivity. The BCS theory was first advanced in 1957.", tokens=25, heading="John Bardeen"),
        PageSlice(slice_id="p1", kind="section", title="John Bardeen (1/8)", content="Co-winner of the Nobel Prize for Physics in both 1956 and 1972 for superconductivity.", tokens=25, heading="John Bardeen"),
    ]
    assert s_jb[r.rank_slices("Nobel transistor co-laureate later physics prize BCS superconductivity year", s_jb)[0]].slice_id == "p1"
