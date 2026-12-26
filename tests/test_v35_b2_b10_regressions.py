from __future__ import annotations

from dataclasses import dataclass

from engine.rank import HybridRanker
from engine.verify import analyze_claim_support


@dataclass
class _FakeSlice:
    slice_id: str
    kind: str
    title: str
    content: str
    tokens: int = 80
    heading: str = ""
    provenance: str = "official"
    date: str | None = None
    raw_order: int = 0
    spoofed_ugc: bool = False
    is_accepted_answer: bool = False


def test_v35_portal_university_and_monument_demoted_on_bio():
    r = HybridRanker()
    docs_c = [
        {"url": "https://en.wikipedia.org/wiki/Portal:Stars/Selected_biography/9", "title": "Portal:Stars", "text": "Subrahmanyan Chandrasekhar 1910"},
        {"url": "https://en.wikipedia.org/wiki/Subrahmanyan_Chandrasekhar", "title": "Subrahmanyan Chandrasekhar", "text": "Subrahmanyan Chandrasekhar (19 October 1910 – 21 August 1995) astrophysicist"},
    ]
    assert r.rank_documents("birth year of the astrophysicist Chandra X-ray Observatory is named for biography", docs_c, dedup=False)[0].index == 1

    docs_e = [
        {"url": "https://en.wikipedia.org/wiki/Gustave_Eiffel_University", "title": "Gustave Eiffel University", "text": "Faculty born 1948"},
        {"url": "https://en.wikipedia.org/wiki/Gustave_Eiffel", "title": "Gustave Eiffel", "text": "Alexandre Gustave Eiffel (15 December 1832 – 27 December 1923)"},
    ]
    assert r.rank_documents("biography birth year of the engineer the Eiffel Tower is named for", docs_e, dedup=False)[0].index == 1

    docs_p = [
        {"url": "https://en.wikipedia.org/wiki/Louvre_Pyramid", "title": "Louvre Pyramid", "text": "Designed by I. M. Pei"},
        {"url": "https://en.wikipedia.org/wiki/I._M._Pei", "title": "I. M. Pei", "text": "Ieoh Ming Pei (April 26, 1917 – May 16, 2019)"},
    ]
    assert r.rank_documents("biography birth year of the architect who designed the Louvre Pyramid", docs_p, dedup=False)[0].index == 1


def test_v35_prize_year_slice_prefers_explicit_year_and_brown_rerank_keeps_holding():
    r = HybridRanker()
    slices = [
        _FakeSlice("no_yr", "section", "Superconductivity", "In the early 1950s Bardeen resumed research on superconductivity."),
        _FakeSlice("yr", "section", "John Bardeen", "John Bardeen was co-winner of the Nobel Prize for Physics in both 1956 and 1972."),
    ]
    order = r.rank_slices("Nobel transistor co-laureate later physics prize BCS superconductivity year", slices, max_items=2)
    assert slices[order[0]].slice_id == "yr"

    def _biased_ce(q: str, texts: list[str]) -> list[float]:
        # Even if a cross-encoder prefers the longer question-presented sentence, strong holding must win!
        return [5.0 if "segregation of white" in t.lower() else 1.0 for t in texts]

    v = analyze_claim_support(
        "Brown v. Board of Education, 347 U.S. 483 (1954) majority opinion racially segregated public school facilities holding",
        [
            ("Majority", "Segregation of white and Negro children in the public schools of a State solely on the basis of race denies equal protection of the laws."),
            ("Majority", "Separate educational facilities are inherently unequal."),
        ],
        rerank_fn=_biased_ce,
    )
    assert "inherently unequal" in v.deciding_sentence.lower()
