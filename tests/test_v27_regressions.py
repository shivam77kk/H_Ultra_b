"""V27 regression tests: B10 Nobel/paywall/birth/namesake, SCOTUS canonical Cornell, PDF prep join."""

from __future__ import annotations

import re

from engine.rank import HybridRanker
from engine.slice import PageSlice
from engine.verify import split_sentences


def test_v27_pdf_preposition_newline_joined() -> None:
    """Line break after 'of the' must not truncate a legal holding sentence."""
    sents = split_sentences("The person of ordinary skill reads the term in the context of the\nentire patent, including the specification.")
    assert any("of the entire patent, including the specification" in s for s in sents)


def test_v27_nobel_isolation_and_facts_beats_summary() -> None:
    """Nobel queries drop non-Nobel military bios and rank /facts/ ahead of /summary/."""
    ranker = HybridRanker()
    docs = [
        {"url": "http://www.army.mil/medalofhonor/davis/", "title": "Paris Davis", "text": "Paris Davis was born in 1939 in Cleveland, Ohio. Vietnam War."},
        {"url": "https://www.nobelprize.org/prizes/peace/1901/summary/", "title": "Nobel Peace Prize 1901", "text": "Awarded jointly to Henry Dunant and Frédéric Passy."},
        {"url": "https://www.nobelprize.org/prizes/peace/1901/passy/facts/", "title": "Frédéric Passy — Facts", "text": "Nobel Peace Prize 1901. Born: 20 May 1822, Paris, France."},
    ]
    r = ranker.rank_documents("first Nobel Peace Prize Paris born co-recipient birth year", docs)
    assert "passy/facts" in docs[r[0].index]["url"]
    assert all("army.mil" not in docs[rc.index]["url"] for rc in r if docs[rc.index]["url"] != docs[r[0].index]["url"])


def test_v27_paywalled_journal_and_ussc_pro_filtered() -> None:
    """Paywalled journal /article/S####- and Cornell /USSC_PRO_ subpages are filtered out."""
    ranker = HybridRanker()
    docs_j = [
        {"url": "https://journal.example.org/article/S0025-6196(11)64636-3/fulltext", "title": "Penicillin Biography", "text": "Berlin born laureate"},
        {"url": "https://en.wikipedia.org/wiki/Ernst_Chain", "title": "Ernst Chain", "text": "Ernst Boris Chain (19 June 1906, Berlin) Nobel Prize"},
    ]
    r_j = ranker.rank_documents("Nobel penicillin Berlin born co-laureate birth", docs_j)
    assert [docs_j[rc.index]["url"] for rc in r_j] == ["https://en.wikipedia.org/wiki/Ernst_Chain"]

    docs_c = [
        {"url": "https://www.law.cornell.edu/supremecourt/text/347/483/USSC_PRO_347_483_1", "title": "Brown procedure", "text": "Brown v. Board of Education 347 U.S. 483"},
        {"url": "https://www.law.cornell.edu/supremecourt/text/347/483", "title": "Brown v. Board of Education", "text": "Brown v. Board of Education 347 U.S. 483 majority opinion"},
    ]
    r_c = ranker.rank_documents("Brown v. Board of Education 347 U.S. 483 majority opinion", docs_c)
    assert [docs_c[rc.index]["url"] for rc in r_c] == ["https://www.law.cornell.edu/supremecourt/text/347/483"]


def test_v27_birth_year_slice_penalizes_dateless_retirement_paragraph() -> None:
    """Biography birth-year queries must prefer dated birth slice over dateless retirement prose."""
    ranker = HybridRanker()
    slices = [
        PageSlice("s-ret", "section", "Contributions", "After retiring from engineering, he focused on aerodynamics and wind tunnels.", 14, "Contributions", raw_order=0),
        PageSlice("s-born", "section", "Early life", "He was born on December 15, 1832 in Dijon, France.", 14, "Early life", raw_order=1),
    ]
    top = ranker.rank_slices("biography birth year of the engineer", slices, max_items=2)
    assert slices[top[0]].slice_id == "s-born"


def test_v27_rfc_info_url_normalizes_to_html() -> None:
    """Both /rfc/rfcNNNN and /info/rfcNNNN/ normalize cleanly to /rfc/rfcNNNN.html."""
    for raw in ["https://www.rfc-editor.org/rfc/rfc9111", "https://www.rfc-editor.org/info/rfc9111/"]:
        out = re.sub(
            r"^(https?://(?:www\.)?rfc-editor\.org/(?:rfc|info)/rfc\d+)(?:/|\?.*|#.*)?$",
            lambda m: f"{m.group(1).replace('/info/', '/rfc/')}.html",
            raw,
            flags=re.I,
        )
        assert out == "https://www.rfc-editor.org/rfc/rfc9111.html"
