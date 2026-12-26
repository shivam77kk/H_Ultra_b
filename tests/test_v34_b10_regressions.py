from __future__ import annotations

from dataclasses import dataclass

from engine.rank import HybridRanker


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


def test_v34_nobel_api_match_and_spam_mirrors_filtered():
    r = HybridRanker()
    docs = [
        {"url": "https://humansofhistory.com/person/i-m-pei", "title": "I. M. Pei", "text": "AI-assisted draft 1917"},
        {"url": "https://www.paristopten.com/glass-pyramid-at-the-louvre", "title": "Paris Top Ten", "text": "Louvre Pyramid"},
        {"url": "https://nobel-laurets.vercel.app/laureates/462", "title": "Dunant", "text": "1828"},
        {"url": "https://www.nobelprize.org/prizes/chemistry/1935/joliot-curie/facts/", "title": "Irène", "text": "Born 1897", "nobel_api_match": False},
        {"url": "https://www.nobelprize.org/prizes/chemistry/1935/joliot-fred/facts/", "title": "Frédéric", "text": "Born 1900", "nobel_api_match": True},
    ]
    ranked = r.rank_documents("Nobel chemistry synthesis male co-laureate birth", docs, dedup=True)
    urls = [docs[rc.index]["url"] for rc in ranked]
    assert urls[0].endswith("/joliot-fred/facts/")
    assert all(bad not in u for u in urls for bad in ("humansofhistory", "paristopten", "vercel.app"))


def test_v34_edgar_filename_pdf_and_s8_filtered():
    r = HybridRanker()
    q = "The Boeing Company FY2018 Form 10-K Consolidated Statements of Financial Position property plant and equipment"
    docs = [
        {"url": "https://www.sec.gov/Archives/edgar/data/12927/000000000018027767/filename1.pdf", "title": "Comment", "text": "Boeing 2018 10-K"},
        {"url": "https://www.sec.gov/Archives/edgar/data/12927/000119312518314075/d640861ds8.htm", "title": "Form S-8", "text": "Boeing 2018"},
        {"url": "https://www.sec.gov/Archives/edgar/data/12927/000001292719000010/ba-20181231.htm", "title": "Boeing 2018 10-K", "text": "Property, plant and equipment"},
    ]
    ranked = r.rank_documents(q, docs, dedup=False)
    assert [docs[rc.index]["url"] for rc in ranked] == [
        "https://www.sec.gov/Archives/edgar/data/12927/000001292719000010/ba-20181231.htm"
    ]


def test_v34_fraser_naming_beats_uses_and_dedicated_boost():
    r = HybridRanker()
    slices = [
        _FakeSlice("uses", "section", "Fraser River > Uses", "The Fraser is heavily exploited in British Columbia for pulp mills and fisheries."),
        _FakeSlice("naming", "section", "Fraser River > Naming", "The river is named after Simon Fraser, who led an expedition in 1808."),
    ]
    order = r.rank_slices("longest river located entirely within British Columbia namesake", slices, max_items=2)
    assert slices[order[0]].slice_id == "naming"

    docs_st = [
        {"url": "https://www.nps.gov/stli/learn/historyculture/history-continued.htm", "title": "History Continued", "text": "On October 28th, 1886 the Statue of Liberty was inaugurated."},
        {"url": "https://www.nps.gov/stli/", "title": "Statue Of Liberty", "text": "It was dedicated by President Grover Cleveland on October 28, 1886."},
    ]
    rs = r.rank_documents("Statue of Liberty dedication year National Park Service history", docs_st, dedup=False)
    assert docs_st[rs[0].index]["url"] == "https://www.nps.gov/stli/"
