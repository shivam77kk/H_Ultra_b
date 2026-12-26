from __future__ import annotations

from engine.rank import HybridRanker


def test_v49_blog_demoted_below_primary_edu_and_wiki():
    ranker = HybridRanker()
    docs = [
        {
            "url": "https://www.worldbook.com/blog/This-Week-in-History-Alpha-College-founded-1636",
            "title": "Alpha College founded 1636 history blog",
            "text": "Alpha College year founded history 1636.",
            "date": "2015-11-02",
        },
        {
            "url": "https://en.wikipedia.org/wiki/Alpha_College",
            "title": "Alpha College - Wikipedia",
            "text": "Alpha College was founded in 1636.",
            "date": None,
        },
        {
            "url": "https://www.alpha.edu/about/history/",
            "title": "History | Alpha College",
            "text": "Alpha College year founded history 1636.",
            "date": None,
        },
    ]
    ranked = ranker.rank_documents("Alpha College year founded history", docs, role=None, dedup=False)
    urls = [docs[r.index]["url"] for r in ranked]
    assert urls[-1].startswith("https://www.worldbook.com/blog/")


def test_v49_rival_river_demoted_below_confirmed_namesake_article():
    ranker = HybridRanker()
    docs = [
        {
            "url": "https://example.org/encyclopedia/pine-river",
            "title": "Pine River",
            "text": "The Pine River is the longest river entirely within the province and is named after John Pine.",
            "date": None,
        },
        {
            "url": "https://en.wikipedia.org/wiki/Other_River",
            "title": "Other River - Wikipedia",
            "text": "The Other River flows through two countries and is a major river in the province region.",
            "date": None,
        },
        {
            "url": "https://en.wikipedia.org/wiki/Pine_River",
            "title": "Pine River - Wikipedia",
            "text": "The Pine River is the longest river located entirely within the province.",
            "date": None,
        },
    ]
    ranked = ranker.rank_documents(
        "longest river located entirely within the province namesake",
        docs,
        role=None,
        dedup=False,
    )
    urls = [docs[r.index]["url"] for r in ranked]
    assert urls.index("https://en.wikipedia.org/wiki/Pine_River") < urls.index(
        "https://en.wikipedia.org/wiki/Other_River"
    )
