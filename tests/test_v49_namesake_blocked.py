from __future__ import annotations

from engine.rank import HybridRanker


def test_v49_exact_bio_match_gated_on_bio_intent():
    ranker = HybridRanker()
    docs = [
        {
            "url": "https://en.wikipedia.org/wiki/Jean_Alpha",
            "title": "Jean Alpha - Wikipedia",
            "text": "Jean Alpha (1832-1923) was a French engineer who built Alpha Tower.",
            "exact_bio_match": True,
            "date": None,
        },
        {
            "url": "https://en.wikipedia.org/wiki/Alpha_Tower",
            "title": "Alpha Tower - Wikipedia",
            "text": "The Alpha Tower is a lattice tower. It is named after the engineer Jean Alpha.",
            "date": None,
        },
    ]
    # Namesake-only query: subject article MUST beat bio article despite exact_bio_match
    r_ns = ranker.rank_documents("Alpha Tower Paris namesake engineer history", docs, role=None, dedup=False)
    assert docs[r_ns[0].index]["url"] == "https://en.wikipedia.org/wiki/Alpha_Tower"

    # Bio query: exact_bio_match MUST still win [0]
    r_bio = ranker.rank_documents("biography birth year of the engineer Alpha Tower is named for", docs, role=None, dedup=False)
    assert docs[r_bio[0].index]["url"] == "https://en.wikipedia.org/wiki/Jean_Alpha"


def test_v49_blocked_host_demoted_below_live_edu_or_wiki():
    ranker = HybridRanker()
    docs = [
        {
            "url": "https://www.agency-blocked.gov/missions/telescope",
            "title": "Telescope Mission Launch",
            "text": "Telescope launch year August 25, 2003 mission history.",
            "blocked_host": True,
            "date": None,
        },
        {
            "url": "https://www.uni.edu/telescope/mission",
            "title": "Telescope Mission - University",
            "text": "Telescope was launched on August 25, 2003.",
            "blocked_host": False,
            "date": None,
        },
    ]
    ranked = ranker.rank_documents("Telescope NASA launch year mission history", docs, role=None, dedup=False)
    assert docs[ranked[0].index]["url"] == "https://www.uni.edu/telescope/mission"
