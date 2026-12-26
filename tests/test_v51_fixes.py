from __future__ import annotations

from engine.rank import HybridRanker


def test_v51_launch_year_prefers_doc_with_subject_launch_date():
    ranker = HybridRanker()
    docs = [
        {
            "url": "https://science.nasa.gov/mission/example-sat/",
            "title": "Example-Sat - NASA Science",
            "text": "Example-Sat was the fourth Great Observatory, after Alpha (launched in 1990) and Beta (1999).",
            "date": None,
        },
        {
            "url": "https://www.uni.edu/example-sat/mission",
            "title": "Mission - Example-Sat",
            "text": "NASA's Example-Sat Space Telescope was launched on August 25, 2003 from Cape Canaveral.",
            "date": None,
        },
    ]
    ranked = ranker.rank_documents("Example-Sat Space Telescope NASA launch year mission history", docs, role=None, dedup=False)
    assert "uni.edu/example-sat/mission" in docs[ranked[0].index]["url"]
