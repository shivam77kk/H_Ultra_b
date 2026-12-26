from __future__ import annotations

from engine.rank import HybridRanker


def test_v42_forum_and_vldb_and_python_docs_demoted_on_release_queries() -> None:
    r = HybridRanker()
    docs = [
        {"url": "https://sqlite.org/forum/info/abc123", "title": "Release announcement forum post", "text": "SQLite 3.50.0 initial release"},
        {"url": "https://docs.python.org/3/library/sqlite3.html", "title": "sqlite3 DB-API", "text": "SQLite Python module release"},
        {"url": "https://www.vldb.org/pvldb/vol15/p3535-paper.pdf", "title": "SQLite paper", "text": "SQLite research paper"},
        {"url": "https://www.sqlite.org/releaselog/3_50_0.html", "title": "SQLite Release 3.50.0 On 2025-05-29", "text": "SQLite 3.50.0 initial release notes"},
    ]
    ranked = r.rank_documents("newest SQLite 3.x minor series initial release notes", docs)
    assert docs[ranked[0].index]["url"].endswith("releaselog/3_50_0.html")


def test_v42_exact_bio_match_beats_associated_researcher() -> None:
    r = HybridRanker()
    docs = [
        {"url": "https://en.wikipedia.org/wiki/Other_Researcher", "title": "Other Researcher", "text": "principal investigator for observatory born 1931"},
        {"url": "https://en.wikipedia.org/wiki/Target_Person", "title": "Target Person - Wikipedia", "text": "Target Person biography born", "exact_bio_match": True},
    ]
    ranked = r.rank_documents("birth year of the astrophysicist observatory is named for", docs)
    assert docs[ranked[0].index]["url"].endswith("/Target_Person")
