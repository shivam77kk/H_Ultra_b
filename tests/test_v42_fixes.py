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


def test_v43_embed_cache_thread_safety_under_eviction() -> None:
    import concurrent.futures
    import numpy as np

    class _DummyEmbedder:
        def encode(self, texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False):
            return np.ones((len(texts), 4), dtype=np.float32)

    r = HybridRanker()
    r._embedder = _DummyEmbedder()

    def worker(wid: int) -> int:
        for step in range(40):
            batch = [f"w{wid}-s{step}-i{i}" for i in range(40)]
            arr = r.embed_texts(batch)
            assert arr is not None and arr.shape == (40, 4)
        return wid

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(worker, range(6)))
    assert len(results) == 6

