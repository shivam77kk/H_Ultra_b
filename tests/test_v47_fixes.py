from __future__ import annotations

import numpy as np

from engine.rank import HybridRanker


def test_v47_embed_cache_never_evicts_current_batch_key():
    class _DummyEmbedder:
        def encode(self, texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False):
            return np.ones((len(texts), 4), dtype=np.float32)

    ranker = HybridRanker()
    ranker._embedder = _DummyEmbedder()
    # Pre-fill cache right up to eviction threshold
    ranker._txt_vec_cache = {f"old-{i}": np.zeros(4, dtype=np.float32) for i in range(2050)}
    # Request a batch containing an existing key plus new keys (previously raised KeyError!)
    batch = ["old-0", "old-1"] + [f"new-{i}" for i in range(12)]
    out = ranker.embed_texts(batch)
    assert out is not None
    assert out.shape == (len(batch), 4)


def test_v47_docket_verified_beats_mirror_and_dl_index_demoted():
    ranker = HybridRanker()
    q = "Alpha v. Beta, 536 F.3d 853 (8th Cir. 2008) Fifth Amendment claim"
    docs = [
        {"url": "https://caselaw.findlaw.com/us-8th-circuit/1053010.html", "title": "ALPHA v. BETA (2008)", "text": "Fifth Amendment claim opinion by court", "alt_legal_companion": True},
        {"url": "https://ecf.ca8.uscourts.gov/opndir/08/08/071317P.pdf", "title": "Alpha v. Beta (07-1317)", "text": "Official opinion caption verified Alpha v. Beta 07-1317", "docket_verified": True},
    ]
    rk = ranker.rank_documents(q, docs, dedup=False)
    assert docs[rk[0].index]["url"].startswith("https://ecf.ca8.uscourts.gov/")

    q_go = "newest Go first stable feature series release as of March 1 2025 official Go blog"
    d_go = [
        {"url": "https://go.dev/dl/", "title": "All releases - The Go Programming Language", "text": "Go downloads"},
        {"url": "https://go.dev/blog/go1.24", "title": "Go 1.24 is released!", "text": "Go 1.24 released 2025-02-11", "date": "2025-02-11"},
    ]
    rk_go = ranker.rank_documents(q_go, d_go, dedup=False)
    assert d_go[rk_go[0].index]["url"] == "https://go.dev/blog/go1.24"
