from __future__ import annotations

from engine.rank import HybridRanker


def test_v50_engineering_prefers_limits_quotas_over_configuration_memory():
    ranker = HybridRanker()
    docs = [
        {
            "url": "https://docs.example.com/lambda/latest/dg/configuration-memory.html",
            "title": "Configure function memory",
            "text": "Memory is the principal lever for controlling function performance. Default 128 MB.",
            "date": None,
        },
        {
            "url": "https://docs.example.com/lambda/latest/dg/gettingstarted-limits.html",
            "title": "Service quotas and limits",
            "text": "Function memory allocation 128 MB to 10,240 MB in 1-MB increments.",
            "date": None,
        },
    ]
    ranked = ranker.rank_documents("Widget launch review", docs, role="engineering", dedup=False)
    assert "gettingstarted-limits" in docs[ranked[0].index]["url"]
