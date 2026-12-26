from __future__ import annotations

import json
from pathlib import Path

from scripts.replay import replay_session


async def test_offline_replay_diffs_without_network(tmp_path: Path):
    rec_dir = tmp_path / "session1"
    pages_dir = rec_dir / "pages"
    pages_dir.mkdir(parents=True)

    url = "http://offline-unresolvable.invalid/doc"
    page_rec = {
        "url": url,
        "canonical_url": url,
        "final_url": url,
        "account_slot": "anon",
        "status_code": 200,
        "headers": {"content-type": "text/html"},
        "body_text": "<html><head><title>Offline Spec</title></head><body><main><h1>Limits</h1><p>Maximum payload size is 256 KiB per request.</p></main></body></html>",
    }
    (pages_dir / "p1.json").write_text(json.dumps(page_rec), encoding="utf-8")

    events = [
        {
            "endpoint": "/inspect",
            "tokens_out": 999,
            "request": {"contract": "agent-search/1", "url": url, "query": "payload size limit"},
            "response": {"outline": [{"slice_id": "old-id", "kind": "section", "title": "Old", "tokens": 50}], "warnings": []},
        }
    ]
    (rec_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    report = await replay_session(rec_dir, allow_ml=False)
    assert report["events_replayed"] == 1
    assert report["pages_loaded"] == 1
    assert report["changed"] == 1
    assert report["token_delta"] < 0
