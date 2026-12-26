"""Offline replay and diff tool against recorded real sessions under data/recordings/."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.config import settings
from engine.tokens import estimate_json_tokens


def resolve_recording_dir(arg: str | None) -> Path:
    base = settings.record_dir
    if arg:
        p = Path(arg)
        if p.exists():
            return p
        cand = base / arg
        if cand.exists():
            return cand
        raise FileNotFoundError(f"Recording dir not found: {arg}")
    latest = base / "latest.txt"
    if latest.exists():
        sid = latest.read_text(encoding="utf-8").strip()
        cand = base / sid
        if cand.exists():
            return cand
    dirs = sorted(p for p in base.glob("*") if p.is_dir() and (p / "events.jsonl").exists())
    if not dirs:
        raise FileNotFoundError(f"No recordings found in {base}")
    return dirs[-1]


async def replay_session(rec_dir: Path, *, allow_ml: bool = False) -> dict[str, Any]:
    import httpx

    orig_replay = settings.replay_dir
    orig_record = settings.record_enabled
    orig_browser = settings.browser_enabled
    orig_ml = settings.enable_ml

    settings.replay_dir = str(rec_dir)
    settings.record_enabled = False
    settings.browser_enabled = False
    settings.enable_ml = allow_ml

    try:
        # Import fresh server app bindings and wire replay pages
        import server

        loaded_pages = server.fetcher.load_replay_dir(rec_dir)
        server.cache.clear()
        if allow_ml:
            await asyncio.to_thread(server.ranker.load)

        ev_path = rec_dir / "events.jsonl"
        events = [json.loads(line) for line in ev_path.read_text(encoding="utf-8").splitlines() if line.strip()]

        diffs: list[dict[str, Any]] = []
        old_tok_total = 0
        new_tok_total = 0
        changed_count = 0

        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as client:
            for idx, ev in enumerate(events):
                ep = ev.get("endpoint")
                if ep not in {"/find", "/inspect", "/open"}:
                    continue
                req = dict(ev.get("request") or {})
                req.pop("account_present", None)
                old_resp = ev.get("response") or {}
                old_tok = int(ev.get("tokens_out", estimate_json_tokens(old_resp)))

                r = await client.post(ep, json=req)
                new_resp = r.json()
                new_tok = estimate_json_tokens(new_resp)

                old_tok_total += old_tok
                new_tok_total += new_tok

                change_notes: list[str] = []
                if ep == "/find":
                    o_urls = [x.get("url") for x in (old_resp.get("results") or [])]
                    n_urls = [x.get("url") for x in (new_resp.get("results") or [])]
                    if o_urls != n_urls:
                        change_notes.append(f"urls: {len(o_urls)}->{len(n_urls)}, top_same={bool(o_urls and n_urls and o_urls[0]==n_urls[0])}")
                elif ep == "/inspect":
                    o_ids = [x.get("slice_id") for x in (old_resp.get("outline") or [])]
                    n_ids = [x.get("slice_id") for x in (new_resp.get("outline") or [])]
                    if o_ids != n_ids:
                        change_notes.append(f"outline: {len(o_ids)}->{len(n_ids)} slices changed")
                    o_w = {w.get("code") for w in (old_resp.get("warnings") or [])}
                    n_w = {w.get("code") for w in (new_resp.get("warnings") or [])}
                    if o_w != n_w:
                        change_notes.append(f"warnings: {sorted(o_w)}->{sorted(n_w)}")
                elif ep == "/open":
                    if old_resp.get("content") != new_resp.get("content"):
                        change_notes.append("content changed")
                    if old_resp.get("date") != new_resp.get("date"):
                        change_notes.append(f"date: {old_resp.get('date')}->{new_resp.get('date')}")

                if change_notes:
                    changed_count += 1
                diffs.append(
                    {
                        "idx": idx,
                        "endpoint": ep,
                        "old_tokens": old_tok,
                        "new_tokens": new_tok,
                        "token_delta": new_tok - old_tok,
                        "changes": change_notes,
                        "status": r.status_code,
                    }
                )

        return {
            "recording_dir": str(rec_dir),
            "pages_loaded": loaded_pages,
            "events_replayed": len(diffs),
            "changed": changed_count,
            "old_total_tokens": old_tok_total,
            "new_total_tokens": new_tok_total,
            "token_delta": new_tok_total - old_tok_total,
            "diffs": diffs,
        }
    finally:
        settings.replay_dir = orig_replay
        settings.record_enabled = orig_record
        settings.browser_enabled = orig_browser
        settings.enable_ml = orig_ml


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay recorded agent-search/1 calls offline")
    ap.add_argument("dir", nargs="?", default=None, help="Recording session dir (defaults to latest)")
    ap.add_argument("--ml", action="store_true", help="Enable local ML models during replay")
    ap.add_argument("--json", action="store_true", help="Print JSON output")
    args = ap.parse_args()

    rec_dir = resolve_recording_dir(args.dir)
    report = asyncio.run(replay_session(rec_dir, allow_ml=args.ml))
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(f"Replayed {report['events_replayed']} events against {report['pages_loaded']} recorded pages ({report['recording_dir']})")
    print(f"Changed: {report['changed']} | Tokens: {report['old_total_tokens']} -> {report['new_total_tokens']} (delta {report['token_delta']:+d})")
    for d in report["diffs"]:
        mark = "DIFF" if d["changes"] else "SAME"
        note = "; ".join(d["changes"]) if d["changes"] else "identical"
        print(f"  [{mark}] #{d['idx']:02d} {d['endpoint']:8s} tok {d['old_tokens']:>4}->{d['new_tokens']:>4} ({d['token_delta']:+d}) | {note}")


if __name__ == "__main__":
    main()
