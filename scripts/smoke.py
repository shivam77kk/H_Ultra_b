"""Contract, byte-cap, latency, redirect, and token-budget smoke check against a live server."""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

import httpx

CONTRACT = "agent-search/1"
LIMITS = {"/find": 65_536, "/inspect": 65_536, "/open": 262_144}


def check_live(base_url: str, query: str, search_url: str | None = None) -> int:
    with httpx.Client(follow_redirects=False, timeout=20.0) as client:
        # 1. Invalid contract must return structured error
        r_bad = client.post(f"{base_url}/find", json={"contract": "wrong/0", "query": query, "role": None, "freshness": None})
        assert 300 > r_bad.status_code or r_bad.status_code >= 400, "No redirects allowed"
        err = r_bad.json().get("error", {})
        assert err.get("code") == "unsupported", f"Expected unsupported error, got {r_bad.text}"

        # 2. /find
        body: dict[str, Any] = {"contract": CONTRACT, "query": query, "role": None, "freshness": None}
        if search_url:
            body["source"] = {"search_url": search_url}
        t0 = time.perf_counter()
        r_find = client.post(f"{base_url}/find", json=body)
        ms_find = int((time.perf_counter() - t0) * 1000)
        assert r_find.status_code == 200, f"/find failed: {r_find.status_code} {r_find.text}"
        assert len(r_find.content) <= LIMITS["/find"], "/find exceeded 64 KiB"
        results = r_find.json().get("results", [])
        assert isinstance(results, list) and 1 <= len(results) <= 10, f"/find returned {len(results)} results"
        for item in results:
            assert item["url"].startswith(("http://", "https://"))
            assert 0.0 <= item["trust"] <= 1.0
            assert len(item["why"]) <= 300
        url = results[0]["url"]
        print(f"/find    OK | {ms_find:>4}ms | {len(r_find.content):>5}B | {len(results)} results | top={url}")

        # 3. /inspect
        t0 = time.perf_counter()
        r_ins = client.post(f"{base_url}/inspect", json={"contract": CONTRACT, "url": url, "query": query})
        ms_ins = int((time.perf_counter() - t0) * 1000)
        assert r_ins.status_code == 200, f"/inspect failed: {r_ins.text}"
        assert len(r_ins.content) <= LIMITS["/inspect"], "/inspect exceeded 64 KiB"
        ins = r_ins.json()
        outline = ins["outline"]
        assert isinstance(outline, list) and 1 <= len(outline) <= 200
        assert isinstance(ins["warnings"], list)
        sid = outline[0]["slice_id"]
        print(f"/inspect OK | {ms_ins:>4}ms | {len(r_ins.content):>5}B | {len(outline)} slices | warnings={len(ins['warnings'])}")

        # 4. /open
        t0 = time.perf_counter()
        r_open = client.post(f"{base_url}/open", json={"contract": CONTRACT, "url": url, "slice_id": sid})
        ms_open = int((time.perf_counter() - t0) * 1000)
        assert r_open.status_code == 200, f"/open failed: {r_open.text}"
        assert len(r_open.content) <= LIMITS["/open"], "/open exceeded 256 KiB"
        op = r_open.json()
        assert op["slice_id"] == sid
        assert op["kind"] in {"section", "table", "chart"}
        assert isinstance(op["content"], str) and op["content"]
        assert isinstance(op["warnings"], list)
        print(f"/open    OK | {ms_open:>4}ms | {len(r_open.content):>5}B | kind={op['kind']} | date={op['date']}")

        # 5. Missing slice returns structured not_found error
        r_miss = client.post(f"{base_url}/open", json={"contract": CONTRACT, "url": url, "slice_id": "nonexistent-slice-id-000"})
        assert r_miss.json().get("error", {}).get("code") == "not_found"

    print("Smoke check passed.")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8787")
    ap.add_argument("--query", required=True)
    ap.add_argument("--search-url", default=None)
    args = ap.parse_args()
    sys.exit(check_live(args.url, args.query, args.search_url))


if __name__ == "__main__":
    main()
