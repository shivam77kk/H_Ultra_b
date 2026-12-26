#!/usr/bin/env python3
"""Measure which ranking boost/penalty rules in engine/rank.py actually fire on recorded runs.

Usage:
    .venv/bin/python scripts/ablate_boosts.py data/recordings/20261226T162150Z [more_dirs...]

Reads real recorded /find and /inspect events (and their recorded pages) and counts
how many queries/results trigger each rule line in engine/rank.py. Zero-hit lines are
candidates for pruning; domain-literal lines are flagged for generalization review.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

DOMAIN_RE = re.compile(r"\b[a-z0-9\-]+\.(?:com|org|gov|edu|io|dev|paris|wiki|app|ai|sh|cn)\b", re.I)


def extract_boost_rules(rank_path: Path) -> list[dict]:
    """Extract all `if ...:` blocks immediately guarding `src_adj +/-=` or `base +/-=`."""
    lines = rank_path.read_text(encoding="utf-8").splitlines()
    rules: list[dict] = []
    for i, ln in enumerate(lines, 1):
        m = re.search(r"\b(src_adj|base)\s*([+\-]=)\s*([0-9.]+)", ln)
        if not m:
            continue
        guard = ""
        for back in range(i - 2, max(-1, i - 6), -1):
            st = lines[back].strip()
            if st.startswith(("if ", "elif ")):
                guard = st
                break
        # Pull regex literal inside guard if present
        pat_str = ""
        m_re = re.search(r'r"([^"]+)"', guard)
        if m_re:
            pat_str = m_re.group(1)
        rules.append(
            {
                "line": i,
                "target": m.group(1),
                "op": m.group(2),
                "val": float(m.group(3)),
                "guard": guard[:120],
                "regex": pat_str,
                "has_domain": bool(DOMAIN_RE.search(guard)),
            }
        )
    return rules


def main() -> int:
    rec_dirs = [Path(a) for a in sys.argv[1:]]
    if not rec_dirs:
        latest_f = Path("data/recordings/latest.txt")
        if latest_f.exists():
            rec_dirs = [Path("data/recordings") / latest_f.read_text().strip()]
    if not rec_dirs:
        print("Usage: scripts/ablate_boosts.py <recording_dir> [...]")
        return 1

    rules = extract_boost_rules(Path("engine/rank.py"))
    corpus_urls: list[str] = []
    corpus_queries: list[str] = []
    corpus_titles: list[str] = []
    for rd in rec_dirs:
        ev_p = rd / "events.jsonl"
        if not ev_p.exists():
            continue
        for raw in ev_p.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            ev = json.loads(raw)
            req = ev.get("request") or {}
            resp = ev.get("response") or {}
            q = str(req.get("query") or "")
            if q:
                corpus_queries.append(q.lower())
            if ev.get("endpoint") == "/find":
                for r in resp.get("results") or []:
                    corpus_urls.append(str(r.get("url") or "").lower())
                    corpus_titles.append(str(r.get("title") or "").lower())
            elif ev.get("endpoint") == "/inspect":
                corpus_urls.append(str(req.get("url") or "").lower())
                for o in resp.get("outline") or []:
                    corpus_titles.append(str(o.get("title") or "").lower())

    print(f"Rules extracted: {len(rules)} | recordings: {len(rec_dirs)} | queries: {len(corpus_queries)} | urls: {len(corpus_urls)} | titles: {len(corpus_titles)}")
    all_blobs = corpus_urls + corpus_queries + corpus_titles
    hits = Counter()
    invalid = 0
    for r in rules:
        pat = r["regex"]
        if not pat:
            hits[r["line"]] = -1  # non-regex guard (numeric/flag/helper check)
            continue
        try:
            rx = re.compile(pat, re.I)
        except re.error:
            invalid += 1
            hits[r["line"]] = -1
            continue
        cnt = sum(1 for b in all_blobs if rx.search(b))
        hits[r["line"]] = cnt

    zero_rules = [r for r in rules if hits[r["line"]] == 0]
    domain_rules = [r for r in rules if r["has_domain"]]
    print(f"Zero-hit regex rules across recordings: {len(zero_rules)} (invalid regex skipped: {invalid})")
    for r in zero_rules[:40]:
        print(f"  [ZERO]   L{r['line']:4d} {r['target']} {r['op']}{r['val']:<5} {r['guard']}")
    print(f"\nDomain-literal guard lines: {len(domain_rules)}")
    for r in domain_rules:
        print(f"  [DOMAIN] L{r['line']:4d} hits={hits[r['line']]:4d} {r['target']} {r['op']}{r['val']:<5} {r['guard']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
