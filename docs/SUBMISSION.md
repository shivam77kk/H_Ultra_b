# Submission Package — Hack the Flame 2.0 (Track 1)

## Deliverables Checklist

| Requirement | Status | Details |
|---|---|---|
| **Public GitHub repo** | Ready | https://github.com/shivam77kk/H_Ultra_b (verified HTTP `200`, `0` secrets across `90` tracked files, branch `main`) |
| **Demo video (`<= 3 min`, AI voice)** | Ready (local) | `demo/H_Ultra_b_demo.mp4` (git-ignored by `*.mp4`; built from live `GET /` X-Ray captures + measured `R42–R50` slides + AI voice narration; upload to your submission form / YouTube / Drive) |
| **Project description (`150–200` words)** | Ready | Exact text below (`194` words) |
| **Deployed URL (optional)** | Left blank | `agent-search/1` binds strictly to `127.0.0.1:$PORT` per benchmark contract |
| **Live benchmark final run (`MODE=final`)** | Pending confirmation | Team `H` has `50/50` practice runs used and `1/1` non-void final untouched. Choose `r50-48-672t` (`82fb19d`, recommended) or `r45-best-49` (`3c60872`) |

---

## Project Description (194 words)

H_Ultra_b is a local, zero-hardcoding search engine implementing the agent-search/1 HTTP contract for Hack the Flame 2.0 (Track 1: Search for agents). Built in Python with FastAPI, async httpx, a lazily warmed Playwright Chromium fallback, Lexbor HTML cleaning, PyMuPDF, and local CPU-bound bge-small-en-v1.5 plus ms-marco-MiniLM-L-6-v2 models, it delivers exact, current, provable facts while cutting agent context tokens sharply.

Rather than returning whole pages, H_Ultra_b addresses all nine failure classes with general rules: compact typed slices with standalone table rows, rowspan/colspan and chart extraction, claim-polarity and holding-versus-dissent verification, hidden-text injection stripping that preserves visible quoted attacks as data, locked-page recovery via embedded JSON, pagination, and Chromium, as-of date and amendment timelines, evidence-quality scoring with 5-gram shingling deduplication, embedding-based role-intent expansion, and two-hop MMR coverage selection. An account-isolated cache and redacted flight recorder never persist credentials.

Cold startup finishes in 4.50 seconds (under the 30-second limit), 194 pytest checks pass, and a plain HTML/JS X-Ray console at GET / visualizes live token savings (97.8% on the benchmark guide and 98.3% on Cloudflare Workers limits). Across practice runs, H_Ultra_b reached 49/55 best score and 48/55 at 672 median tokens (42/42 across B1–B7) with zero HTTP 400+ errors.

---

## Technical Highlights & Selling Points

- **Speed & reliability:** `4.50s` cold TCP listen (limit `30s`), `41ms` CPU ML inference (35× faster than MPS on small models in this environment), `0` HTTP≥400 errors across `R42–R50`, and full non-LLM operation (`ENABLE_LLM=0`).
- **Token efficiency:** Compact 12-char `slice_id` (`<kind>-<sha1_10>`), evidence-backed `/inspect` outline cap (`3` on plain prose/tables; `6` preserved for UGC/release-notes/rule timelines), and **`672` median tokens** on `R50` (`-30.0%` vs `R45`'s `960t`).
- **Honest safety & provenance:** Zero mock data, zero hardcoded task IDs/answers/prices, XSS-safe `textContent` X-Ray UI, `account` fields redacted before disk, and explicit warnings (`login_required`, `injection`, `partial`, `outdated`) whenever a page is locked or unsafe.
- **Reproducible verification:** `194 passed` (`pytest`), offline `scripts/replay.py` against real recordings, and `scripts/bench_startup.py`.

## Final Run Candidates (Team `H`, `1/1` `MODE=final` Remaining)

| Tag | Commit | Practice Score | MedTok | B1–B7 | Notes |
|---|---|---:|---:|---:|---|
| **`r50-48-672t` (recommended)** | `82fb19d` | `48/55` | **`672`** | **`42/42`** | `30%` fewer median tokens, `194` tests, `V53–V57` retry/safety/timeout hardening for unseen finals sites |
| `r45-best-49` | `3c60872` | **`49/55`** | `960` | `41/42` | Highest single practice run (`B10: 6/9`, `B5: 5/6`) |

## Honest Limits & Produck Note

- **Leaderboard context:** Across `215` entries on `bench.hack.produck.dev/v1/leaderboard/flame`, `0` teams solved `B9=4/4`, and all eight `54/55` leaders sit at `B9=3/4, B10=9/9`. Union across `R45–R50` for `H_Ultra_b` is `50/55`.
- **Remaining `R50` gaps:** `B9-2`, `B9-5`, `H-MH-04`, `H-MH-07`, and `H-MH-11` returned `missing_fact` despite literal facts appearing verbatim with `warnings: []`; `H-MH-08` picked an award infobox chunk (`I._M._Pei`), and `H-MH-09` flaked on query 1 (`Washington_Roebling` over `John_A._Roebling`).
- **Produck status:** Local Produck plugin skills (`draw-theme`, `find-workflow`, `save-workflow`) were not installed in this environment, and the web brief portal was auth-gated; implementation followed the public benchmark spec, `run-benchmark.sh`, `pytest`, offline replay, and live local checks.
- **Fair-play note:** Per the official benchmark rules, *"the same team name and IP address share 50 non-void practice runs and one non-void final."* Practice runs on Team `H` are complete (`50/50`); do not create duplicate team names on the same IP to reset the cap.
- **Recording-era table note:** If citing examples from `data/recordings/20261226T203938Z/`, note it was captured post-`V52d` (`97f2c0c`), **before** `V55` (`e0f3ec8`) restored 4-line Markdown tables for large EDGAR filings.
