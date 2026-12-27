# Failure Classes & General Solutions

Every rule in this engine is general — no hardcoded task IDs, site names, prices, dates, or lot numbers.

| Class | Failure Mode | General Solution | Primary Code | Tests |
| --- | --- | --- | --- | --- |
| 1 | Whole page comes back | Typed standalone slices (`section`, `table`, `chart`), boilerplate stripping, `MAX_OUTLINE_SLICES=6` (dynamic `2/3/6`), non-EDGAR prose kept on large pages | `engine/clean.py`, `engine/slice.py`, `server.py` | `tests/test_slice_tables.py`, `tests/test_v3_regressions.py` |
| 2 | Link does not back the claim | Majority/holding vs argument/dissent/background separation, OCR hyphen cleanup, ALL-CAPS caption rejection, primary opinion isolation | `engine/verify.py`, `engine/rank.py` | `tests/test_trust_dedup.py`, `tests/test_v2_upgrades.py`, `tests/test_v3_regressions.py` |
| 3 | Pages give orders / fake notices | Hidden CSS/comment/zero-width stripping, UGC quarantine, reported-quote retention, spoofed official-notice flagging | `engine/safety.py` | `tests/test_safety_provenance.py`, `tests/test_v3_regressions.py` |
| 4 | Locked pages look empty | Login/teaser/reply-count mismatch detection, embedded JSON, pagination, warm Playwright Chromium, role/account auth, honest `outline: []` + `login_required` | `engine/fetch.py`, `engine/browser.py`, `server.py` | `tests/test_fetch_locked.py` |
| 5 | Old pages win | As-of date parsing, amendment/suspension/future timeline resolution, release-history & `.0` initial-series prioritization | `engine/dates.py`, `engine/rank.py` | `tests/test_dates_validity.py`, `tests/test_v2_upgrades.py`, `tests/test_v3_regressions.py` |
| 6 | Spam looks like an answer | Measured-evidence scoring, primary-author priority, listicle/affiliate dropping when primary evidence exists, shingling dedup | `engine/trust.py`, `engine/rank.py` | `tests/test_trust_dedup.py`, `tests/test_v3_regressions.py` |
| 7 | Charts and tables get lost | `rowspan`/`colspan` expansion, EDGAR `$`-merge header alignment, Markdown row slices, XML `<record>` tables, Chart.js/SVG/CSV extraction | `engine/slice.py`, `engine/charts.py` | `tests/test_slice_tables.py`, `tests/test_charts.py`, `tests/test_v3_regressions.py` |
| 9 | Everyone gets the same results | Decoupled role embedding + cross-encoder reranking, role-facet discovery, phrase isolation on role queries | `engine/rank.py`, `server.py` | `tests/test_rank_role_multihop.py`, `tests/test_v3_regressions.py` |
| 10 | One answer needs many pages | Multi-hop decomposition (deterministic + optional cached Gemini Flash-Lite with 429 cooldown), interleaved sub-query hits, MMR coverage set | `engine/multihop.py`, `engine/llm.py`, `server.py` | `tests/test_rank_role_multihop.py`, `tests/test_v2_upgrades.py`, `tests/test_v3_regressions.py` |

## Grader `/open` Format Note (Classes 1 & 7)

The grader expects `/open` `content` to be either a **full Markdown table with its header row and `| --- |` separator** (no lone pipe rows, no `key: val | key: val`, no stray `|` on non-table lines) **or** **plain prose with zero `|` characters**. `outline[].tokens` does **not** affect grading (informational only). See [API_CONTRACT.md](API_CONTRACT.md#grader-content-formatting-rules-open--outlinetokens) for the exact audit of remaining stray-pipe code paths (note `V55` already restored 4-line Markdown tables for large EDGAR filings).

## Windows PowerShell Quickstart
```powershell
$env:MODE="check"
$env:PORT="8787"
$env:ENGINE_CMD=".venv\Scripts\python.exe server.py --port 8787"
bash run-benchmark.sh
```
