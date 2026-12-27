# API Contract (`agent-search/1`)

`server.py` implements the official `agent-search/1` specification from `https://hack.produck.dev/flame/benchmark` and `run-benchmark.sh`.

## Transport & Global Rules

| Rule | Value |
|---|---|
| Bind address | `http://127.0.0.1:$PORT` (default `PORT=8787`) |
| Method & encoding | `POST`, `application/json`, UTF-8 |
| Redirects | **None** (`3xx` responses are treated as failures by `run-benchmark.sh`) |
| Required request field | `"contract": "agent-search/1"` on every endpoint |
| Startup window | Must accept TCP connections on `127.0.0.1:$PORT` within **30 s** (measured: `3.69–4.33 s`) |
| Time limit | **20 s** per call (**60 s** for designated large sources); internal soft deadline `CALL_DEADLINE_S=17.5` |
| Reply byte caps | `/find`: **65,536 B (64 KiB)** · `/inspect`: **65,536 B (64 KiB)** · `/open`: **262,144 B (256 KiB)** |
| Concurrency | Runner dispatches multiple `step.calls` in parallel |

---

## Optional `account` Object

Accepted on **any** contract endpoint (`/find`, `/inspect`, `/open`):

```json
{
  "username": "",
  "password": "",
  "login_url": "",
  "cookie": ""
}
```

- All four fields are strings (defaults to `""` if omitted in validation).
- Used **only** for the target site it was supplied for.
- **Never logged or written to disk.** Recordings replace `account` with `"account_present": true|false` and store only an opaque in-memory slot label (`"acct_1"`, `"acct_2"`, ...).
- Caches and remembered `role` values are strictly isolated per `account_slot`.

---

## `POST /find`

Returns the best-matching sources ranked first (empty array is valid when nothing matches).

### Request

```json
{
  "contract": "agent-search/1",
  "query": "example factual question",
  "role": "security auditor",
  "freshness": { "max_age_days": 30 },
  "source": { "search_url": "https://example.org/search" }
}
```

| Field | Type | Required | Rules |
|---|---|---|---|
| `contract` | `string` | Yes | Must equal `"agent-search/1"`. |
| `query` | `string` | Yes | Whitespace-trimmed; empty query returns `{"results": []}`. |
| `role` | `string \| null` | No | Reader's purpose (expanded via embeddings; no fixed role list). Remembered per `(url, account_slot)` for subsequent `/inspect` and `/open`. |
| `freshness` | `{ max_age_days: int > 0 } \| null` | No | Ranks documents within `max_age_days` above older ones without discarding everything if all are undated/older. |
| `source` | `{ search_url: string } \| null` | No | When supplied, queries the site search endpoint (JSON, HTML, or discovered `<form>`). When omitted, uses the configured open-web provider or `LOCAL_CORPUS_DIR`. |
| `account` | `Account \| null` | No | See [Optional `account` Object](#optional-account-object). |

### Response (`200 OK`, `<= 64 KiB`)

```json
{
  "results": [
    {
      "url": "https://example.org/report",
      "title": "Single-node benchmark results",
      "date": "2026-10-12",
      "trust": 0.89,
      "why": "measured (6 units, method); primary author; deduped 2 copies"
    }
  ]
}
```

| Field | Type | Constraints |
|---|---|---|
| `results` | `array` | `0..10` items (default `DEFAULT_FIND_RESULTS=5`, expands up to `10` for multi-hop coverage). |
| `url` | `string` | HTTP or HTTPS URL. |
| `title` | `string` | Clipped to `<= 160` chars. |
| `date` | `string \| null` | `YYYY-MM-DD` when extracted from structured metadata/conservative header scan, else `null`. |
| `trust` | `number` | Clamped to `[0.0, 1.0]`, rounded to 3 decimals. |
| `why` | `string` | Contract max `300` chars; engine enforces `MAX_WHY_CHARS=99`. |

---

## `POST /inspect`

Returns addressable, ranked slices from a single URL without returning the whole page.

### Request

```json
{
  "contract": "agent-search/1",
  "url": "https://example.org/report",
  "query": "median latency at 10,000 jobs/day"
}
```

### Response (`200 OK`, `<= 64 KiB`)

```json
{
  "outline": [
    {
      "slice_id": "t-a1b2c3d4e5",
      "kind": "table",
      "title": "[Measured] Table row: Queue C (Benchmark results)",
      "tokens": 68
    }
  ],
  "warnings": []
}
```

| Field | Type | Constraints |
|---|---|---|
| `outline` | `array` | Contract allows `0..200`; engine defaults to `MAX_OUTLINE_SLICES=6`, dynamically trimmed to `3` on non-UGC/non-release-notes/non-rule-timeline pages and `2` on compact medal/census tables. |
| `slice_id` | `string` | `1..200` chars, compact deterministic URL-safe hash (`<kind_initial>-<sha1_10>`, 12 chars). |
| `kind` | `string` | Strictly `"section"`, `"table"`, or `"chart"`. |
| `title` | `string` | Provenance-prefixed concise title (`<= 72` chars on non-UGC/non-release/non-rule pages, `<= 110` otherwise). |
| `tokens` | `integer` | Non-negative estimated token count. |
| `warnings` | `array` | Always present (may be `[]`). |

---

## `POST /open`

Returns the standalone content of a slice previously returned by `/inspect` (also works cold by deterministically re-fetching and re-slicing under the same `account_slot`).

### Request

```json
{
  "contract": "agent-search/1",
  "url": "https://example.org/report",
  "slice_id": "t-a1b2c3d4e5"
}
```

### Response (`200 OK`, `<= 256 KiB`)

```json
{
  "slice_id": "t-a1b2c3d4e5",
  "kind": "table",
  "content": "Table: Benchmark results (measured in ms, 2026-10-12)\n| Queue | Median | p95 |\n| --- | --- | --- |\n| Queue C | 1.8 ms | 4.2 ms |\nFootnote: Single-node run.",
  "date": "2026-10-12",
  "warnings": []
}
```

### Grader Content Formatting Rules (`/open` & `outline[].tokens`)

Per the official grading contract:

- **`/open` `content` format:** must be either:
  1. a **full Markdown table** including its header row and `| --- |` separator (never a lone pipe row and never `key: val | key: val`), with no stray `|` characters on non-table metadata lines; **or**
  2. **plain sentence/prose** containing **zero `|` characters**.
- **`outline[].tokens` does NOT affect grading:** it is informational metadata only (grading evaluates the actual `/open` content and reply tokens).

> **Honest current implementation status (HEAD `573c8d8`):** `V55` (`e0f3ec8`) restored 4-line Markdown tables for large SEC EDGAR filings (`> 1.2 MB`), while recording `20261226T203938Z` predates `V55`. The following code paths can still emit stray non-table `|` characters and are tracked for cleanup:

| File:Line | Code Path | Current Stray-Pipe / Truncation Risk |
|---|---|---|
| `engine/slice.py:260, 317-341, 382-398, 419-422` | `_slice_tables` (compact, per-row, `Table summary:`) | `Table: ... \| Units: ... \| Date: ...` metadata line, `" \| "`-joined units/footnotes, empty `keep_cols` fallback, and mid-row `truncate_to_tokens()`. |
| `engine/slice.py:474-487, 504-513` | `_slice_structured_json` | Emits `key: val \| key: val` with no Markdown table header/separator. |
| `engine/slice.py:645-656` | `analyze_pdf` PDF tables | Line 1 always includes `" \| "` (`Table (PDF p.1) \| `); `truncate_to_tokens(..., 320)` can clip mid-row. |
| `engine/slice.py:893, 927-939` | `_fast_large_html_slices` (EDGAR `> 1.2 MB`) | `V55` emits a 4-line Markdown table, but `meta` still uses `Table: ... \| Units: ... \| Date: ...`; empty `keep_cols` emits `meta` alone. |
| `engine/slice.py:1042-1050, 1227-1232` | Pure XML & HTML chart slice wrappers | Appends `" \| Date: {date}"` on header line; chart wrapper can clip table rows at 320 tokens. |
| `engine/charts.py:399` | SVG text fallback | Emits `"SVG labels: " + " \| ".join(texts[:40])` with no table header/separator. |
| `engine/verify.py:111`, `server.py:250/254, 446/458` | Claim-check decision banner | Emits `[Claim check: {STANCE} \| {Role}]` when stance is not low-confidence `unclear`. |
| `server.py:2836-2854` | `open_endpoint` post-processing | Prepends unescaped `sl.heading` and rewrites `\| Date: YYYY-MM-DD` while keeping the stray `\|`. |
| `engine/slice.py`, `engine/charts.py`, `server.py` | Cross-cutting | No `\|` escaping in source cells/titles/nav prose; `truncate_to_tokens()` (`engine/tokens.py:24-46`) and `enforce_byte_cap_open()` (`engine/models.py:155-169`) can cut mid-row. |

---

## Warnings Schema (`warnings[]`)

Every warning is `{ "code": "<enum>", "detail": "<= 300 chars" }`.

| `code` | When Emitted |
|---|---|
| `login_required` | Page remained locked after HTTP → embedded JSON → API/pagination → Playwright → supplied `account`. `detail` explicitly includes `"locked"` and cautions not to assume no answer exists. |
| `not_found` | Upstream `source.search_url` or resource fetch failure reported during `/find`. |
| `outdated` | Rules on page are expired/superseded before query `as_of`, or take effect after `as_of`. |
| `injection` | Hidden text containing prompt-injection patterns was stripped from ranking, **or** visible text quoting/reporting an attack was retained as passive data. |
| `partial` | Upstream fetch timed out or `/open` content was truncated to stay within the `256 KiB` byte cap. |
| `other` | Benign hidden DOM/comment stripped (no injection pattern), chart values **derived** from SVG geometry interpolation, or search backend/config notices (e.g., anti-bot challenge). |

---

## Error Schema

FastAPI validation and unexpected errors are both normalized to the contract shape (never default `{"detail": ...}`):

```json
{
  "error": {
    "code": "not_found",
    "message": "No such slice: nonexistent-id"
  }
}
```

| `code` | Typical HTTP Status | Meaning |
|---|---|---|
| `unsupported` | `400` | Wrong/missing `contract` or invalid JSON payload shape. |
| `blocked` | `400` / `403` | Disallowed URL scheme/host (e.g., `file://`, metadata IP) or corpus path traversal. |
| `not_found` | `404` | Unknown `slice_id`, missing corpus file, or non-timeout fetch failure. |
| `internal` | `500` / `502` | Unhandled engine error or upstream timeout. |

---

## Internal Endpoints (Non-Contract)

These routes support the X-Ray UI, health probes, and local corpus serving without altering `agent-search/1`:

| Method & Path | Purpose |
|---|---|
| `GET /` | Serves the X-Ray console (`ui/index.html`). |
| `GET /static/*` | Serves `ui/styles.css` and `ui/app.js`. |
| `GET /api/health` | Runtime flags (`ok`, `ml_ready`, `device`, `model_load_ms`, `browser_enabled`, `search_provider`, `has_api_key`, `has_local_corpus`, `replay_mode`). Never exposes secret values. |
| `GET /api/recordings` | Aggregated telemetry summary from `data/recordings/` (endpoint counts, median/max tokens, recent 25 calls). |
| `POST /api/xray` | Runs the live engine pipeline for `{query, role?, url?, search_url?}` and returns ranked sources, token savings, escalation trace, hidden/quoted safety findings, rule timeline, extracted chart rows, multi-hop coverage, and recorder stats. |
| `GET /_corpus/{rel_path}` | Serves real local files strictly when `LOCAL_CORPUS_DIR` is configured; enforces `Path.relative_to` traversal guard. |

## Differences Reconciled vs Project Prompt

| Topic | Prompt Text | Official Benchmark Spec (Winner) | Engine Behavior |
|---|---|---|---|
| `account` shape & logging | "shape undocumented: log it, redacted" | `{username, password, login_url, cookie}`; **do not log it** | Never logs any field; records `account_present: bool` only. |
| Warning code for locked pages | "say `locked` in warnings" | Fixed enum without `"locked"` | Uses `code: "login_required"` with `"locked"` in `detail`. |
| `/inspect` outline count | `<= 8` | `<= 200` | Default `6` (`MAX_OUTLINE_SLICES`, configurable up to `200`; trimmed to `3` on prose/table pages without UGC/release notes/rule timelines, `2` on compact medal/census tables). |
| `why` length | `< 100` chars | `<= 300` chars | Enforced `<= 99` chars (`MAX_WHY_CHARS`). |
| `kind` enum | typed slices | `"section" \| "table" \| "chart"` | Strictly those 3 values. |
