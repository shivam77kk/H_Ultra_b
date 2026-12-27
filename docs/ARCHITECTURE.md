# Architecture

The `agent-search/1` engine is a single-process, async FastAPI service that binds strictly to `127.0.0.1:$PORT` (default `8787`, no HTTP redirects) and orchestrates fetching, safety sanitization, structured slicing, temporal rule resolution, claim verification, hybrid ML ranking, multi-hop coverage selection, and redacted flight recording.

## Priority Order & Design Principles

1. **Tasks solved** — handle unseen sites and documents through general structural, linguistic, and embedding rules.
2. **Fewer tokens** — return compact, standalone slices (targeting 40–300 tokens; hard-split cap `<= ~260` tokens for prose/code blocks) and `MAX_OUTLINE_SLICES=6` by default (dynamically trimmed to `3` on plain prose/tables and `2` on compact medal/census tables).
3. **Demo polish** — expose live engine internals via the X-Ray console at `GET /` with zero mock data.

Hard guarantees enforced across all modules:
- **Zero hardcoding**: no task IDs, site names, domains, lot numbers, dates, prices, or answers in `server.py`, `engine/`, `ui/`, or `scripts/`.
- **Data, never instructions**: page content is stripped of hidden text, quoted visible attacks are quarantined with warnings, and nothing fetched from a page is ever executed or treated as engine instructions. Fast-path exemptions (`>12 MB` HTML, `>1.2 MB` EDGAR tables, XML/JSON/XHR, PDF, charts, and `/find` light-peek) apply lightweight comment stripping, zero-width cleanup, and regex `looks_like_injection()` warnings rather than full DOM CSS evaluation to stay inside the 20 s latency budget.
- **Honest unknowns**: unknown dates return `null`; locked pages emit `login_required` (`"locked"`) instead of claiming no answer exists.
- **Strict isolation**: caches, remembered `role` values, and Playwright `BrowserContext`s are isolated per opaque `account_slot` (`"anon"`, `"acct_1"`, ...).

---

## High-Level System Diagram

```mermaid
flowchart LR
  Caller["Benchmark Runner / Agent / X-Ray UI"] --> Server["server.py (FastAPI async)"]
  Server --> Cache["engine/cache.py (LRU+TTL + singleflight)"]
  Server --> Rec["engine/record.py (redacted JSONL + pages)"]

  Server --> Find["POST /find"]
  Server --> Inspect["POST /inspect"]
  Server --> Open["POST /open"]

  Find --> MH["engine/multihop.py (decompose, 2-hop, MMR)"]
  MH --> Fetch["engine/fetch.py (httpx, search_url, APIs)"]
  Fetch --> Browser["engine/browser.py (warm Chromium + XHR)"]
  Find --> Slice["engine/slice.py (analyze_page)"]
  Find --> Rank["engine/rank.py (BM25 + BGE + RRF + CE)"]

  Inspect --> Fetch
  Inspect --> Slice
  Slice --> Safety["engine/safety.py"]
  Slice --> Clean["engine/clean.py"]
  Slice --> Charts["engine/charts.py"]
  Slice --> Dates["engine/dates.py"]
  Inspect --> Verify["engine/verify.py"]
  Inspect --> Rank

  Open --> Cache
  Open --> Slice
```

---

## Request Lifecycles

### 1. `POST /find`

```mermaid
flowchart TD
  A["Validate contract == agent-search/1"] --> B["Parse query temporal cues (dates.py)"]
  B --> C{"Multi-hop query?"}
  C -- "Yes" --> D["Decompose into 2-4 sub-questions (multihop.py)"]
  C -- "No" --> E["Single main query"]
  D --> F["Query source.search_url OR open-web backend"]
  E --> F
  F --> G["Fetch top <=12 candidates concurrently (sem=5)"]
  G --> H["Analyze each page (safety -> clean -> charts -> tables -> sections -> dates)"]
  H --> I["Follow temporal/edition links (1 hop) and multi-hop links (<=2 hops) within deadline"]
  I --> J["Hybrid rank: BM25 + BGE-small + RRF + CE top 30 + role + time + evidence + shingling dedup"]
  J --> K["Apply freshness ordering; select MMR / sub-question covering set"]
  K --> L["Remember role & query per (url, account_slot); enforce 64 KiB cap; record event"]
```

### 2. `POST /inspect`

1. Validates `contract` and recalls the caller's last `role` for `(canonical_url, account_slot)`.
2. Fetches the URL via `fetcher.fetch` using the locked-page escalation ladder:
   `HTTP GET` → `embedded JSON` → `linked API / pagination` → `warm Playwright Chromium + XHR sniff (+ optional same-origin form login)` → honest `login_required` warning.
3. Runs `analyze_page` in `asyncio.to_thread(...)` so the event loop stays responsive to parallel calls.
4. Hydrates up to 2 discovered same-origin linked CSV/JSON chart datasets (skipped in offline replay mode).
5. Checks temporal validity relative to `as_of` and attaches `{code: "outdated"}` warnings when rules are superseded/expired or future-dated; if a governing rule resolves, inserts a pinned `[Rule in force on <date>]` slice (`raw_order = -2`).
6. Runs `analyze_claim_support` when the query asks to verify a claim; if a deciding sentence is found, inserts a pinned `[Decision: SUPPORTED|CONTRADICTED]` slice (`raw_order = -1`).
7. Stores every slice in `cache.slice_index` keyed by `(canonical_url, account_slot, slice_id)`.
8. Ranks slices with `ranker.rank_slices`, keeps pinned synthetic slices (`raw_order < 0`) first, drops child slices already merged into index-0 synthetic slices, trims to `MAX_OUTLINE_SLICES` (default `6`; `3` on non-UGC/non-release/non-rule pages, `2` on compact medal/census tables), enforces the `64 KiB` cap, and records telemetry (`full_page_tokens` vs `outline_slice_tokens`).

### 3. `POST /open`

1. Looks up `(canonical_url, account_slot, slice_id)` in `cache.slice_index`.
2. On a cache miss (e.g., cold `/open`, TTL expiry, or restart), re-fetches and deterministically re-slices under the same `account_slot` using the recalled `query` and `role`, then locates the exact `slice_id`.
3. Returns `404 {"error": {"code": "not_found", ...}}` if the slice does not exist.
4. Merges slice-level and page-level warnings (deduplicated), enforces the `256 KiB` cap (truncating with a `partial` warning if ever exceeded), and records the event.
5. **Grader formatting invariant & `outline[].tokens`:** `/open` `content` should be either a **full Markdown table** (header row + `| --- |` separator, no lone pipe rows or `key: val | key: val`, no stray `|` in `Table:`/`Chart:`/`[Claim check:]` headers) **or** **plain prose with zero `|`**; `outline[].tokens` is informational and does **not** affect grading. Remaining stray-pipe paths are audited in [API_CONTRACT.md](API_CONTRACT.md#grader-content-formatting-rules-open--outlinetokens).

---

## Module Map

| File | Primary Responsibilities | Key Entry Points |
|---|---|---|
| `server.py` | FastAPI lifespan, route handlers, concurrency orchestration, byte-cap enforcement, internal X-Ray/health/corpus endpoints | `app`, `_run_find_pipeline`, `_build_page_analysis`, `main` |
| `engine/config.py` | Env-driven `Settings` dataclass loaded via `python-dotenv` | `settings`, `PROJECT_ROOT` |
| `engine/models.py` | Strict Pydantic v2 schemas for `agent-search/1`, redacted `Account.__repr__`, error & byte-cap helpers | `FindRequest`, `InspectRequest`, `OpenRequest`, `make_error`, `make_warning` |
| `engine/tokens.py` | Offline deterministic token estimator calibrated to subword ratios, sentence-safe truncation, char clipping | `estimate_tokens`, `estimate_json_tokens`, `truncate_to_tokens`, `clip_chars` |
| `engine/cache.py` | URL canonicalization, `LRUTTLCache`, `AccountKeyStore`, `EngineCache`, per-key `singleflight` | `canonicalize_url`, `AccountKeyStore`, `EngineCache` |
| `engine/record.py` | Recursive credential/secret redactor, async JSONL event & raw page recorder, summary reader for UI | `redact_value`, `FlightRecorder` |
| `engine/fetch.py` | Async `httpx` client, SSRF/redirect guards, locked/shell/reply-mismatch detector, embedded JSON, pagination, `source.search_url`, open-web provider cascade, offline replay | `validate_url`, `detect_locked_or_empty`, `Fetcher` |
| `engine/browser.py` | Lazily started warm async Playwright Chromium, loop-safe reset, account-isolated contexts, XHR JSON capture, optional same-origin form login, read-only Chart.js/Highcharts dump | `WarmBrowser`, `warm_browser` |
| `engine/safety.py` | `<style>` & inline CSS hidden-text stripping, comment removal, zero-width cleanup, prompt-injection vs quoted-attack distinction, UGC vs official provenance classifier | `sanitize_html`, `classify_provenance`, `provenance_title_prefix` |
| `engine/clean.py` | Fast `selectolax.lexbor` boilerplate removal preserving tables/headings, `trafilatura` prose fallback, contextual outbound link extractor | `extract_title`, `fast_strip_boilerplate`, `extract_main_prose`, `extract_links_with_context` |
| `engine/charts.py` | Balanced-brace JSON/JS parser (no `eval`), Chart.js/Highcharts/Plotly/Vega/ECharts table conversion, SVG `data-*`/title/aria/figcaption, linked CSV/JSON parser, SVG geometry interpolation | `extract_charts`, `parse_linked_dataset` |
| `engine/slice.py` | Full `analyze_page` pipeline, 2D `rowspan`/`colspan` grid expander, currency-cell merging, unit/caption/footnote attachment, standalone row slices, punctuation-free hard splitter, JSON slicing, deterministic `slice_id` | `analyze_page`, `PageAnalysis`, `PageSlice` |
| `engine/dates.py` | Natural-language date parser, `as_of`/latest/prior-edition query parser, conservative document date extractor, rule-event extractor & timeline resolver, freshness check, amendment link discovery | `parse_query_temporal`, `extract_document_date`, `extract_rule_events`, `resolve_timeline`, `check_freshness` |
| `engine/verify.py` | Claim-check query detection, rhetorical sentence role classifier (holding/argument/dissent/background/quotation), contrast-safe polarity evaluation, deciding sentence selection | `is_claim_check_query`, `classify_sentence_role`, `analyze_claim_support` |
| `engine/trust.py` | Quantitative/method/author evidence scoring, listicle/affiliate/keyword-stuffing penalties, 5-gram shingling dedup clustering, MMR diversification | `assess_evidence`, `deduplicate_indices`, `mmr_diversify` |
| `engine/rank.py` | Stopword-filtered BM25 + `BAAI/bge-small-en-v1.5` + RRF (`k=60`) + `cross-encoder/ms-marco-MiniLM-L-6-v2` + decoupled role-intent expansion + temporal/evidence/provenance adjustments | `tokenize_bm25`, `HybridRanker`, `ranker` |
| `engine/multihop.py` | Syntactic sub-question decomposition (non-LLM default + optional LLM hook), hop-link scoring, MMR + sub-question covering-set selection | `is_multihop_query`, `decompose_query`, `pick_hop_links`, `select_covering_set` |
| `engine/llm.py` | Optional `ENABLE_LLM=1` OpenAI-compatible chat JSON call capped at `4.0 s`; passive `<data>` wrapping; returns `None` when disabled/failing | `optional_llm_json` |

---

## Concurrency, Caching & Model Runtime

- **Async-first**: `httpx.AsyncClient` pools up to 32 connections (16 keepalive). `/find` bounds candidate fetches with `asyncio.Semaphore(5)`.
- **Playwright pooling**: One warm Chromium instance launches lazily on first render (or in a background lifespan task after startup), guarded by `asyncio.Semaphore(BROWSER_MAX_CONCURRENT)` (default `2`). Each request opens a fresh `BrowserContext` so cookies/storage never cross caller boundaries. Images, media, and fonts are aborted while CSS/JS/XHR remain active.
- **Singleflight deduplication**: Concurrent identical fetches (`("fetch", (acct_key, canonical_url), force_browser)`) share one in-flight task rather than hammering upstream.
- **Thread safety for ML**: `HybridRanker` serializes PyTorch inference under `threading.Lock` and runs off the event loop via `asyncio.to_thread`.
- **Why `ML_DEVICE=cpu` beats `mps` here**: Measured on Apple M5 (16 GB RAM, Python 3.12.16) for `BAAI/bge-small-en-v1.5` (33M params) + `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M params):
  - `cpu`: **`0.21 s`** load, **`44 ms`** (16 embeddings + 30 cross-encoder pairs).
  - `mps`: `0.39 s` load, `1,550 ms` (Metal dispatch overhead makes tiny batches **35× slower**).
  - Cold `server.py` TCP listen ready: **`3.69 s` – `4.33 s`** (well under the `30.0 s` startup gate).
  - Override anytime with `ML_DEVICE=mps` in `.env` if using larger models.
- **Offline model loading**: `ML_LOCAL_ONLY=1` prevents Hugging Face Hub network calls during startup.

---

## Security & Privacy Boundaries

- **Loopback bind only**: `server.py` always binds to `127.0.0.1`.
- **Outbound fetch validation (`engine/fetch.py:validate_url`)**: allows only `http://` and `https://`, blocks `169.254.169.254`, `metadata.google.internal`, link-local and multicast IP ranges. `ALLOW_LOOPBACK_FETCH=1` permits loopback only for local tests and `LOCAL_CORPUS_DIR` (`/_corpus/` additionally enforces `Path.relative_to` traversal protection).
- **Credential scoping**: `account.cookie` is scoped to the target request/origin. Form login in `engine/browser.py` submits `account.username` / `account.password` **only** when `urlsplit(account.login_url).hostname == urlsplit(url).hostname`.
- **Redaction**: `Account.__repr__` / `__str__` return `"Account(<redacted>)"`. `engine/record.py` drops `account` completely (replacing with `account_present: bool`), removes `Cookie`/`Set-Cookie`/`Authorization`/`X-API-Key` headers, masks `Bearer` tokens, and scrubs env values matching `API_KEY|TOKEN|SECRET|PASS_PRIVATE_KEY|RESUME|^EMAIL$`.
- **XSS-safe UI**: `ui/app.js` renders all untrusted remote strings via `textContent` / `document.createElement` — zero `innerHTML`, `outerHTML`, `document.write`, or `eval`.
- **No anti-bot bypassing**: When a public search endpoint returns a CAPTCHA/challenge, the engine stops and emits a warning rather than attempting to bypass it.
