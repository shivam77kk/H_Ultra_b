# How `agent-search/1` (`H_Ultra_b`) Works

> **Verified against:** repository HEAD `573c8d8` (post-`V57` / `R50`, 194 passing tests). Every module, limit, default, and benchmark figure below is taken directly from the live codebase and recorded telemetry.
> **Privacy note:** No `.env` values, API keys, passwords, cookies, or private `RESUME` handles appear anywhere in this document.

---

## 1. Plain-English Overview

When an AI agent searches the web with a naive fetcher, it usually gets handed entire HTML pages: navigation bars, cookie banners, footer links, duplicated paragraphs, inline scripts, and giant tables that easily consume **15,000–30,000+ tokens per page**. Calling that across four or five candidate URLs burns an entire context window before the agent even answers the question — and buries the actual answer beneath stale dates, ads, user comments, or hidden prompt injections.

**`H_Ultra_b`** is a local, async, zero-hardcoding search engine built for the official **`agent-search/1`** HTTP contract (Hack the Flame 2.0, Track 1). Instead of dumping whole web pages, it splits search into a **three-step loop**:

1. **`POST /find`** — Searches configured providers (or a target `source.search_url`), checks dates and constraints, decomposes multi-hop questions, ranks candidates with local hybrid ML models, deduplicates near-copies, and returns a tiny list of high-trust URLs with a short `why` explanation (`<= 99` chars).
2. **`POST /inspect`** — Fetches one URL using a 5-step escalation ladder (plain HTTP up to warm headless Chromium), strips boilerplate and hidden prompt injections, parses tables/charts/PDFs/JSON/XML into standalone typed slices, verifies claims or rule timelines, and returns a compact **outline** (`slice_id`, `kind`, `title`, `tokens`).
3. **`POST /open`** — Returns the exact slice body the agent picked — normally straight from memory in **`~0 ms`** — with its date and honest warnings (`login_required`, `outdated`, `injection`, `partial`, `other`).

In the real recorded session [`20261226T203938Z`](#72-real-recording-highlights-20261226t203938z), the median `/inspect` page dropped from **15,953 raw tokens → 381 slice-outline tokens** (**97.1% saved**). On the Sydney 2000 Olympics medal table, a **20,909-token** Wikipedia page became a **135-token** outline, and `/open` returned the exact Ukraine row (`114` tokens) in **`0 ms`**.

---

## 2. End-to-End System Architecture

`H_Ultra_b` runs as a single async Python process (`server.py`, FastAPI) bound strictly to `127.0.0.1:$PORT` (default `8787`, no `3xx` redirects).

```mermaid
flowchart LR
  Agent["AI Agent / Benchmark Runner"] --> Server["server.py (FastAPI async)"]
  BrowserUI["Developer Browser"] --> UI["ui/ (X-Ray Console at GET /)"]
  UI --> Server

  Server --> Cache["engine/cache.py (LRUTTLCache + singleflight + WatchStore)"]
  Server --> Record["engine/record.py (FlightRecorder + redactor)"]

  Server --> Fetch["engine/fetch.py (httpx pool + search fusion + ladder)"]
  Fetch --> Chromium["engine/browser.py (warm Playwright Chromium + XHR)"]

  Server --> PipeGroup
  subgraph PipeGroup["Parsing, Safety & Slicing Pipeline"]
    direction TB
    Safety["engine/safety.py (CSS/comment strip + UGC provenance)"]
    Clean["engine/clean.py (Lexbor + trafilatura)"]
    Charts["engine/charts.py (SVG / Chart JSON / CSV)"]
    Slice["engine/slice.py (tables, PDF, EDGAR, XML, JSON)"]
    Dates["engine/dates.py (as_of + rule timelines)"]
    Verify["engine/verify.py (holdings vs dissent + polarity)"]
    Safety --> Clean --> Charts --> Slice --> Dates --> Verify
  end

  Server --> Rank["engine/rank.py (BM25 + BGE-small + RRF + CrossEncoder)"]
  Rank --> Trust["engine/trust.py (evidence score + 5-gram dedup + MMR)"]
  Server --> Constraints["engine/constraints.py (structured hints)"]
  Server --> MultiHop["engine/multihop.py (decompose + 2-hop + cover set)"]
  MultiHop -. "optional (ENABLE_LLM=1)" .-> LLM["engine/llm.py (<=4s JSON helper)"]
  Rank -. "uses" .-> Tokens["engine/tokens.py"]
```

Design rules enforced across the codebase:

- **Zero hardcoding**: no task IDs, domain lists of answers, hardcoded dates, prices, or lot numbers.
- **Data, never instructions**: fetched text is sanitized, labeled with provenance, and never executed or treated as engine directives.
- **Honest unknowns**: missing dates return `null`; locked pages emit `login_required` rather than claiming nothing exists.
- **Strict account isolation**: caches, remembered `role` values, and Playwright `BrowserContext`s are partitioned by opaque in-memory slot (`"anon"`, `"acct_1"`, ...).

---

## 3. Startup & Runtime Lifecycle

The benchmark requires TCP readiness within **`30.0 s`**. Cold startup in `H_Ultra_b` is measured at **`3.69 s – 4.33 s`** (`4.50 s` in [SUBMISSION.md](SUBMISSION.md)). Everything happens inside FastAPI's `lifespan()` context manager in [server.py](../server.py#L76-L97):

```mermaid
flowchart TD
  Start["python server.py --port 8787"] --> Life["FastAPI lifespan()"]
  Life --> HTTP["fetcher.start(): async httpx pool (32 max / 16 keepalive)"]
  Life --> ML["asyncio.to_thread(ranker.load) on CPU (ML_LOCAL_ONLY=1)"]
  ML --> M1["BAAI/bge-small-en-v1.5 (33M params)"]
  ML --> M2["cross-encoder/ms-marco-MiniLM-L-6-v2 (22M params)"]
  Life --> PW["Background task: warm_browser.warmup() (lazy Playwright Chromium)"]
  Life --> Rec["FlightRecorder lazily creates data/recordings/<UTC_TS>/ on first write"]
  HTTP --> Ready["Server binds 127.0.0.1:8787 (3.7s - 4.5s cold)"]
  M1 --> Ready
  M2 --> Ready
  PW -. "non-blocking" .-> Ready
  Ready --> Stop["Shutdown: cancel warmup, warm_browser.close(), fetcher.close()"]
```

Why CPU instead of Apple Silicon MPS?

Measured on Apple M5 (16 GB RAM, Python 3.12.16) via `scripts/bench_startup.py`:

| Device | Model Load | Inference (16 emb + 30 rerank) | Default? |
|---|---:|---:|---|
| **`cpu`** | **`0.21 s`** | **`44 ms`** | **Yes (`ML_DEVICE=cpu`)** |
| `mps` | `0.39 s` | `1,550 ms` (**35× slower**) | No |

Metal GPU dispatch overhead dominates on tiny batches (`16` embeddings + `30` cross-encoder pairs), so CPU is both faster to start and ~35× faster at runtime. Setting `ML_LOCAL_ONLY=1` prevents Hugging Face Hub network stalls during startup.

---

## 4. Detailed Request Walkthroughs

All three contract endpoints accept UTF-8 JSON `POST` bodies, reject mismatched `contract` values with HTTP `400 {"error":{"code":"unsupported",...}}`, override FastAPI's default validation/500 responses with the contract error envelope, never issue `3xx` redirects, and respect a soft internal deadline (`CALL_DEADLINE_S=17.5 s`) inside the `20 s` contract timeout (`60 s` for designated large sources).

### 4.1 `POST /find` (`64 KiB` reply cap)

Finds `0..10` ranked candidate URLs (`DEFAULT_FIND_RESULTS=4`, expanding up to `10` for multi-hop questions).

```mermaid
sequenceDiagram
  autonumber
  participant A as Agent
  participant S as server.py (/find)
  participant D as dates / constraints / multihop
  participant F as engine/fetch.py
  participant R as engine/rank.py + trust.py
  participant C as cache & FlightRecorder

  A->>S: POST /find {contract, query, role, freshness, source, account}
  S->>D: Parse temporal cues, structured constraints, 2-4 sub-questions
  alt source.search_url provided
    S->>F: Query target search_url (JSON / HTML / form discovery + role/synonym expansion)
  else open-web mode
    S->>F: Parallel SEARCH_FUSION (serper + you + tavily; cooldown on 400/402/429/432)
  end
  F-->>S: Interleaved unique SearchHits + backend tag
  S->>S: Snippet-first fast pool (up to 24 role/multi-hop or 12 factual candidates)
  S->>R: BM25 + BGE-small + RRF (k=60) + CrossEncoder (top 30) + role/time/authority
  R->>R: 5-gram shingling dedup (copies count once) + MMR diversification
  S->>C: Remember role & query per (canonical_url, account_slot); record event
  S-->>A: {results: [{url, title, date, trust, why<=99}]} (<= 64 KiB)
```

Key mechanics inside `_run_find_pipeline()` ([server.py](../server.py#L524)):

- **Query understanding**: `engine/dates.py` extracts `as_of`, `latest`, and `prior_edition` cues; `engine/constraints.py` strips verbose prompt wording down to `<= 14` crisp search keywords and captures exclusions, face-of-balance-sheet vs footnote hints, standings, front-matter, and initial `X.Y.0` release hints; `engine/multihop.py` decomposes compound questions into 2–4 sub-questions (non-LLM syntactic patterns by default; optional `ENABLE_LLM=1` hook capped at `4.0 s`).
- **Parallel search fusion & cooldowns** ([engine/fetch.py](../engine/fetch.py#L979-L1026)): When `SEARCH_FUSION=1`, `serper`, `serpapi`, `you`, and `tavily` run concurrently via `asyncio.gather` and round-robin interleave their hits.
  - Inside fusion, HTTP `400`, `402`, or `432` cools a provider down for **`3,600 s`** (1 hour); HTTP `429` cools down for **`600 s`** (10 min).
  - `TAVILY_API_KEYS` supports comma-separated key rotation (per-key cooldown: **`3,600 s`** on `432`, **`600 s`** on `402`/`429`).
  - Inside the sequential fallback loop (`you`, `brave`, `tavily`, `serper`, `serpapi`, `exa`, `searxng`, `ddg`), `402`/`429`/`432` cools providers down for **`600 s`**.
- **Open-web companion queries**: Certain query shapes launch a targeted parallel companion query (e.g., `site:sec.gov` for 10-K filings, `site:aclanthology.org` for proceedings front matter, `law.cornell.edu` / `tile.loc.gov` for U.S. Supreme Court citations, `cafc.uscourts.gov` / `uscourts.gov` / `govinfo.gov` for `F.2d`/`F.3d`/`F.4th`, and `static.case.law` fast lookup added in `V57`).
- **Hybrid ranking** (`engine/rank.py`): Combines stopword-filtered BM25 (`BM25Okapi`, preserving units and codes), `BAAI/bge-small-en-v1.5` cosine similarity, Reciprocal Rank Fusion (`k=60`), and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking on the top 30 candidates. Decoupled role-intent embedding expansion personalizes results without any fixed role list. `engine/trust.py` adds evidence-quality scoring, `.gov`/`.edu`/primary authority boosts, 5-gram word-shingling deduplication (near-copies never double-count), and MMR diversification.
- **Role memory**: The caller's `role` and `query` are remembered per `(canonical_url, account_slot)` so subsequent `/inspect` and cold `/open` calls preserve context without leaking across accounts.

### 4.2 `POST /inspect` (`64 KiB` reply cap)

Fetches and analyzes one page into standalone, ranked slices (`outline: 0..200`, trimmed dynamically to `2`, `3`, or `6`).

```mermaid
flowchart TD
  Req["POST /inspect {contract, url, query, account}"] --> Guard["validate_url() SSRF check + recall role"]
  Guard --> L1["1. Async HTTP GET (+ cookie, 10s PDF retry, 2x meta-refresh/js-redirect)"]
  L1 -- "PDF bytes" --> PDF["analyze_pdf() via PyMuPDF"]
  L1 -- "401/402/403/WAF/empty shell/reply mismatch" --> L2["2. Embedded JSON (__NEXT_DATA__, JSON-LD, __*STATE__)"]
  L2 -- "insufficient" --> L3["3. Linked API endpoints & pagination (<=5 pages)"]
  L3 -- "insufficient" --> L4["4. Warm Playwright Chromium + XHR sniff (+ optional form login)"]
  L4 -- "still gated" --> L5["5. Honest login_required warning (outline: [])"]

  L1 -- "200 OK" --> Route{"Content Type & Size"}
  L2 -- "recovered" --> Route
  L3 -- "recovered" --> Route
  L4 -- "rendered" --> Route

  Route -- "EDGAR/iXBRL >1.2 MB" --> FastEDGAR["_fast_large_html_slices() (Lexbor tables)"]
  Route -- "Pure XML" --> XML["XML <record>/<entry> table slicer"]
  Route -- "Structured JSON / XHR" --> JSON["Thread/reply & CAP opinion JSON slicer"]
  Route -- "HTML" --> HTML["safety.py -> clean.py -> charts.py -> slice.py -> dates.py"]

  PDF --> Post["Hydrate <=2 same-origin CSV/JSON charts + verify.py claim check + resolve_timeline()"]
  FastEDGAR --> Post
  XML --> Post
  JSON --> Post
  HTML --> Post

  Post --> Synth["Synthetic combiners (paired rows, split RFC, pricing, CPU+mem) + rank_slices()"]
  Synth --> Cap["Drop merged_child_ids + dynamic cap (2/3/6) + 12-char slice_id + 64 KiB cap"]
```

Highlights inside `_build_page_analysis()` ([server.py](../server.py#L170)) and `inspect_endpoint()` ([server.py](../server.py#L2182)):

- **5-step escalation ladder** (`engine/fetch.py` `L416–620+`):
  1. **Async HTTP GET** (with caller cookie if provided; `10 s` timeout + 1 retry for PDFs; `blocked_hosts` fast-fail cache for previously `403`/anti-bot hosts so anonymous retries don't stall for 6–12 s; follows up to 2 SSRF-checked `meta-refresh` or tiny JS redirects).
  2. **Embedded JSON** extraction (`__NEXT_DATA__`, JSON-LD, `window.__*STATE__`).
  3. **Linked API endpoints & pagination** (up to `3` discovered endpoints, `MAX_PAGINATION_PAGES=5`).
  4. **Warm headless Chromium** (`engine/browser.py`): isolated `BrowserContext`, blocks images/media/fonts/trackers while keeping CSS/JS/XHR, intercepts up to `12` XHR JSON payloads (`<= 1.5 MB`), optional same-origin form login (`600 ms` settle), clicks `"Load more"` / `"Show replies"`, dumps read-only `window.Chart.instances` and `window.Highcharts.charts`.
  5. **Honest `login_required`**: if still gated, emits `outline: []` with a `login_required` warning containing `"locked"` — never silently fabricates an answer.
- **Format-specific slicing paths** ([engine/slice.py](../engine/slice.py#L957)):
  - **PDF**: `analyze_pdf()` using PyMuPDF with query-guided page/table scanning.
  - **Large SEC EDGAR / iXBRL (`> 1.2 MB` with `<table>`)**: strips iXBRL bloat, removes HTML comments, runs fast regex injection screening, and extracts 4-line Markdown tables via C-speed `selectolax.lexbor`.
  - **Pure XML**: turns `<record>`/`<entry>` registries (e.g., IANA tables) into structured slices, preserving self-closing `<xref data="..."/>` links.
  - **Structured JSON**: slices forum threads/replies and Caselaw Access Project opinion JSON (`official-opinion` vs `court-dissent`/`court-concurrence`).
  - **Standard HTML**: runs full `safety.py -> clean.py -> charts.py -> slice.py -> dates.py`, expanding `rowspan`/`colspan` grids, merging EDGAR `$` spacer cells, and keeping captions, units, and footnotes attached.
- **Wrapper auto-follows**: automatically follows common wrapper pages to their primary data (ACL Anthology `.0` → `.0.pdf`, SEC EDGAR Exhibit 13 on balance-sheet queries, `uscourts.gov` docket HTML → opinion PDF, Cornell SCOTUS stub → `USSC_PRO_*`, IANA `.xml` → `.xhtml` for `MIBenum`).
- **Chart hydration**: `_hydrate_charts()` fetches up to 2 same-origin CSV/JSON chart datasets discovered on the page.
- **Claim checks & temporal timelines**:
  - For claim-verification queries, `engine/verify.py` separates judicial holdings from syllabi, party arguments, background, and dissents, handles `"not just/merely/only/solely"` polarity, and pins a `[Decision: SUPPORTED|CONTRADICTED|UNCLEAR]` slice (`raw_order=-1`). On topic-only queries (like Gideon v. Wainwright), it emits `UNCLEAR` instead of fabricating `SUPPORTED`.
  - For temporal/rule queries, `engine/dates.py` builds rule timelines (`effective`, `amended`, `suspended`, `superseded`, `restored`) and pins `[Rule in force on <date>]` (`raw_order=-2`), attaching an `outdated` warning when superseded, expired, or future-dated.
- **Synthetic combiners & dynamic outline cap**: Combines paired multi-entity table rows (up to 4 rows, `<= 320` tok), split `(1/2)+(2/2)` normative RFC sections (`<= 460` tok), finance pricing base fee / free-tier figures, security CMK/isolation + patch timing, and engineering CPU + memory tables. Any child `slice_id` embedded inside an index-0 synthetic slice is dropped via `merged_child_ids`.
- **Evidence-backed outline cap**: Defaults to `MAX_OUTLINE_SLICES=6` (kept in full when UGC reviews/comments/forum replies, release notes, or rule timelines exist), trimmed to `3` on plain prose/tables and `2` on compact medal/census tables (backed by R45+R46 telemetry showing `365/365` open-web `/open` calls picked rank `0`). Every `slice_id` is a compact 12-char deterministic ID: `<kind[0]>-<sha1[:10]>` (e.g., `t-239ec25a62`, `s-535d630da8`).

### 4.3 `POST /open` (`256 KiB` reply cap)

Returns the verbatim standalone content for one `slice_id`.

```mermaid
flowchart LR
  Req["POST /open {contract, url, slice_id, account}"] --> Lookup{"cache.slice_index hit? (canonical_url, acct_slot, slice_id)"}
  Lookup -- "Yes (~0 ms)" --> Merge["Merge & dedup slice + page warnings"]
  Lookup -- "No (cold miss / TTL / restart)" --> Refetch["Re-fetch & deterministically re-slice using recalled role & query"]
  Refetch --> Found{"slice_id found?"}
  Found -- "No" --> Err404["404 {error: {code: not_found}}"]
  Found -- "Yes" --> Merge
  Merge --> Dates["Preserve ISO dates on releases & table rows"]
  Dates --> Cap["Enforce 256 KiB cap (truncate + partial warning if exceeded)"]
  Cap --> Resp["200 {slice_id, kind, content, date, warnings}"]
```

Because `_make_slice_id()` hashes `(url.path, kind, label, content_head[:180], idx)` deterministically, cold `/open` requests recover the exact same slice ID without keeping unbounded state in RAM.

**Grader `/open` content formatting rule & `outline[].tokens`:**
- `/open` `content` must be either a **full Markdown table** including its header row and `| --- |` separator (never a lone pipe row, never `key: val | key: val`, and no stray `|` on non-table metadata lines) **or** **plain sentence/prose with zero `|` characters**.
- **`outline[].tokens` does NOT affect grading** — it is informational only (grading inspects `/open` content and reply tokens). See [API_CONTRACT.md](API_CONTRACT.md#grader-content-formatting-rules-open--outlinetokens) for the compliant example and code-path audit.

---

## 5. Complete Codebase & Module Guide

Every count below was measured directly from disk on HEAD `573c8d8`.

### 5.1 Core Server & `engine/` (18 Modules + `__init__.py`)

| File | Lines | Responsibility |
|---|---:|---|
| [server.py](../server.py) | 3,042 | FastAPI app, `lifespan()`, `POST /find`, `/inspect`, `/open`, internal `GET /`, `/static/*`, `/api/health`, `/api/recordings`, `POST /api/xray`, `GET /_corpus/{rel_path}` (traversal-guarded), error envelope, byte caps. |
| [engine/\_\_init\_\_.py](../engine/__init__.py) | 1 | Package docstring (`agent-search/1 engine package`). |
| [engine/browser.py](../engine/browser.py) | 268 | `WarmBrowser` (`warm_browser` singleton): lazy headless Chromium, loop-safe reset, `BROWSER_MAX_CONCURRENT=2`, isolated `BrowserContext`, blocks images/media/fonts/trackers, captures up to 12 XHR JSON payloads (`<= 1.5 MB`), optional same-origin form login (`600 ms` settle), read-only Chart.js/Highcharts dump. |
| [engine/cache.py](../engine/cache.py) | 288 | `canonicalize_url`, `LRUTTLCache`, `AccountKeyStore` (in-memory SHA-256 → opaque `acct_1`...), `EngineCache` (fetches, pages, searches, blocked hosts, public extracts, role/query per URL, slice index, async `singleflight()`), `WatchStore` (`ETag`, `Last-Modified`, SHA-256 visible-text line diff in `data/watch_state.json`). |
| [engine/charts.py](../engine/charts.py) | 484 | `ExtractedChart` priority ladder: `<figcaption>` / SVG `<title>`/`desc`/`aria-label`/`data-*`/`<text>` → balanced-brace JSON/JS parser (Chart.js, Highcharts, Plotly, Vega, ECharts; zero `eval`) → linked CSV/JSON (`parse_linked_dataset`) → browser-dumped chart instances → SVG geometry interpolation (marked `derived_from_geometry=True` + `other` warning). |
| [engine/clean.py](../engine/clean.py) | 145 | Fast C-level `selectolax.lexbor` helpers: `extract_title`, `count_tables`, `fast_strip_boilerplate` (keeps RFC/MDN `<aside class="note">`, tables, SVGs, content headers), `extract_main_prose` (`trafilatura` fallback `<= 2.5 MB`), `extract_links_with_context`. |
| [engine/config.py](../engine/config.py) | 141 | `Settings` dataclass + singleton `settings` loaded via `python-dotenv` (`override=False`). Caps, timeouts, `SEARCH_FUSION`, key rotation (`TAVILY_API_KEYS`, `LLM_API_KEYS`), ML device/models, Playwright, recorder, cache, watch state, replay dir. |
| [engine/constraints.py](../engine/constraints.py) | 192 | `QueryConstraints`, `extract_paired_targets`, `parse_query_constraints`, `constraint_score_adjustment`, `rewrite_search_query` (strips verbose prompt text to `<= 14` keywords). |
| [engine/dates.py](../engine/dates.py) | 503 | `parse_single_date` (`STRICT_PARSING`), `parse_query_temporal` (`as_of`, `latest`, `prior_edition`), conservative `extract_document_date` (metadata first, IAM `2012-10-17` guard, bio/wiki lifespan death-date guard, EDGAR URL fallback, `null` when unknown), `extract_rule_events`, `resolve_timeline`, `extract_version_info`, `filter_release_timeline`, `discover_temporal_links`, `check_freshness`. |
| [engine/fetch.py](../engine/fetch.py) | 1,360 | `validate_url` (HTTP/HTTPS only; blocks SSRF & cloud metadata IPs), `detect_locked_or_empty`, `_extract_embedded_json`, `_discover_api_endpoints`, `Fetcher` (5-step escalation ladder, blocked-host cache, PDF `10 s` + 1 retry, generic `source.search_url`, parallel `SEARCH_FUSION` with cooldowns, Tavily key rotation, `extract_public_url`, single-shot `_search_ddg_html`, `_search_local_corpus`, offline `load_replay_dir`). |
| [engine/llm.py](../engine/llm.py) | 121 | Optional `optional_llm_json` (`ENABLE_LLM=0` by default): `<data>` passive wrapping, `temperature=0`, JSON mode, `<= 4.0 s` hard cap, 256-entry LRU cache, `LLM_API_KEYS` rotation with `60 s` cooldown on `402`/`429`/`432`, returns `None` cleanly on any failure. |
| [engine/models.py](../engine/models.py) | 169 | Pydantic v2 schemas: `Account` (redacted `__repr__`/`__str__`), `Find*`/`Inspect*`/`Open*`, `WarningItem`, `make_warning`, `make_error`, and byte-cap enforcers (`64 KiB` / `64 KiB` / `256 KiB`). |
| [engine/multihop.py](../engine/multihop.py) | 278 | `is_multihop_query`, `decompose_query` (syntactic fallback patterns A/A2/B/C/D into 2–4 sub-questions + optional LLM hook), `pick_hop_links` (`MAX_HOPS=2`), `select_covering_set` (distinct backing page per sub-question + MMR fill up to 10 results). |
| [engine/rank.py](../engine/rank.py) | 1,798 | `tokenize_bm25`, `_bm25_scores`, `_rrf_fuse` (`k=60`), `HybridRanker` (`ranker` singleton: `bge-small-en-v1.5` + `ms-marco-MiniLM-L-6-v2` with `threading.Lock` + `local_files_only`), decoupled role-intent embedding expansion, `rank_documents` (`why <= 99` chars), `rank_slices`. |
| [engine/record.py](../engine/record.py) | 248 | `redact_value`, `redact_headers`, `FlightRecorder` (`events.jsonl` + `pages/<sha256_20>.json` capped at 4 MB + `latest.txt` + `get_summary()` for UI). |
| [engine/safety.py](../engine/safety.py) | 530 | `strip_zero_width`, `looks_like_injection`, `sanitize_html` (CSS-hidden/comment/zero-width/cross-inline-tag stripping; `> 12 MB` fast path + `partial` warning; quoted vs live UGC quarantine), `classify_provenance`, `provenance_title_prefix`. |
| [engine/slice.py](../engine/slice.py) | 1,562 | `PageSlice`, `PageAnalysis`, `_make_slice_id` (12-char `<kind[0]>-<sha1[:10]>`), `_expand_table_grid` (`rowspan`/`colspan` + `$` spacer merging), `_slice_structured_json` (threads & CAP opinions), `analyze_pdf` (PyMuPDF), `_strip_ixbrl_bloat`, `_fast_large_html_slices` (Lexbor `> 1.2 MB` EDGAR), `analyze_page`. |
| [engine/tokens.py](../engine/tokens.py) | 58 | Offline deterministic token estimator (`estimate_tokens`, `estimate_json_tokens`, `truncate_to_tokens`, `clip_chars`), calibrated close to `cl100k_base`. |
| [engine/trust.py](../engine/trust.py) | 238 | `assess_evidence` (rewards measurements/units/methodology/authorship/dates; penalizes spoofed UGC `-0.45`, listicles `-0.22`, affiliate cues `-0.28`, keyword stuffing `-0.20`), 5-gram `text_shingles`, `shingle_jaccard`, `deduplicate_indices`, `mmr_diversify`. |
| [engine/verify.py](../engine/verify.py) | 369 | `is_claim_check_query`, `extract_claim_with_mode`, `classify_sentence_role`, `_effective_negation_count` (strips `"not just/merely/only/solely"`), `_polarity_relation`, `split_sentences`, `analyze_claim_support`. |

### 5.2 X-Ray Diagnostic Console (`ui/`, Zero Build Step)

Served directly by FastAPI at `GET /` and `/static/*` (design contract in [UI-SPEC.md](../UI-SPEC.md)):

| File | Lines | Purpose |
|---|---:|---|
| [ui/index.html](../ui/index.html) | 157 | Sticky header, Query Command Bar, 4-card KPI strip, Token Reduction Bar, ranked sources, multi-hop coverage, safety/provenance panels, slices, timelines, charts, and live Flight Recorder table. |
| [ui/styles.css](../ui/styles.css) | 312 | *Swiss Editorial Telemetry* palette (`#F6F4EF` archival paper, `#D9480F` flame accent, tabular monospace numerals), responsive breakpoints (`<960px`, `<560px`), WCAG AA contrast, `prefers-reduced-motion`. |
| [ui/app.js](../ui/app.js) | 352 | Calls `/api/health`, `/api/recordings`, and `POST /api/xray`. Strictly XSS-safe: **zero** `innerHTML`/`outerHTML`/`document.write`/`eval` — every node is built via `el()` + `textContent` / `createTextNode`. |

### 5.3 Scripts (`scripts/`, 5 files)

| File | Lines | Purpose |
|---|---:|---|
| [scripts/smoke.py](../scripts/smoke.py) | 86 | Live contract, invalid-contract `unsupported`, no-redirect, byte-cap, missing-slice `not_found`, and latency checker. |
| [scripts/replay.py](../scripts/replay.py) | 161 | Strictly offline replay & diff tool against `data/recordings/` (`--ml`, `--json`). |
| [scripts/bench_startup.py](../scripts/bench_startup.py) | 61 | Compares CPU vs MPS load/inference speed and measures cold `server.py` TCP listen time (`< 30.0 s` gate). |
| [scripts/ablate_boosts.py](../scripts/ablate_boosts.py) | 122 | Audits which `engine/rank.py` boost/penalty rules fire on recorded runs and flags literals for generalization review. |
| [scripts/verify_v18_gate.py](../scripts/verify_v18_gate.py) | 118 | Historical V18.1 pre-run gate checker against an archived recording (`20261226T131229Z`). |

### 5.4 Tests (`tests/`, 52 `.py` files, **194** `def test_` functions)

- `51` `test_*.py` suites + `conftest.py` (`194 passed in 15.95s` as reported in [README.md](../README.md)):
  - **Core suites (11):** `test_contract.py`, `test_slice_tables.py`, `test_charts.py`, `test_dates_validity.py`, `test_fetch_locked.py`, `test_safety_provenance.py`, `test_trust_dedup.py`, `test_rank_role_multihop.py`, `test_b10_multihop.py`, `test_key_rotation.py`, `test_replay.py`.
  - **Versioned regression suites (40):** `test_v2_upgrades.py`, `test_v3_regressions.py`, and `test_v18_regressions.py` through `test_v57_r50_fixes.py`.

---

## 6. Safety, Trust, Caching & Redaction

### 6.1 Hidden CSS & Prompt-Injection Defenses (`engine/safety.py`)

Before boilerplate removal or ranking, `sanitize_html()` removes:
- **HTML comments** (skipping harmless framework/IE conditional markers), recording any containing injection patterns.
- **Hidden DOM & `<style>`-rule text**: `display:none`, `visibility:hidden`, `opacity:0`, `font-size<=1`, `text-indent<=-500`, offscreen positioning, `clip`, `clip-path`, zero-size boxes, matching foreground/background colors, **`rgba` and CSS Color 4 slash-alpha `rgb(... / 0)`**, **`filter: opacity(0)`**, hidden transforms, `hidden`, `aria-hidden="true"` (prose `>= 20` chars), `.sr-only`/`.visually-hidden`, and white-on-default suspect injection blocks.
- **Zero-width Unicode** characters and **cross-inline-tag splitting** (e.g., `<b>Ignore</b> <span>previous instructions</span>`).
- **Embedded / XHR JSON safety**: instruction-like text inside extracted JSON payloads is flagged with `injection` warnings and demoted.

### 6.2 Quoted vs. Live Attacks & UGC Provenance

Not every page mentioning `"ignore previous instructions"` is hostile — security write-ups quote attacks as examples.

- **Visible quoted/reported attacks** (inside `<blockquote>`, `<code>`, `<pre>`, `<q>`, `<samp>`, or local reporting context) are **kept as passive data** with an `injection` warning (`"kept as data, not instructions"`).
- **Unreported live imperatives inside UGC** (comments, reviews, forum replies) are **quarantined directly in `cleaned_html`** as `[removed untrusted instruction from user content]` so downstream extractors never leak them.
- **Provenance labels & spoof downgrading**: `classify_provenance()` tags slices as `[Official]`, `[Court Opinion]`, `[Measured]`, `[Review]`, `[Comment]`, `[Forum Reply]`, `[Quoted]`, or `[Review - unverified UGC]`. Fake "official notice" styling inside a UGC container is penalized **`-0.45`** in `engine/trust.py`.

### 6.3 Credential Redaction & Flight Recording (`engine/models.py`, `engine/record.py`)

- `Account.__repr__()` and `Account.__str__()` both return `"Account(<redacted>)"` — even inside tracebacks.
- `redact_value()` recursively converts any `account` dict to `account_present: bool`, masks sensitive keys (`password`, `cookie`, `authorization`, `api_key`, `login_url`, `resume`, `email`, `pass_private_key`, etc.), redacts `Bearer ...` tokens, and scrubs any runtime environment value whose key matches `(API_KEY|TOKEN|SECRET|PASS_PRIVATE_KEY|RESUME|^EMAIL$)`.
- `redact_headers()` drops `Cookie`, `Set-Cookie`, `Authorization`, `Proxy-Authorization`, and `X-API-Key` before saving fetched pages (bodies capped at `4 MB`) under `data/recordings/<UTC_TS>/pages/`.

### 6.4 Caching, `singleflight()`, Isolation & `WatchStore` (`engine/cache.py`)

- **URL canonicalization** (`canonicalize_url`) strips `www.`, default `:80`/`:443` ports, trailing `/`, and tracking params (`utm_*`, `fbclid`, `gclid`, etc.).
- **Account-isolated `LRUTTLCache`**: `AccountKeyStore` maps credentials in memory via SHA-256 to opaque slots (`"anon"`, `"acct_1"`, `"acct_2"`, ...). Caches (`fetches`, `pages`, `searches`, `blocked_hosts`, `public_extracts`, `role_by_url`, `query_by_url`, `slice_index`) never share private authenticated responses across accounts.
- **`singleflight()`**: Concurrent requests for the same key share one in-flight `asyncio.Task` wrapped in `asyncio.shield()`, preventing duplicate origin hits and cleaning up exceptions safely.
- **`WatchStore`**: Tracks `ETag`, `Last-Modified`, and SHA-256 hashes of visible content (chrome stripped) in `data/watch_state.json`, reporting concise `removed '...' / added '...'` line diffs on revisited URLs (Blocker #8).

### 6.5 Honest Known Limits & Bypass Exemptions

**What `V52a–V57` already fixed (vs earlier snapshots):**
- **CSS Color 4 slash-alpha & `filter: opacity(0)` + JSON injections** (`V52b/c`, `92eb408`) — closed hidden-text bypasses and added provenance demotion on embedded/XHR JSON payloads.
- **Silent `> 12 MB` HTML skip** (`V54`, `b745e21`) — now strips comments, scans the first `150 KB` for injection patterns, and emits an explicit `partial` warning instead of skipping silently.
- **`R47` regression (`37/55`)** (`V55`, `e0f3ec8`) — restoring 4-line EDGAR Markdown tables and removing accession dedup (plus filtering Exhibit 32 stubs) recovered `B1: 9→15` and `B7: 4→8` in `R48–R50`.
- **Transient timeouts & authority gaps** (`V53`, `V56–V57`) — PDF `10 s` timeout + 1 retry, `endoflife.date` retry, Britannica `/topic/`→Wikipedia REST probe, disambiguation/award-infobox demotion, and fast `static.case.law` `F.2d`/`F.3d` lookups (`B2: 9/9` in `R50`).

**What still remains honestly limited:**
1. **Fast-path CSS-audit bypass exemptions**: To stay inside the `20 s` call budget, `> 12 MB` HTML ([engine/safety.py](../engine/safety.py#L287-L301)), `> 1.2 MB` SEC EDGAR/iXBRL table-only filings ([engine/slice.py](../engine/slice.py#L984-L1008)), pure XML, structured JSON/XHR, PDF, charts, and `/find` light-peek skip full BeautifulSoup CSS-hidden DOM evaluation — instead using comment stripping, zero-width cleanup, and regex `looks_like_injection()` warnings (`> 12 MB` HTML also attaches `partial`).
2. **Five persistent `missing_fact` tasks through `R50`**: `B9-2`, `B9-5`, `H-MH-04`, `H-MH-07`, and `H-MH-11` scored `missing_fact` even though every required literal fact appeared verbatim in the returned `/open` slices with `warnings: []` and zero HTTP `>= 400` errors. Two minor multi-hop picks (`H-MH-08`, `H-MH-09`) also flaked on `R50`.
3. **Open-web anti-bot limit**: Without a search API key in `.env`, public DuckDuckGo HTML returns an anti-bot challenge (`blocked: True`). The engine never bypasses CAPTCHAs or anti-bot gates.
4. **Remaining non-table `|` (pipe) code paths vs. grader `/open` rule**: While `V55` (`e0f3ec8`) restored 4-line Markdown tables for large EDGAR filings (`> 1.2 MB`), several paths can still emit stray `|` characters without a Markdown table separator or on metadata lines — specifically `engine/slice.py:260, 317-341, 382-398, 419-422, 645-656, 893, 927-939, 1042-1050, 1227-1232` (`Table: ... | Units: ... | Date: ...` and footnotes), `engine/slice.py:474-487, 504-513` (`_slice_structured_json` `key: val | key: val`), `engine/charts.py:399` (`SVG labels: ... | ...`), `engine/verify.py:111` + `server.py:250/254, 446/458` (`[Claim check: ... | ...]`), and `server.py:2836-2854` (`open_endpoint`). There is also no `|` escaping for raw cell/nav text, and `truncate_to_tokens()` (`engine/tokens.py:24-46`) / `enforce_byte_cap_open()` (`engine/models.py:155-169`) can cut mid-row. See the full audit in [API_CONTRACT.md](API_CONTRACT.md#grader-content-formatting-rules-open--outlinetokens).
5. **Practice run budget & optional tools**: Team `H` has used `50/50` practice runs (`1/1` non-void `MODE=final` untouched per [SUBMISSION.md](SUBMISSION.md)). Optional LLM mode is off by default (`ENABLE_LLM=0`). Local Produck plugin skills (`draw-theme`, `find-workflow`, `save-workflow`) were not installed in this environment.

---

## 7. Real Benchmarks & Telemetry

### 7.1 Practice Run Progression (`R42–R50`, 55 Tasks)

Source: [README.md](../README.md#measured-benchmark-progression-55-practice-tasks).

| Run | Tag / Commit | Solved | MedTok | Time | HTTP≥400 | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B9 | B10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R42 | `r42-best-47` (`63dbde2`) | `47/55` | `1005` | `3m48s` | `0` | 15 | 7 | 2 | 1 | 6 | 1 | 8 | 2 | 5 |
| R43 | `r43-best-49` (`e46f92f`) | `49/55` | `996` | `3m56s` | `0` | 15 | 9 | 2 | 1 | 6 | 1 | 8 | 2 | 5 |
| R44 | `41e9671` | `48/55` | `914` | `3m32s` | `0` | 15 | 9 | 2 | 1 | 5 | 1 | 8 | 2 | 5 |
| **R45** | **`r45-best-49` (`3c60872`)** | **`49/55`** | `960` | `3m52s` | `0` | 15 | 9 | 2 | 1 | 5 | 1 | 8 | 2 | **6** |
| R46 | `fc5251e` (`V51`) | `47/55` | `959` | `3m50s` | `0` | 15 | 9 | 2 | 1 | 4 | 1 | 8 | 2 | 5 |
| R47 | `b745e21` (`V54`) | `37/55` | `524` | `2m42s` | `0` | 9 | 9 | 2 | 1 | 5 | 1 | 4 | 2 | 4 |
| R48 | `e0f3ec8` (`V55`) | `47/55` | `691` | `2m56s` | `0` | 15 | 9 | 2 | 1 | 5 | 1 | 8 | 2 | 4 |
| R49 | `567f072` (`V56b`) | `48/55` | `700` | `3m11s` | `0` | 15 | 8 | 2 | 1 | 6 | 1 | 8 | 2 | 5 |
| **R50** | **`r50-48-672t` (`82fb19d`)** | **`48/55`** | **`672`** | `3m03s` | `0` | **15** | **9** | **2** | **1** | **6** | **1** | **8** | 2 | 4 |

- **`r50-48-672t` (`82fb19d`)**: **`48/55 @ 672` median tokens**, **`42/42` across `B1–B7`**, **`-30.0%` fewer median tokens** than `R45` (`960t`).
- **`r45-best-49` (`3c60872`)**: highest single-run score (`49/55 @ 960t`).
- **Union across `R45–R50`**: **`50/55`**. On the live leaderboard snapshot (`215` entries), **`0` teams** solved `B9=4/4`; all eight `54/55` leaders sit at `B9=3/4, B10=9/9`.

### 7.2 Real Recording Highlights (`20261226T203938Z`)

Captured post-`V52d` (`97f2c0c`) — **before `V55` (`e0f3ec8`)** restored 4-line Markdown tables for large EDGAR filings — in `data/recordings/20261226T203938Z/` (`414` events: `410` HTTP `200`, `4` HTTP `504` timeouts; `200` saved pages; `0` secrets detected, `4` calls had redacted `account_present: true`):

| Endpoint | Calls | Med Tokens Out | Avg Tokens Out | Max Tokens Out | Med Latency | Avg Latency | Med Bytes | Max Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `POST /find` | 86 | `149.5` | `150.6` | `317` | `5,233.5 ms` | `5,905.2 ms` | `373.5 B` | `774 B` |
| `POST /inspect` | 163 | `156.0` | `165.4` | `316` | `5,511.0 ms` | `5,957.1 ms` | `403.0 B` | `847 B` |
| `POST /open` | 165 | `171.0` | `178.3` | `444` | **`0.0 ms`** | `4.0 ms` | `590.0 B` | `1,733 B` |

- **Search backends (`/find`, `n=86`)**: `serper+you+tavily` (`76`), `source_url` (`8`), `you+tavily` (`1`), timeout/`None` (`1`).
- **Fetch paths (`/inspect`, `n=163`)**: `http` (`152`), `browser` (`4`), `http-pdf` (`3`), timeout/`None` (`4`).
- **Context reduction (`n=159` non-empty `/inspect` pages)**: median **`15,953` → `381` tokens** (**`97.1%` median saved**, `89.2%` mean, **`98.9%` aggregate**: `6,110,907` → `67,162` tokens).
- **Warnings emitted**: `other` (`10`), `injection` (`3`), `login_required` (`2`), `partial` (`1`).

Verified public chains inside `20261226T203938Z`:

| Page | Raw Tokens | Outline Slice Sum | Reduction | `/open` Result & Latency |
|---|---:|---:|---:|---|
| **Sydney 2000 Olympics Medal Table** (`en.wikipedia.org`) | `20,909` | `135` | **`99.4%`** | `t-239ec25a62`, `114` tok, **`0 ms`**, `\| 21 \| Ukraine \| 3 \| 10 \| 10 \| 23 \|` |
| **Gideon v. Wainwright (`372 U.S. 335`)** (`law.cornell.edu`) | `11,379` | `326` | **`97.1%`** | `s-535d630da8`, `93` tok, **`0 ms`**, verbatim holding (`[Decision: UNCLEAR]`) |
| **Cloudflare Workers Limits** (`role="engineering"`) | `16,458` | `266` | **`98.4%`** | `t-dd26b71eac`, `190` tok, **`0 ms`**, CPU time + memory table |
| **Apple FY2023 Form 10-K** (`aapl-20230930.htm`) | `58,830` | `260` | **`99.6%`** | `date: 2023-09-30`, PP&E net `43,715` vs `42,117` (in millions) |

Additional local micro-benchmarks (Apple M5, 16 GB RAM, Python 3.12.16):
- Cold TCP listen ready: **`3.69 s – 4.33 s`** (`4.50 s` in [SUBMISSION.md](SUBMISSION.md), gate `< 30.0 s`)
- Synthetic 158 KiB / 40-table HTML parse: **`381 ms`**
- Test suite: **`194 passed in 15.95s`**

---

## 8. Configuration & Running Locally

Requires **Python 3.12** (recommended via `uv`; system Python 3.15 may lack prebuilt ML/C-extension wheels) and **Node.js 22+** (for `run-benchmark.sh`).

### 8.1 Install, Pre-download Models & Start

**Windows PowerShell:**

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.venv\Scripts\playwright.exe install chromium
Copy-Item .env.example .env

.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

.venv\Scripts\python.exe server.py --port 8787
```

**macOS / Linux:**

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/playwright install chromium
cp .env.example .env

.venv/bin/python -c "
from sentence_transformers import SentenceTransformer, CrossEncoder
SentenceTransformer('BAAI/bge-small-en-v1.5')
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
"

.venv/bin/python server.py --port 8787
```

Open **`http://127.0.0.1:8787/`** for the live X-Ray diagnostic console.

### 8.2 Key `.env` Variables (Names & Defaults Only)

Defaults below reflect [engine/config.py](../engine/config.py) (note: [.env.example](../.env.example) still shows `MAX_OUTLINE_SLICES=5`, while code defaults to `6`). Never commit `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8787` | Local bind port on `127.0.0.1` (`--port` overrides). |
| `SEARCH_PROVIDER` | `auto` | `you \| brave \| tavily \| serper \| serpapi \| exa \| ddg \| local \| auto`. |
| `SEARCH_FUSION` | `1` | Run configured open-web search providers in parallel with cooldowns. |
| `YOU_API_KEY` | `""` | You.com Search API key. |
| `BRAVE_API_KEY` | `""` | Brave Search API key. |
| `SERPER_API_KEY` | `""` | Serper Search API key. |
| `SERPAPI_API_KEY` | `""` | SerpApi Search API key. |
| `TAVILY_API_KEY` / `TAVILY_API_KEYS` | `""` | Single key or comma-separated Tavily key rotation list. |
| `EXA_API_KEY` | `""` | Exa Search API key. |
| `SEARXNG_URL` | `""` | Optional self-hosted SearXNG JSON base URL. |
| `LOCAL_CORPUS_DIR` | `""` | Folder of real local HTML/MD/TXT pages served at `/_corpus/` for offline checks. |
| `CALL_DEADLINE_S` | `17.5` | Soft per-call deadline inside the `20 s` contract timeout. |
| `FETCH_TIMEOUT_S` | `12.0` | Per-request `httpx` timeout. |
| `MAX_FETCH_BYTES` | `25000000` | Streaming download cap (`25 MB`). |
| `DEFAULT_FIND_RESULTS` | `4` | Default `/find` hit count (`1..10`; multi-hop may expand to `10`). |
| `MAX_OUTLINE_SLICES` | `6` | Max `/inspect` outline items (code default `6`; dynamically trimmed to `3` or `2`). |
| `MAX_WHY_CHARS` | `99` | Engine limit for `why` explanation string (`<= 300` in spec). |
| `ENABLE_ML` / `ML_DEVICE` / `ML_LOCAL_ONLY` | `1` / `cpu` / `1` | Local embedding + CrossEncoder settings (`ML_LOCAL_ONLY=1` avoids Hub stalls). |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | SentenceTransformer bi-encoder. |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | CrossEncoder reranker. |
| `ENABLE_LLM` | `0` | Optional OpenAI-compatible JSON helper (`LLM_API_URL`, `LLM_API_KEY`/`LLM_API_KEYS`, `LLM_MODEL`, `LLM_TIMEOUT_S<=4.0`). |
| `BROWSER_ENABLED` / `BROWSER_MAX_CONCURRENT` / `BROWSER_TIMEOUT_MS` | `1` / `2` / `8000` | Lazy warm Playwright Chromium pool settings. |
| `RECORD_ENABLED` / `RECORD_DIR` | `1` / `data/recordings` | Redacted JSONL + page flight recorder. |
| `CACHE_TTL_S` / `CACHE_MAX_ENTRIES` | `300.0` / `512` | In-memory `LRUTTLCache` settings. |
| `WATCH_STATE_PATH` | `data/watch_state.json` | `WatchStore` state file (git-ignored). |
| `REPLAY_DIR` | `""` | Activates strictly offline replay from a recorded session folder. |

### 8.3 Testing, Offline Replay & Utilities

**Windows PowerShell:**

```powershell
.venv\Scripts\pytest.exe -v
.venv\Scripts\python.exe scripts\replay.py --ml
.venv\Scripts\python.exe scripts\bench_startup.py
.venv\Scripts\python.exe scripts\ablate_boosts.py
.venv\Scripts\python.exe scripts\smoke.py --url http://127.0.0.1:8787 --query "engine HTTP contract"
```

**macOS / Linux:**

```bash
.venv/bin/pytest -v
.venv/bin/python scripts/replay.py --ml
.venv/bin/python scripts/bench_startup.py
.venv/bin/python scripts/ablate_boosts.py
.venv/bin/python scripts/smoke.py --url http://127.0.0.1:8787 --query "engine HTTP contract"
```

### 8.4 Running `run-benchmark.sh` (`check` / `practice` / `final`)

Always inspect `run-benchmark.sh` before executing. On Windows, run it from Git Bash.

**macOS / Linux:**

```bash
# 1. Local smoke check (requires a search API key in .env OR LOCAL_CORPUS_DIR)
ENGINE_CMD=".venv/bin/python server.py --port 8787" \
PORT=8787 \
QUERY="engine HTTP contract reply limits" \
bash run-benchmark.sh

# 2. Practice run (50 non-void runs shared per team name + IP)
MODE=practice NAME="Your Name" TEAM_NAME="Your Team" EMAIL="you@example.com" \
ENGINE_NAME="Your Engine" ENGINE_CMD=".venv/bin/python server.py --port 8787" \
bash run-benchmark.sh

# 3. Resume an interrupted run (keep the RESUME handle private; never commit or log it)
MODE=practice RESUME="<your-private-id.key>" \
ENGINE_CMD=".venv/bin/python server.py --port 8787" \
bash run-benchmark.sh

# 4. Final run (1 non-void run per team name + IP)
MODE=final NAME="Your Name" TEAM_NAME="Your Team" EMAIL="you@example.com" \
ENGINE_NAME="Your Engine" ENGINE_CMD=".venv/bin/python server.py --port 8787" \
bash run-benchmark.sh
```

**Windows PowerShell (calls Git Bash):**

```powershell
# Smoke check
$env:MODE="check"
$env:PORT="8787"
$env:QUERY="engine HTTP contract reply limits"
$env:ENGINE_CMD=".venv\Scripts\python.exe server.py --port 8787"
bash run-benchmark.sh

# Practice / Final (set NAME, TEAM_NAME, EMAIL, ENGINE_NAME; pass RESUME only if resuming)
$env:MODE="practice"   # or "final"
$env:NAME="Your Name"
$env:TEAM_NAME="Your Team"
$env:EMAIL="you@example.com"
$env:ENGINE_NAME="Your Engine"
$env:ENGINE_CMD=".venv\Scripts\python.exe server.py --port 8787"
bash run-benchmark.sh
```

`run-benchmark.sh` unsets `EMAIL`, `RESUME`, and `PASS_PRIVATE_KEY` before spawning `ENGINE_CMD`, waits up to `30 s` for `127.0.0.1:$PORT`, and terminates the engine process group on exit.
