# agent-search/1 Engine — Hack the Flame 2.0 (Track 1)

A local, async, zero-hardcoding search engine built for AI agents under the official `agent-search/1` HTTP contract. Priority order: **(1) tasks solved, (2) fewer tokens, (3) demo polish**.

## Quickstart

Requires **Python 3.12** (installed via `uv` — note system Python 3.15 may lack prebuilt ML/C-extension wheels) and **Node.js 22+** (for `run-benchmark.sh`).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/playwright install chromium
cp .env.example .env
```

Pre-download the two small local ranking models once (runtime loads with `ML_LOCAL_ONLY=1` so startup never stalls on the network):

```bash
.venv/bin/python -c "
from sentence_transformers import SentenceTransformer, CrossEncoder
SentenceTransformer('BAAI/bge-small-en-v1.5')
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
"
```

Start the server (listens strictly on `127.0.0.1:$PORT`, default `8787`, no redirects):

```bash
.venv/bin/python server.py --port 8787
```

Open the live X-Ray console at `http://127.0.0.1:8787/`.

## Running the Official Benchmark Script

```bash
# macOS / Linux — local smoke check (configure a search API key in .env OR LOCAL_CORPUS_DIR)
ENGINE_CMD=".venv/bin/python server.py --port 8787" \
PORT=8787 \
QUERY="engine HTTP contract reply limits" \
bash run-benchmark.sh

# Practice run
MODE=practice NAME="Your Name" TEAM_NAME="Your Team" EMAIL="you@example.com" \
ENGINE_NAME="Your Engine" ENGINE_CMD=".venv/bin/python server.py --port 8787" \
bash run-benchmark.sh
```

```powershell
# Windows PowerShell (Git Bash required for run-benchmark.sh)
$env:MODE="check"
$env:PORT="8787"
$env:ENGINE_CMD=".venv\Scripts\python.exe server.py --port 8787"
bash run-benchmark.sh
```

> **Note on open-web search (`source` omitted)**: Public DuckDuckGo HTML returns an anti-bot challenge from this environment (`blocked: True`). The engine never bypasses CAPTCHAs/anti-bot gates. Set one or more of `YOU_API_KEY`, `BRAVE_API_KEY`, `TAVILY_API_KEY` (or comma-separated `TAVILY_API_KEYS`), `SERPER_API_KEY`, `SERPAPI_API_KEY`, or `EXA_API_KEY` in `.env` (`SEARCH_FUSION=1` fuses configured providers concurrently with cooldown on `400`/`402`/`429`/`432`), or use `LOCAL_CORPUS_DIR` for offline smoke checks.

## Architecture

| Module | Purpose |
|---|---|
| `server.py` | FastAPI async server (`POST /find`, `/inspect`, `/open`, plus internal `GET /`, `/api/health`, `/api/xray`, `/api/recordings`, `/_corpus/*`). Enforces `agent-search/1`, byte caps (`64 KiB` / `64 KiB` / `256 KiB`), outer timeouts, no redirects, structured `{error:{code,message}}`. |
| `engine/fetch.py` | Async `httpx` pool, SSRF/redirect guards, generic `source.search_url` (JSON/HTML/form discovery), multi-provider search fusion with `400`/`402`/`429`/`432` cooldown, locked/empty-shell/reply-mismatch detection, embedded JSON & API pagination recovery. |
| `engine/browser.py` | One lazily-started warm async Playwright Chromium instance with account-isolated `BrowserContext`s, XHR JSON interception, optional same-origin form login, and read-only Chart.js/Highcharts inspection. |
| `engine/safety.py` | Strips CSS-hidden text (`display:none`, `visibility`, `opacity:0`, CSS Color 4 slash-alpha `rgb(... / 0)`, `filter: opacity(0)`, zero-size, offscreen, `clip`, `clip-path`, same fg/bg, `hidden`, `aria-hidden`, HTML comments, zero-width unicode) from ranking while preserving **visible quoted/reported attacks** as data with warnings. Labels UGC provenance (`[Review]`, `[Comment]`, `[Forum Reply]`) and flags/demotes instruction-like text inside embedded/XHR JSON. |
| `engine/clean.py` | Fast C-level `selectolax.lexbor` boilerplate stripping keeping tables/charts intact, with `trafilatura` fallback for prose-only articles. |
| `engine/charts.py` | Priority ladder: `<figcaption>` / SVG `<title>`/`aria-label`/`<text>`/`data-*` → script chart config JSON (Chart.js, Highcharts, Plotly, Vega, ECharts; safe brace matching, zero `eval`) → linked CSV/JSON → browser instances → SVG geometry interpolation (always marked `derived`). |
| `engine/slice.py` | Expands `rowspan`/`colspan`, merges EDGAR-style `$` spacer cells, preserves captions/units/footnotes, emits compact standalone per-row slices (`key: val` without repeated Markdown separator rows on large HTML), parses Caselaw Access Project opinion JSON (`official-opinion` vs `court-dissent`/`court-concurrence`), PyMuPDF query-guided PDF scanning, compact 12-char deterministic `slice_id` (`<kind>-<sha1_10>`). |
| `engine/constraints.py` | Extracts structured query constraints (entity/metric/year/edition/unit hints) to guide ranking and slicing. |
| `engine/dates.py` | Query as-of date & edition parsing, conservative document date extraction (structured metadata first; returns `null` when unknown), rule-transition extractor (`effective`, `amended`, `suspended`, `superseded`, `restored`, `future`), timeline resolver, and amendment/edition link discovery. |
| `engine/verify.py` | Separates holdings/decisions from party arguments, dissents, background, and citations. Evaluates claim polarity (handling `"not just"` contrast clauses) and pins the deciding sentence slice first. |
| `engine/trust.py` | Rewards measured numbers with units, methodology, primary authorship, and dates; penalizes listicles, affiliate cues, keyword stuffing. 5-gram word shingling deduplication (copies count once) + MMR diversification. |
| `engine/rank.py` | Hybrid BM25 (stopword-filtered, unit/code-preserving) + `BAAI/bge-small-en-v1.5` + RRF (`k=60`) + `cross-encoder/ms-marco-MiniLM-L-6-v2` on top candidates + decoupled role-intent embedding expansion (zero fixed role list). `why <= 99 chars`. |
| `engine/multihop.py` | Syntactic sub-question decomposition (non-LLM path; optional `ENABLE_LLM=1` 4 s timeout), contextual link following up to 2 hops, MMR + sub-question coverage set selection. |
| `engine/cache.py` | TTL/LRU cache and singleflight locks isolated by `(canonical_url, account_slot)`. Remembers `role` per URL scoped strictly to caller's account. |
| `engine/record.py` | Flight recorder writing redacted JSONL telemetry + raw responses to `data/recordings/` (git-ignored). **Never logs `account` fields** (`username`, `password`, `login_url`, `cookie`), cookies, Authorization headers, or API keys. |
| `ui/` | Plain HTML/CSS/JS X-Ray console at `GET /` (zero build step, zero mock data, XSS-safe `textContent` rendering). |
| `scripts/replay.py` | Strictly offline replay & diff tool against `data/recordings/`. |
| `scripts/ablate_boosts.py` | Replay-based ranking boost ablation checker. |
| `scripts/bench_startup.py` | Measures MPS vs CPU model load/inference and cold `server.py` listen time (`< 30 s` gate). |
| `scripts/smoke.py` | Contract, byte-cap, error-code, and latency checker. |

## Measured Benchmark Progression (55 Practice Tasks)

| Run | Tag / Commit | Solved | MedTok | Time | HTTP≥400 | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B9 | B10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R42 | `r42-best-47` (`63dbde2`) | `47/55` | `1005` | `3m48s` | `0` | 15 | 7 | 2 | 1 | 6 | 1 | 8 | 2 | 5 |
| R43 | `r43-best-49` (`e46f92f`) | `49/55` | `996` | `3m56s` | `0` | 15 | **9** | 2 | 1 | 6 | 1 | 8 | 2 | 5 |
| R44 | `41e9671` | `48/55` | `914` | `3m32s` | `0` | 15 | 9 | 2 | 1 | 5 | 1 | 8 | 2 | 5 |
| **R45** | **`r45-best-49` (`3c60872`)** | **`49/55`** | **`960`** | `3m52s` | `0` | 15 | **9** | 2 | 1 | 5 | 1 | 8 | 2 | **6** |
| R46 | `fc5251e` | `47/55` | `959` | `3m50s` | `0` | 15 | 9 | 2 | 1 | 4 | 1 | 8 | 2 | 5 |

- **Union across R43–R46**: `50/55` (`A2-05`, `A2-08`, `H-MH-09`, `H-MH-02`, and `H-MH-12` all stabilized `PASS`).
- **Live leaderboard snapshot** (`198` entries on `bench.hack.produck.dev/v1/leaderboard/flame`): `0` teams solved `B9=4/4`; all eight `54/55` entries sit at `B9=3/4, B10=9/9`.
- **Post-R46 offline improvements (`V52a`–`V52d`, not yet submitted as R47)**:
  - `V52a` (`ad87713`): raised front-matter acceptance-count ranking, demoted `<product>-cms` docs on LTS queries, deduped short PEP / ACL volume-wrapper URLs.
  - `V52b+V52c` (`92eb408`): compact 2-line large-HTML table rows (offline R45 `/inspect` saved `50–127` tok/table), general `exact_release_match`/structural single-doc `limit=1` + SEC EDGAR accession dedup, CSS Color 4 slash-alpha + `filter: opacity(0)` stripping, embedded/XHR JSON injection warning + provenance demotion.
  - `V52d`: compact 12-char `slice_id` (`<kind>-<sha1_10>`) and evidence-backed `/inspect` outline cap (`3` on non-UGC/non-release-notes/non-rule-timeline pages, `6` preserved when reviews/comments/forum-replies/release notes/rule timelines exist — backed by R45+R46 telemetry showing `365/365` open-web `/open` calls picked rank `0`).

## Measured Local Benchmarks (Apple M5, 16 GB RAM, Python 3.12.16)

| Metric | Measured Result | Limit / Target |
|---|---|---|
| `BAAI/bge-small-en-v1.5` + `ms-marco-MiniLM-L-6-v2` load + infer (CPU) | `0.21s` load / `44ms` (16 emb + 30 rerank) | `< 30s` |
| Same models on Apple Silicon MPS | `0.39s` load / `1550ms` (35× slower on tiny models) | Defaulted to `ML_DEVICE=cpu` |
| Cold `server.py` TCP listen ready | `3.69s`–`4.33s` (ML loaded + warmed) | `30.0s` |
| Synthetic 158 KiB / 40-table HTML parse | `381ms` | `< 20s` call budget |
| Real `hack.produck.dev/flame/benchmark` slice reduction | `30,617` → `938` tokens (**96.9% saved**, max slice `266` tok) | Minimal tokens |
| Unit & integration tests (`pytest`) | `180 passed` (contract, classes 1–10, PDF tables, iXBRL 1.2 MB+, CAP opinion JSON, role/multihop, safety, token caps, replay) | All passing |

## Spec Reconciliations & Known Limits

1. **`account` logging**: Official benchmark guide documents `{username, password, login_url, cookie}` and mandates **"do not log it."** We never log or persist any `account` field value.
2. **Warning codes**: Contract limits `warnings[].code` to `{login_required, not_found, outdated, injection, partial, other}`. Locked pages emit `login_required` with `"locked"` in `detail`.
3. **Open-web search**: Without an API key in `.env`, DuckDuckGo HTML returns an anti-bot challenge and yields 0 hits with an honest warning. Configure a search API key for open-web benchmark tasks.
4. **Persistent `missing_fact` gap**: Five tasks (`B9-2`, `B9-5`, `H-MH-04`, `H-MH-07`, `H-MH-11`) continued to score `missing_fact` in R46 even though every required literal fact was verified verbatim in the returned `/open` slices with `warnings: []` and zero HTTP≥400 errors.
5. **Security boundary note**: Very large HTML documents bypass full BeautifulSoup CSS-hidden sanitization above size cutoffs to stay inside the `20 s` deadline (fast Lexbor table/prose parsing runs instead).
6. **Produck status**: `draw-theme` brief, `find-workflow`, and `save-workflow` skills were not installed locally in this environment (and `agentic.tryproduck.com/hackathon/flame` is auth-gated). Build verification relied on the public benchmark spec, `run-benchmark.sh`, `pytest`, offline replay, and live local checks.
7. **Optional LLM**: Disabled by default (`ENABLE_LLM=0`). Full non-LLM path executes all features.

## Documentation

Full technical guides live in [`docs/`](docs/README.md):

- [Architecture & Request Lifecycles](docs/ARCHITECTURE.md) — Mermaid diagrams, module map, caching/singleflight, Apple M5 CPU-vs-MPS rationale, security boundaries.
- [API Contract (`agent-search/1`)](docs/API_CONTRACT.md) — exact schemas, byte/time caps, warning & error enums, `account` redaction, internal endpoints.
- [Failure Classes & General Solutions](docs/FAILURE_CLASSES.md) — how classes `1, 2, 3, 4, 5, 6, 7, 9, 10` are handled and tested.
- [Operations & Developer Guide](docs/OPERATIONS.md) — full `.env` reference, `run-benchmark.sh`, flight recorder, offline replay, debug loop.

## Testing & Verification

```bash
.venv/bin/pytest -v
.venv/bin/python scripts/bench_startup.py
.venv/bin/python scripts/replay.py
```
