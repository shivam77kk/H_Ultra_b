# Operations & Developer Guide

## 1. Prerequisites & Setup

- **macOS (Apple Silicon) or Linux**
- **Python 3.11+** (use **3.12** via `uv` on macOS — system Python 3.15 may lack prebuilt ML/C-extension wheels)
- **Node.js 22+** (required by `run-benchmark.sh`)
- **Git**

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/playwright install chromium
cp .env.example .env
```

Pre-download the two local ranking models once (runtime defaults to `ML_LOCAL_ONLY=1` so server startup never stalls on Hugging Face Hub):

```bash
.venv/bin/python -c "
from sentence_transformers import SentenceTransformer, CrossEncoder
SentenceTransformer('BAAI/bge-small-en-v1.5')
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
"
```

---

## 2. Environment Configuration (`.env`)

All keys are read from environment or `.env` by `engine/config.py`. Never commit `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8787` | Listening port on `127.0.0.1` (`--port` CLI flag overrides). |
| `DEFAULT_FIND_RESULTS` | `4` | Target `/find` result count (`1..10`; multi-hop may expand up to `10`). |
| `MAX_OUTLINE_SLICES` | `6` | Maximum `/inspect` outline items (`1..200`; trimmed to `3` on non-UGC/non-release/non-rule pages, `2` on medal/census tables). |
| `MAX_WHY_CHARS` | `99` | Engine cap on `why` (`20..300`). |
| `CALL_DEADLINE_S` | `17.5` | Soft per-call deadline inside the `20 s` contract timeout. |
| `FETCH_TIMEOUT_S` | `12.0` | Per-request `httpx` timeout. |
| `MAX_FETCH_BYTES` | `25000000` | Streaming download cap per fetched page/PDF (`25 MB`). |
| `MAX_PAGINATION_PAGES` | `5` | Max linked API / pagination pages followed during locked-page recovery. |
| `MAX_HOPS` | `2` | Max contextual out-link hops during multi-hop `/find`. |
| `ALLOW_LOOPBACK_FETCH` | `1` | Allows `127.0.0.1`/`localhost` fetches (needed for pytest servers and `LOCAL_CORPUS_DIR`). Metadata IPs are always blocked. |
| `HTTP_USER_AGENT` | `H_Ultra_b/1.0 (https://github.com/shivam77kk/H_Ultra_b)` | Polite User-Agent header (override with a contact email in `.env` if needed for strict archives). |
| `SEARCH_PROVIDER` | `auto` | `you \| brave \| tavily \| serper \| serpapi \| exa \| ddg \| local \| auto`. |
| `SEARCH_FUSION` | `1` | Fuse multiple configured open-web search providers concurrently (`400`/`402`/`432` auto-cool `3600s`, `429` cools `600s`). |
| `YOU_API_KEY` | `""` | You.com Search API key (`source` omitted). |
| `BRAVE_API_KEY` | `""` | Brave Search API key. |
| `TAVILY_API_KEY` | `""` | Tavily Search API key (`TAVILY_API_KEYS` accepts comma-separated rotation list). |
| `SERPER_API_KEY` | `""` | Serper Search API key. |
| `SERPAPI_API_KEY` | `""` | SerpApi Search API key. |
| `EXA_API_KEY` | `""` | Exa Search API key. |
| `SEARXNG_URL` | `""` | Optional self-hosted SearXNG JSON search base URL. |
| `LOCAL_CORPUS_DIR` | `""` | Folder of real local `.html`/`.htm`/`.md`/`.txt` files served via `/_corpus/` for offline `MODE=check`. |
| `ENABLE_ML` | `1` | Enable local embedding + cross-encoder reranker (`0` = BM25 fallback). |
| `ML_DEVICE` | `cpu` | `cpu`, `mps`, or `auto`. `cpu` is 35× faster than `mps` on Apple M5 for these tiny models. |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Local SentenceTransformer model name. |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local CrossEncoder model name. |
| `ML_LOCAL_ONLY` | `1` | Prevent network fetches when loading models at startup. |
| `ENABLE_LLM` | `0` | Optional LLM refinement hook (`engine/llm.py`, disabled by default). |
| `LLM_API_URL` | `""` | OpenAI-compatible chat completions URL when `ENABLE_LLM=1`. |
| `LLM_API_KEY` | `""` | Bearer key for optional LLM. |
| `LLM_MODEL` | `""` | Model identifier for optional LLM. |
| `LLM_TIMEOUT_S` | `4.0` | Hard cap (clamped `<= 4.0 s`) for optional LLM calls. |
| `BROWSER_ENABLED` | `1` | Enable lazy warm async Playwright Chromium for JS shells & dynamic charts. |
| `BROWSER_MAX_CONCURRENT` | `2` | Max simultaneous Chromium pages. |
| `BROWSER_TIMEOUT_MS` | `8000` | Per-page browser timeout (capped `<= 10,000 ms`). |
| `RECORD_ENABLED` | `1` | Enable flight recorder under `RECORD_DIR`. |
| `RECORD_DIR` | `data/recordings` | Recorder directory (git-ignored). |
| `CACHE_TTL_S` | `300.0` | In-memory cache TTL in seconds. |
| `CACHE_MAX_ENTRIES` | `512` | LRU max entries per cache table. |
| `WATCH_STATE_PATH` | `data/watch_state.json` | Blocker #8 watched-page state (`ETag`, `Last-Modified`, SHA-256, line diff; git-ignored). |
| `REPLAY_DIR` | `""` | Enables strictly offline replay against a recorded session directory. |

> **Open-web search fallback note:** Public DuckDuckGo HTML returns an anti-bot challenge (`blocked: True`) in this environment and is not bypassed. Configure a search API key in `.env` for open-web tasks that omit `source.search_url`.

---

## 3. Running the Server & X-Ray Console

```bash
.venv/bin/python server.py --port 8787
```

- API endpoints: `POST /find`, `POST /inspect`, `POST /open`
- X-Ray console: `http://127.0.0.1:8787/`
  - Enter a **Query** (plus optional **Role**, **Direct URL**, or **`source.search_url`**).
  - Click any ranked source to inspect it directly.
  - Inspect full-page vs selected slice tokens, escalation trace, stripped hidden text, quoted untrusted warnings, temporal rule timeline, extracted chart tables, multi-hop coverage, and live flight-recorder telemetry.

---

## 4. Running `run-benchmark.sh`

Always download and inspect `https://hack.produck.dev/flame/run-benchmark.sh` before running it.

```bash
# Local smoke check (requires a search API key in .env OR LOCAL_CORPUS_DIR)
ENGINE_CMD=".venv/bin/python server.py --port 8787" \
PORT=8787 \
QUERY="engine HTTP contract reply limits" \
bash run-benchmark.sh
# Expected last line: Engine smoke check passed.

# Practice run (50 non-void runs per team name + IP)
MODE=practice \
NAME="Your Name" TEAM_NAME="Your Team" EMAIL="you@example.com" \
ENGINE_NAME="Your Engine" \
ENGINE_CMD=".venv/bin/python server.py --port 8787" \
bash run-benchmark.sh

# Resume an interrupted run (keep the id.key handle private!)
MODE=practice RESUME="id.key" \
ENGINE_CMD=".venv/bin/python server.py --port 8787" \
bash run-benchmark.sh

# Final run (1 non-void run; opens Dec 26 at 12:30 UTC / 18:00 IST)
MODE=final \
NAME="Your Name" TEAM_NAME="Your Team" EMAIL="you@example.com" \
ENGINE_NAME="Your Engine" \
ENGINE_CMD=".venv/bin/python server.py --port 8787" \
bash run-benchmark.sh
```

`run-benchmark.sh` unsets `EMAIL`, `RESUME`, and `PASS_PRIVATE_KEY` before spawning `ENGINE_CMD`, waits up to `30 s` for `127.0.0.1:$PORT`, and kills the engine process group on exit.

---

## 5. Flight Recorder & Offline Replay

Every live run writes a session directory under `data/recordings/<YYYYMMDDTHHMMSSZ>/` (git-ignored):

```
data/recordings/
  latest.txt                # points to the most recent session ID
  20261226T085340Z/
    events.jsonl            # endpoint, status, elapsed_ms, tokens_out, bytes_out, redacted request/response, meta
    pages/<sha256_20>.json  # URL, status, redacted headers, fetch_via, escalation trace, body (capped at 4 MB)
```

Replay any session **strictly offline** (zero network requests) and diff ranks, slices, warnings, dates, and token counts:

```bash
.venv/bin/python scripts/replay.py                         # latest session, BM25
.venv/bin/python scripts/replay.py --ml                    # latest session, full ML ranker
.venv/bin/python scripts/replay.py data/recordings/<id>    # specific session
.venv/bin/python scripts/replay.py --json                  # machine-readable diff
```

---

## 6. Verification & Diagnostic Scripts

```bash
# Full unit + integration test suite (ephemeral loopback servers + Chromium + offline replay)
.venv/bin/pytest -v

# Benchmark MPS vs CPU local model load/inference and cold server.py listen time (<30s gate)
.venv/bin/python scripts/bench_startup.py

# Live contract, byte-cap, redirect, error-code, and latency smoke check
.venv/bin/python scripts/smoke.py --url http://127.0.0.1:8787 --query "your query"
```

---

## 7. Post-Practice-Run Debug Loop

After each practice run (`solved N of M` + per-blocker scores):

1. Select the failing blocker class with the most unsolved tasks.
2. Inspect `data/recordings/<latest>/events.jsonl` and `pages/` to find the real root cause (check `meta.backend`, `meta.candidates_found`, `fetch_via`, `escalation_trace`, `warnings`, `full_page_tokens` vs `outline_slice_tokens`).
3. Audit `/open` `response.content` formatting: confirm every table slice has a full Markdown table (`header` + `| --- |` + rows) with zero stray `|` on non-table metadata lines (`Table: ... | Units: ... | Date: ...`, `key: val | key: val`, `[Claim check: ... | ...]`), and every prose slice has zero `|`. Note that `outline[].tokens` does **not** affect grading. (Baseline reference: pre-`V55` recording `20261226T203938Z` had `165` `/open` calls — `13` clean Markdown tables, `16` Markdown tables with stray `Table: ... | Date: ...` lines, `15` non-table `|` responses incl. `14` pre-`V55` EDGAR rows + `1` nav-bar prose leak, and `121` zero-`|` plain-text slices.)
4. Write a **general** fix (never hardcode a domain, task ID, date, lot number, or answer).
5. Add a targeted regression test under `tests/`.
6. Run `.venv/bin/pytest -v` and `.venv/bin/python scripts/replay.py --ml` across all recorded sessions.
7. Report what changed, token deltas, and any potential regressions before running the next practice attempt.
