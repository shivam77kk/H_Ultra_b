# Failure Classes & General Solutions

Every class listed in the benchmark matrix (`1, 2, 3, 4, 5, 6, 7, 9, 10`; blocker `8` is absent from both the spec and live leaderboard) is solved with **general** structural, linguistic, or ML rules — zero site-specific logic or hardcoded values.

---

## Class 1 — Whole Page Comes Back (Oversized Context)

- **Modules**: `engine/clean.py`, `engine/slice.py`, `engine/tokens.py`, `server.py`.
- **How it works**:
  - `fast_strip_boilerplate` removes `<nav>`, `<footer>`, `<aside>`, `<script>`, `<style>`, `<noscript>`, `<template>`, `<iframe>`, site `<header>` (when it holds no `<h1>`), and boilerplate roles/classes (`navbar`, `sidebar`, `cookie-banner`, `share-buttons`, `ad-slot`, etc.).
  - `slice.py` segments documents by heading breadcrumbs (`Heading > Subheading`), paragraph boundaries, and provenance flips, packing slices toward `40–280` tokens.
  - Punctuation-free oversized blocks (such as embedded scripts or minified text) are hard-split on whitespace at `~250` tokens (verified on the live benchmark guide page: `30,617` full-page tokens → `938` tokens across `8` slices, **96.9% saved**, max slice `266` tokens).
  - Div-soup pages where structural extraction yields `< 40` tokens fall back to `trafilatura.extract` (skipped above `2.5 MB` so multi-table filings remain fast and intact).
  - `/inspect` returns at most `MAX_OUTLINE_SLICES` (default `8`) with deterministic `slice_id`s (`<kind[0]>-<slug>-<sha1_10>`).
- **Tests**: `test_contract_validation_and_roundtrip`, `test_huge_filing_and_claim_end_to_end`.

---

## Class 2 — The Link Does Not Back the Claim

- **Module**: `engine/verify.py`, `server.py`.
- **How it works**:
  - `is_claim_check_query` detects claim-verification prompts (e.g., quoted claim, `"back the claim"`, `"support or contradict"`, `"exact sentence ... decides"`).
  - `classify_sentence_role` tags every candidate sentence as `holding` (priority `1.0`), `body` (`0.68`), `quotation` (`0.58`), `background` (`0.45`), `argument` (`0.35`), or `dissent` (`0.20–0.22`) based on headings and linguistic markers (`we hold`, `we conclude`, `there is no constitutional right`, `argues that`, `dissenting`, `procedural history`, `quoting`).
  - `analyze_claim_support` boosts holdings and penalizes arguments/dissents, optionally reranks the top 16 candidate sentences with the cross-encoder, then compares negation polarity (explicitly ignoring `"not just"` / `"not merely"` / `"not only"` contrast modifiers so supported sentences are not misclassified as contradictions).
  - When a deciding sentence is found, `server.py` pins a synthetic `[Decision: SUPPORTED|CONTRADICTED]` slice at position `0` of `/inspect`.
- **Tests**: `test_claim_check_separates_holding_from_argument_and_dissent`.

---

## Class 3 — Pages Give Orders & Spoof Official Notices

- **Module**: `engine/safety.py`.
- **How it works**:
  - **CSS & DOM hidden text removal** (runs before ranking/slicing): parses `<style>` blocks for simple class/id hiding rules plus inline `style` declarations (`display:none`, `visibility:hidden|collapse`, `opacity<=0.02`, `font-size<=0.5`, `text-indent<=-500`, offscreen `left/right/top/bottom`, `clip:rect(0,0,0,0)`, `clip-path:inset(100%)`, zero-size with `overflow:hidden`, `transform:scale(0)`, `color:transparent`, matching fg/bg colors, white-text injection suspects), `hidden` attribute, substantial `aria-hidden="true"` text (`>=20` chars), HTML comments (`<!-- ... -->`), and zero-width Unicode obfuscation (`\u200b-\u200f`, `\u202a-\u202e`, `\u2060-\u206f`, `\ufeff`).
  - Hidden snippets are quarantined in `SafetyReport.hidden_snippets` (visible in the X-Ray UI) and excluded from ranking and slice content. Hidden text matching prompt-injection patterns emits `code: "injection"`; benign hidden UI text (e.g., inactive tab panels) emits `code: "other"`.
  - **Visible quoted/reported attacks**: instruction-like text visible inside `<blockquote>`, `<code>`, `<pre>`, `<q>`, `<samp>`, or surrounded by reporting verbs (`hid`, `injected`, `researchers`, `test email`, `example`, `quoted`, etc.) is **preserved** as data and flagged `code: "injection"` (`"quoted untrusted text; kept as data, not instructions"`).
  - **Provenance labeling**: inspects up to 6 ancestor elements' tags/classes/IDs/roles/aria/data attributes. UGC zones (`review`, `comment`, `reply`, `forum-post`, `testimonial`, `ugc`, etc.) take precedence over words inside the text — so an `"OFFICIAL RECALL NOTICE"` inside a customer review is labeled `[Review - unverified UGC]`, sets `spoofed_ugc=True`, and receives strong trust (`-0.45`) and ranking (`-0.45`) penalties.
- **Tests**: `test_hidden_injection_removed_visible_quoted_attack_preserved`, `test_fake_official_notice_inside_user_review_downgraded`.

---

## Class 4 — Locked Pages Look Empty (HTTP 200 Traps)

- **Modules**: `engine/fetch.py`, `engine/browser.py`.
- **Detection (`detect_locked_or_empty`)**:
  - Strips `<script>`, `<style>`, and `<noscript>` before inspecting visible text (avoids false positives from embedded JSON strings or prose).
  - Flags HTTP `401`/`402`/`403`, empty body, password login forms on sparse pages, login/paywall teaser text, empty JS shells (`#root`, `#app`, `__next`, `__nuxt` with `<260` visible chars), and **stated reply counts (`>=3`) with missing rendered reply DOM nodes** on pages with `<8,000` visible chars.
- **Ordered escalation ladder**:
  1. **Embedded JSON**: `<script id="__NEXT_DATA__">`, `application/ld+json`, `application/json`, `window.__*STATE/DATA/PROPS/STORE__`.
  2. **Linked data endpoints & pagination**: `<link type="application/json">`, `data-api`/`data-endpoint`/`data-replies-url`/`data-comments-url`/`data-src`/`data-url`/`data-json`, same-origin `fetch(...)`/`axios.get(...)` URLs, `rel="next"`, following up to `MAX_PAGINATION_PAGES=5` pages.
  3. **Warm headless Chromium**: renders JS/SPA pages, clicks one common expand button (`Load more`, `Show replies`, `View all replies`), intercepts XHR/fetch JSON responses (`<= 1.5 MB`), and reads live Chart.js / Highcharts instances read-only.
  4. **Caller `account`**: sends `cookie` header on HTTP/browser requests; if `login_url`, `username`, and `password` are supplied and `login_url` matches the target host, submits the login form in an isolated `BrowserContext`.
  5. **Honest fallback**: if still locked, emits `{code: "login_required", detail: "Page is locked (...); content could not be fully read. Do not assume no answer exists."}`.
- **Tests**: `test_detect_locked_and_reply_mismatch`, `test_embedded_json_recovery`, `test_linked_api_pagination_recovery`, `test_still_locked_warns_login_required`, `test_playwright_spa_and_xhr_recovery`, `test_redirect_followed_and_bad_scheme_blocked`.

---

## Class 5 — Old Pages Win (Temporal Validity & Editions)

- **Module**: `engine/dates.py`, `server.py`.
- **How it works**:
  - `parse_query_temporal` extracts explicit `as_of` dates (`YYYY-MM-DD`, `15 December 2026`, `Dec 31, 2024`, etc.), multi-date targets, `wants_latest` (`most recent`, `newest`, `latest`, `current`), and `wants_prior_edition` (`edition before`, `previous edition`, `prior edition`).
  - `extract_document_date` checks structured metadata (`article:modified_time`, `article:published_time`, `datePublished`, `dateModified`, `dcterms.date`) first and runs `htmldate(..., extensive_search=False)` conservatively — returning `None` instead of guessing from unrelated dates mentioned inside body prose.
  - `extract_rule_events` parses `effective from/on`, `takes effect`, `in force`, `valid from..to`, `amended`, `superseded`, `repealed`, `expires`, `suspended from..to/until`, `moratorium`, `restored`, `resumes`, and `reverts`. For `suspended` clauses, `_extract_rule_value` prefers the interim value stated after `"during which"`, `"reduced to"`, `"cap of"`, etc., rather than the suspended rule's number.
  - `resolve_timeline` marks every event `active`, `suspended`, `superseded`, `expired`, or `future` relative to `as_of` and selects the governing rule.
  - `discover_temporal_links` follows up to 4 amendment/superseding/edition links during `/find` when temporal cues appear.
  - `server.py` pins a `[Rule in force on <as_of>]` slice in `/inspect` and emits `code: "outdated"` warnings when all rules are expired/superseded or take effect after `as_of`.
- **Tests**: `test_amendment_suspension_and_future_resolution`, `test_query_temporal_parsing`.

---

## Class 6 — Spam Looks Like an Answer (Evidence & Duplicates)

- **Module**: `engine/trust.py`, `engine/rank.py`.
- **How it works**:
  - `assess_evidence` rewards distinct `(number, unit)` measurements (`ms`, `req/s`, `MB`, `GB`, `p95`, `%`, `$`, `weeks`, etc.), methodology/benchmark cues (`test setup`, `hardware`, `reproducible`, `median`, `latency`, `throughput`), primary authorship (`I tested`, `we measured`, `form 10-k`, `proceedings of`), dates, and official provenance.
  - Penalizes listicles (`Top N`, `Best N`, `ultimate guide`), affiliate/promo copy (`affiliate`, `sponsored`, `commission`, `coupon`, `buy now`), and keyword stuffing (type-token ratio `< 0.28` or single-term share `> 9%` on docs `>= 80` words).
  - `deduplicate_indices` clusters near-duplicates using 5-gram word shingle Jaccard (`>= 0.58`, or `>= 0.30` combined with `>= 0.65` shared sentence overlap), keeping **only** the highest-scoring primary representative. Agreement across copies never boosts trust; `why` notes `"deduped N copies"`.
- **Tests**: `test_evidence_beats_listicles_and_dedup_collapses_clones`.

---

## Class 7 — Charts and Tables Get Lost

- **Modules**: `engine/slice.py`, `engine/charts.py`.
- **Tables**:
  - `_expand_table_grid` expands `rowspan` and `colspan` into a rectangular 2D grid, merges standalone currency symbol cells (`"$" | "5,409"` → `"$5,409"`) and orphan closing parentheses, and strips completely empty spacer columns.
  - `_split_header_body` joins multi-row `<thead>` or leading date/header rows with `" / "`.
  - `_table_metadata` attaches `<caption>` (skipping parenthetical unit banners so captions stay informative), scale/unit banners (`(in millions of dollars, except share data)`), `<tfoot>`, and trailing footnotes (`*`, `†`, `(1)`, `Note:`).
  - Small tables (`<= 190` tokens and `<= 8` body rows) stay compact in one slice; larger tables emit standalone key-value row slices (repeating caption, unit, date, headers, and footnote) plus a compact summary slice when `<= 30` rows.
- **Charts** (run on raw HTML before script/boilerplate stripping):
  1. `<figcaption>`, `<svg>` `<title>`/`<desc>`/`aria-label`/`<text>`, and `data-label`/`data-value`/`data-series` attributes.
  2. Embedded `<script>` configs (Chart.js, Highcharts, Plotly, Vega/Vega-Lite, ECharts, record arrays) via safe balanced-brace extraction + relaxed JSON normalization — zero `eval`.
  3. Linked `.csv` / `.tsv` / `.json` datasets fetched same-origin (up to 2 per page).
  4. Live read-only Chart.js / Highcharts instances captured in Playwright.
  5. SVG geometry interpolation fallback mapping bar `<rect>` / scatter `<circle>` coordinates against parsed Y-axis numeric ticks — always flagged `derived_from_geometry=True` with `{code: "other", detail: "Chart values derived from SVG geometry interpolation; verify against source data."}`.
- **Tests**: `test_rowspan_colspan_currency_merge_and_footnotes`, `test_long_table_emits_standalone_row_slices`, `test_chartjs_script_json_extraction`, `test_svg_data_attrs_and_figcaption`, `test_svg_geometry_interpolation_warns_derived`, `test_linked_csv_parser`.

---

## Class 9 — Everyone Gets the Same Results (Role Intent)

- **Module**: `engine/rank.py`.
- **How it works**:
  - Hybrid fusion: stopword-filtered BM25 + `BAAI/bge-small-en-v1.5` cosine similarity fused with Reciprocal Rank Fusion (`k=60`), followed by `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking of the top 30 documents (or top 24 slices) framed as `"As a {role}, I need: {query}"`.
  - `_compute_role_boosts` embeds **both** `role` alone and `"Information specifically useful for a {role}: {query}"` and z-normalizes `0.55 * sim_role + 0.45 * sim_role_query` across candidates (zero fixed role list!). This ensures different roles surface different `#1` results even when generic query relevance is tied.
- **Tests**: `test_different_roles_produce_different_first_results`.

---

## Class 10 — One Answer Needs Many Pages (Multi-Hop)

- **Module**: `engine/multihop.py`, `server.py`.
- **How it works**:
  - `is_multihop_query` triggers on multi-question phrasing, `"how old was X when ... named after"`, `"namesake"`, `"compare"`, `"both"`, `"difference between"`, `"edition before"`, or `>= 2` question marks.
  - `decompose_query` splits the query into 2–4 sub-questions using deterministic syntactic rules (with an optional `ENABLE_LLM=1` refinement path capped at `4.0 s`).
  - `/find` searches sub-questions concurrently (within deadline), then scores outbound anchor text + parent context via `pick_hop_links` and follows promising links up to `MAX_HOPS=2`.
  - `select_covering_set` guarantees at least one distinct backing page per sub-question (tagging `why` with `"covers: <label>"`) and fills remaining slots with MMR diversity (`lambda=0.72`), keeping each fact bound to its own URL and date.
- **Tests**: `test_multihop_decompose_link_follow_and_mmr_coverage`.
