# UI-SPEC.md — Agent-Search X-Ray Diagnostic Console

## Purpose
Serve a live, zero-build, plain HTML/CSS/JS diagnostic interface at `GET /` on the same FastAPI server. Every panel renders real engine output from `/api/health`, `/api/recordings`, and `POST /api/xray` — zero mock data, zero placeholder results.

## Visual Direction & Design System
- **Aesthetic**: Precision laboratory / Swiss editorial telemetry (high legibility on screen capture for a <=3 min demo video).
- **Palette**:
  - Canvas: `#F6F4EF` (warm archival paper)
  - Surface: `#FFFFFF` (cards, hairline `#DDD9D0` border)
  - Surface subtle: `#EFECE5` (table headers, chips, trace bars)
  - Ink primary: `#14171A`
  - Ink secondary: `#525860`
  - Accent (flame): `#D9480F` (primary CTA, active bar, selected slice highlight)
  - Semantic statuses:
    - Safe / Active / Official: `#166534` on `#E6F4EC`
    - Warning / Suspended / Quoted / Derived: `#9A3412` on `#FEF0E6`
    - Alert / Locked / Spoofed UGC / Hidden Injection: `#991B1B` on `#FDECEC`
    - Muted / Expired / Superseded: `#525860` on `#ECEAE4`
- **Typography**:
  - UI & headings: `-apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif`
  - Metrics, tokens, URLs, `slice_id`, raw content: `ui-monospace, "JetBrains Mono", "SF Mono", Menlo, monospace`
  - Tabular numerals (`font-variant-numeric: tabular-nums`) on all token counts, latencies, dates, trust scores.
- **Layout Grid**:
  - Sticky compact header (`56px`): Brand wordmark + contract badge + live health chips (ML device/ms, Browser, Search backend, Recorder sessions).
  - Query Command Bar: Query input, optional Role input, optional `source.search_url` or direct target URL input, Submit CTA (`Run X-Ray`).
  - KPI Telemetry Strip (4 equal cards): Full-Page Tokens, Selected Slice Tokens, Savings %, Fetch Path / Lock State.
  - Token Reduction Bar (full-width proportional stacked strip).
  - 2-column primary grid (`minmax(0, 1fr) minmax(0, 1.35fr)` collapsing cleanly `< 960px`):
    - Left: Ranked Sources (clickable to inspect directly), Multi-Hop Coverage, Safety & Quarantine (hidden stripped text + quoted untrusted warnings), Flight Recorder live telemetry.
    - Right: Selected Slices (accordion/card view with kind, provenance, tokens, standalone text), Temporal Rule Timeline, Extracted Charts & Tables.

## Security & Accessibility Rules
- **XSS-safe DOM rendering**: All remote page text, URLs, titles, hidden snippets, and chart cells are inserted strictly via `textContent` / DOM builders — **never** `innerHTML` on untrusted strings.
- **Contrast**: WCAG AA >= 4.5:1 across all text, badges, and buttons.
- **Keyboard & Motion**: Focus-visible outlines, responsive down to `375px`, `prefers-reduced-motion` respected.
- **Honest Empty States**: Clear non-fabricated messages when no search key is configured, no page is loaded, or zero recordings exist yet.
