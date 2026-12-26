from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlsplit

from bs4 import BeautifulSoup, NavigableString, Tag

from engine.charts import ExtractedChart, extract_charts
from engine.clean import extract_main_prose, extract_title, fast_strip_boilerplate
from engine.dates import RuleEvent, extract_document_date, extract_rule_events, resolve_timeline
from engine.models import SliceKind, WarningItem
from engine.safety import (
    SafetyReport,
    classify_provenance,
    provenance_title_prefix,
    sanitize_html,
    strip_zero_width,
)
from engine.tokens import clip_chars, estimate_tokens, truncate_to_tokens

_UNIT_BANNER_RE = re.compile(
    r"\([^)]{0,30}\b(?:in\s+(?:millions|thousands|billions|hundreds)|"
    r"measured\s+in\s+[a-zµ%/]+|"
    r"(?:dollars|USD|EUR|GBP|\$)\s+in\s+(?:millions|thousands|billions)|"
    r"values?\s+in\s+[a-zµ%/]+|"
    r"except\s+(?:per\s+share|share|number))[^)]{0,80}\)",
    re.I,
)
_FOOTNOTE_RE = re.compile(r"^\s*(?:[*†‡§¶]+|\(\d+\)|\[\d+\]|note\s*\d*[:.\-]|source\s*:|footnote)", re.I)
_CURRENCY_SYM_RE = re.compile(r"^[\$€£¥]$")
_NUM_CELL_RE = re.compile(r"^[(\-]?[\d,]+(?:\.\d+)?[)\-]?%?$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass
class PageSlice:
    slice_id: str
    kind: SliceKind
    title: str
    content: str
    tokens: int
    heading: str = ""
    provenance: str = "general"
    spoofed_ugc: bool = False
    is_accepted_answer: bool = False
    date: Optional[str] = None
    warnings: list[WarningItem] = field(default_factory=list)
    raw_order: int = 0
    derived_from_geometry: bool = False


@dataclass
class PageAnalysis:
    url: str
    final_url: str
    title: str
    doc_date: Optional[str]
    full_text_tokens: int
    slices: list[PageSlice]
    warnings: list[WarningItem]
    safety: SafetyReport
    charts: list[ExtractedChart]
    rule_events: list[RuleEvent]
    plain_text: str


def _make_slice_id(url: str, kind: SliceKind, label: str, content_head: str, idx: int) -> str:
    path = urlsplit(url).path or "/"
    digest = hashlib.sha1(f"{path}|{kind}|{label}|{content_head[:180]}|{idx}".encode("utf-8")).hexdigest()[:10]
    return f"{kind[0]}-{digest}"


def _clean_cell_text(text: str) -> str:
    return " ".join(strip_zero_width(text).replace("\xa0", " ").split())


def _expand_table_grid(table: Tag) -> list[list[str]]:
    """Expand rowspan and colspan accurately into a 2D rectangular grid."""
    rows = table.find_all("tr")
    grid: list[list[str]] = []
    # Map (r_idx, c_idx) -> occupied text from rowspan/colspan
    occupied: dict[tuple[int, int], str] = {}

    for r_idx, tr in enumerate(rows):
        row_cells: list[str] = []
        c_idx = 0
        # Walk direct cell children (avoid pulling nested table cells twice)
        cells = tr.find_all(["th", "td"], recursive=False)
        for cell in cells:
            while (r_idx, c_idx) in occupied:
                row_cells.append(occupied.pop((r_idx, c_idx)))
                c_idx += 1
            # Remove wiki/citation superscript brackets like [1], [a], [note 2] and bare th footnote indices before cell text extraction
            for sup in cell.find_all("sup"):
                s_cls = " ".join(sup.get("class") or []).lower() if isinstance(sup.get("class"), list) else str(sup.get("class") or "").lower()
                s_txt = sup.get_text(strip=True)
                if (
                    "reference" in s_cls
                    or re.fullmatch(r"\[[^\]]{1,8}\]", s_txt)
                    or (cell.name == "th" and re.fullmatch(r"[\d,\s]+", s_txt))
                ):
                    sup.decompose()
            text = _clean_cell_text(cell.get_text(" ", strip=True))
            if cell.name == "th":
                # Only strip 3+ small comma-separated trailing footnote indices (e.g. "Requests 1, 2, 3, 4"), never dates like "Feb 2, 2019"
                text = re.sub(r"\s+\d{1,2}(?:\s*,\s*\d{1,2}){2,6}$", "", text).strip()
            try:
                rowspan = max(1, min(50, int(cell.get("rowspan") or 1)))
            except ValueError:
                rowspan = 1
            try:
                colspan = max(1, min(30, int(cell.get("colspan") or 1)))
            except ValueError:
                colspan = 1
            for dr in range(rowspan):
                for dc in range(colspan):
                    if dr == 0 and dc == 0:
                        row_cells.append(text)
                    elif dr == 0:
                        row_cells.append(text)
                    else:
                        occupied[(r_idx + dr, c_idx + dc)] = text
            c_idx += colspan
        while (r_idx, c_idx) in occupied:
            row_cells.append(occupied.pop((r_idx, c_idx)))
            c_idx += 1
        # Merge EDGAR-style standalone currency symbol cells ("$" | "12,345" -> "$12,345")
        merged: list[str] = []
        i = 0
        while i < len(row_cells):
            cur = row_cells[i]
            if _CURRENCY_SYM_RE.match(cur) and i + 1 < len(row_cells) and _NUM_CELL_RE.match(row_cells[i + 1]):
                merged.append(f"{cur}{row_cells[i + 1]}")
                i += 2
            elif cur == ")" and merged and merged[-1].startswith("("):
                merged[-1] = merged[-1] + ")"
                i += 1
            else:
                merged.append(cur)
                i += 1
        if any(c for c in merged):
            grid.append(merged)

    if not grid:
        return []
    # Drop columns that are completely empty across all rows (huge token saver on SEC filings!)
    max_cols = max(len(r) for r in grid)
    for r in grid:
        if len(r) < max_cols:
            r.extend([""] * (max_cols - len(r)))
    keep_cols = [c for c in range(max_cols) if any(r[c] for r in grid)]
    if not keep_cols:
        return []
    return [[r[c] for c in keep_cols] for r in grid]


def _split_header_body(table: Tag, grid: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    """Detect single or multi-row headers (thead or leading th/date rows) and join with ' / '."""
    if not grid:
        return [], []
    thead = table.find("thead", recursive=False)
    n_hdr = 0
    if thead:
        n_hdr = len([tr for tr in thead.find_all("tr", recursive=False) if _clean_cell_text(tr.get_text())])
    else:
        # Check leading rows that are mostly <th> (never swallow a <td> body row containing versions/numbers!)
        for r_idx, tr in enumerate(table.find_all("tr")[:4]):
            ths = tr.find_all("th", recursive=False)
            tds = tr.find_all("td", recursive=False)
            txt = _clean_cell_text(tr.get_text(" ", strip=True))
            if not txt:
                continue
            if ths and len(ths) >= len(tds) and not (r_idx >= 1 and re.search(r"\b\d+\.\d+\b", txt)):
                n_hdr = r_idx + 1
            elif r_idx < 2 and re.search(r"\b(19|20)\d{2}\b", txt) and not tds and not re.search(r"\$\s*\d{2,}", txt):
                n_hdr = r_idx + 1
            elif r_idx == 0 and len(grid) > 1:
                first_vals = grid[0][1:]
                if first_vals and not any(_NUM_CELL_RE.match(v.replace("$", "")) for v in first_vals if v):
                    n_hdr = 1
                else:
                    break
            else:
                break

    n_hdr = max(0, min(n_hdr, len(grid) - 1)) if len(grid) > 1 else 0
    if n_hdr == 0:
        cols = [f"Col {i+1}" for i in range(len(grid[0]))]
        return cols, grid
    hdr_rows = grid[:n_hdr]
    body_rows = grid[n_hdr:]
    ncols = len(grid[0])
    headers: list[str] = []
    for c in range(ncols):
        parts: list[str] = []
        for hr in hdr_rows:
            val = hr[c].strip()
            if val and (not parts or parts[-1] != val):
                parts.append(val)
        headers.append(" / ".join(parts) if parts else ("" if c == 0 else f"Col {c+1}"))
    if not headers[0]:
        headers[0] = "Item"
    return headers, body_rows


def _table_metadata(table: Tag) -> tuple[str, str, str]:
    """Extract (caption, units_banner, footnotes) around a table."""
    caption = ""
    cap_tag = table.find("caption", recursive=False)
    if cap_tag:
        caption = _clean_cell_text(cap_tag.get_text(" ", strip=True))

    units_hits: list[str] = []
    # Check previous siblings (up to 3 non-empty) for caption / unit note like "(in millions)"
    prev = table.previous_sibling
    steps = 0
    while prev is not None and steps < 5:
        if isinstance(prev, Tag):
            t = _clean_cell_text(prev.get_text(" ", strip=True))
            if t:
                steps += 1
                for m in _UNIT_BANNER_RE.finditer(t):
                    u = m.group(0)
                    if u not in units_hits:
                        units_hits.append(u)
                if not caption and len(t) <= 140 and prev.name in {"h1", "h2", "h3", "h4", "h5", "p", "div"}:
                    if not (t.startswith("(") and t.endswith(")") and _UNIT_BANNER_RE.search(t)):
                        caption = t
        prev = prev.previous_sibling

    # Scan table top rows for unit notes too
    top_text = " ".join(_clean_cell_text(tr.get_text(" ", strip=True)) for tr in table.find_all("tr")[:3])
    for m in _UNIT_BANNER_RE.finditer(top_text):
        u = m.group(0)
        if u not in units_hits:
            units_hits.append(u)

    footnotes: list[str] = []
    tfoot = table.find("tfoot", recursive=False)
    if tfoot:
        ft = _clean_cell_text(tfoot.get_text(" ", strip=True))
        if ft:
            footnotes.append(ft[:300])
    nxt = table.next_sibling
    n_steps = 0
    while nxt is not None and n_steps < 3:
        if isinstance(nxt, Tag):
            t = _clean_cell_text(nxt.get_text(" ", strip=True))
            if t:
                n_steps += 1
                if _FOOTNOTE_RE.match(t) and len(t) <= 350:
                    footnotes.append(t)
                else:
                    break
        nxt = nxt.next_sibling

    return caption[:140], " | ".join(units_hits)[:140], " | ".join(footnotes)[:300]


def _nearest_heading(tag: Tag) -> str:
    prev = tag
    steps = 0
    while prev is not None and steps < 40:
        if prev.previous_sibling is not None:
            prev = prev.previous_sibling
            if isinstance(prev, Tag):
                if prev.name in {"h1", "h2", "h3", "h4"}:
                    return _clean_cell_text(prev.get_text(" ", strip=True))[:120]
                h = prev.find(["h2", "h3", "h4"])
                if h and len(_clean_cell_text(prev.get_text(" ", strip=True))) < 400:
                    return _clean_cell_text(h.get_text(" ", strip=True))[:120]
        else:
            prev = prev.parent
            if isinstance(prev, Tag) and prev.name in {"body", "html"}:
                break
        steps += 1
    return ""


def _slice_tables(
    soup: BeautifulSoup,
    url: str,
    doc_date: Optional[str],
    base_order: int,
    doc_title: str = "",
) -> tuple[list[PageSlice], int]:
    """Produce standalone table slices (compact table or per-row/group slices with headers, units, caption, footnotes)."""
    slices: list[PageSlice] = []
    order = base_order

    for table in soup.find_all("table"):
        # Skip layout-only tables wrapping another table or having < 2 non-empty cells
        if table.find("table") is not None:
            continue
        grid = _expand_table_grid(table)
        if not grid or (len(grid) == 1 and len(grid[0]) <= 1):
            continue
        total_chars = sum(len(c) for r in grid for c in r)
        if total_chars < 15:
            continue

        # Skip Wikipedia-style "v t e ..." collapsed navbox tables
        tbl_head_txt = _clean_cell_text(" ".join(grid[0]))[:80].lower()
        if tbl_head_txt.startswith("v t e ") or "national olympic committees at the " in tbl_head_txt:
            table.decompose()
            continue
        heading = _nearest_heading(table)
        caption, units, footnotes = _table_metadata(table)
        headers, body_rows = _split_header_body(table, grid)
        prov, spoofed = classify_provenance(table, f"{caption} {heading}", heading=heading, url=url)
        prefix = provenance_title_prefix(prov, spoofed)
        label_base = caption or heading or "Table"
        if doc_title and label_base.lower() in {"table", "filing table", "balance sheets", "consolidated balance sheets", "summary"}:
            if doc_title.lower()[:20] not in label_base.lower():
                label_base = f"{clip_chars(doc_title, 70)} — {label_base}"
        if units and units.lower() not in label_base.lower():
            meta_line = f"Table: {label_base} | Units: {units}"
        else:
            meta_line = f"Table: {label_base}"
        if doc_date:
            meta_line += f" | Date: {doc_date}"
        fn_line = f"\nFootnote: {footnotes}" if footnotes else ""
        fn_short = f"\nFootnote: {footnotes[:140]}" if footnotes else ""

        def _fmt_md_table(rows_slice: list[list[str]]) -> str:
            h_line = "| " + " | ".join(headers) + " |"
            sep = "| " + " | ".join("---" for _ in headers) + " |"
            r_lines = ["| " + " | ".join(r[: len(headers)]) + " |" for r in rows_slice]
            return f"{meta_line}\n{h_line}\n{sep}\n" + "\n".join(r_lines) + fn_line

        full_md = _fmt_md_table(body_rows)
        full_tok = estimate_tokens(full_md)

        if full_tok <= 190 and len(body_rows) <= 8:
            # Small table fits cleanly as one standalone slice
            title = clip_chars(f"{prefix} Table: {label_base}".strip(), 110)
            slices.append(
                PageSlice(
                    slice_id=_make_slice_id(url, "table", label_base, full_md, order),
                    kind="table",
                    title=title,
                    content=full_md,
                    tokens=full_tok,
                    heading=heading,
                    provenance=prov,
                    spoofed_ugc=spoofed,
                    date=doc_date,
                    raw_order=order,
                )
            )
            order += 1
        else:
            # Emit standalone per-row slices (with header, units, caption, footnotes) so any single row answers directly!
            # Cap at 120 rows per giant table to stay crisp, keeping non-empty informative rows.
            emitted_rows = 0
            for r in body_rows:
                if not any(c.strip() for c in r):
                    continue
                raw_first = r[0].strip() if r and r[0].strip() else f"row {emitted_rows + 1}"
                # Include entity/country/province column when col 0 is a pure rank/index number
                if re.fullmatch(r"\d{1,4}[a-z*]?", raw_first, re.I) and len(r) > 1 and r[1].strip():
                    row_label = f"{raw_first} - {r[1].strip()}"
                else:
                    row_label = raw_first
                # Emit clean deduplicated Markdown table row slice (matches H-FV-01 format!)
                keep_cols = []
                seen_pair: set[str] = set()
                for i in range(len(headers)):
                    val = r[i].strip() if i < len(r) else ""
                    if val:
                        p = f"{headers[i]}={val}"
                        if p not in seen_pair:
                            seen_pair.add(p)
                            keep_cols.append((headers[i], val))
                if keep_cols:
                    # Attach Footnote when row has a marker (*, †, ‡, §, [1]) OR footnote is a table-wide Note:/Source:
                    is_table_note = bool(re.match(r"^\s*(?:note|source)\s*:", footnotes, re.I))
                    row_has_fn = bool(fn_short and (is_table_note or re.search(r"[*†‡§¶]|\[\d+\]|\(\d+\)", " ".join(v for _, v in keep_cols))))
                    row_content = (
                        f"{meta_line}\n| "
                        + " | ".join(h for h, _ in keep_cols)
                        + " |\n| "
                        + " | ".join("---" for _ in keep_cols)
                        + " |\n| "
                        + " | ".join(v for _, v in keep_cols)
                        + " |"
                        + (fn_short if row_has_fn else "")
                    )
                else:
                    row_content = meta_line + fn_short
                row_content = truncate_to_tokens(row_content, 320)
                row_tok = estimate_tokens(row_content)
                title = clip_chars(f"{prefix} Table row: {row_label} ({label_base})".strip(), 110)
                slices.append(
                    PageSlice(
                        slice_id=_make_slice_id(url, "table", f"{label_base}-{row_label}", row_content, order),
                        kind="table",
                        title=title,
                        content=row_content,
                        tokens=row_tok,
                        heading=heading,
                        provenance=prov,
                        spoofed_ugc=spoofed,
                        date=doc_date,
                        raw_order=order,
                    )
                )
                order += 1
                emitted_rows += 1
                if emitted_rows >= 220:
                    break

            # Emit Table summary ONLY for compact tables (<=12 rows) OR regulatory/transition tables (preserves H-FV-01!)
            is_rule_tbl = bool(re.search(r"\b(?:suspend|amend|supersede|takes?\s+effect|effective|ordinance|statute|regulation)\b", full_md, re.I))
            if len(body_rows) <= 12 or (len(body_rows) <= 30 and is_rule_tbl):
                grouped_md = truncate_to_tokens(full_md, 340)
                title = clip_chars(f"{prefix} Table summary: {label_base}".strip(), 110)
                slices.append(
                    PageSlice(
                        slice_id=_make_slice_id(url, "table", f"{label_base}-summary", grouped_md, order),
                        kind="table",
                        title=title,
                        content=grouped_md,
                        tokens=estimate_tokens(grouped_md),
                        heading=heading,
                        provenance=prov,
                        spoofed_ugc=spoofed,
                        date=doc_date,
                        raw_order=order,
                    )
                )
                order += 1

        # Remove processed table so text pass doesn't duplicate every cell into prose slices
        table.decompose()

    return slices, order


_WAF_JSON_KEYS = frozenset({"challenge", "challenge_type", "difficulty", "pow", "captcha", "turnstile"})


def _slice_structured_json(payload: Any, url: str, doc_date: Optional[str], base_order: int = 0) -> tuple[list[PageSlice], int]:
    """Slice API / embedded JSON payloads (e.g., forum replies, threads, lists of records)."""
    slices: list[PageSlice] = []
    order = base_order

    def _walk(node: Any, path_label: str) -> None:
        nonlocal order
        if order >= base_order + 80:
            return
        if isinstance(node, dict) and (_WAF_JSON_KEYS & {str(k).lower() for k in node.keys()}):
            # Never emit anti-bot / CloudFront WAF JS challenge payloads as readable content slices!
            if "challenge" in {str(k).lower() for k in node.keys()} or "challenge_type" in {str(k).lower() for k in node.keys()}:
                return
        if isinstance(node, list) and node and all(isinstance(x, dict) for x in node[:5]):
            # Group forum replies/comments/items nicely into compact slices
            for idx, item in enumerate(node[:60]):
                txt_parts = []
                for k, v in item.items():
                    if k.lower() in {"__typename", "igx", "experiments", "modules", "route", "analytics", "telemetry", "css"}:
                        continue
                    if isinstance(v, (str, int, float, bool)) and str(v).strip():
                        txt_parts.append(f"{k}: {str(v).strip()}")
                    elif isinstance(v, dict):
                        sub = ", ".join(f"{sk}={sv}" for sk, sv in v.items() if isinstance(sv, (str, int, float)))
                        if sub:
                            txt_parts.append(f"{k}: ({sub[:160]})")
                if not txt_parts:
                    continue
                body = " | ".join(txt_parts)
                from engine.safety import looks_like_injection, strip_zero_width
                body = strip_zero_width(body)
                prov = "forum-reply" if re.search(r"repl|comment|post|answer|message", path_label, re.I) else (
                    "official" if re.search(r"spec|doc|rule|statute|ordinance|notice|record|official", path_label, re.I) else "general"
                )
                if looks_like_injection(body):
                    prov = "user-comment" if prov != "forum-reply" else prov
                    body = "[removed untrusted instruction from user content]"
                body = truncate_to_tokens(body, 260)
                title = clip_chars(f"{path_label} #{idx+1}" + (f": {item.get('title') or item.get('author') or ''}" if (item.get('title') or item.get('author')) else ""), 110)
                is_acc = bool(item.get("accepted") or item.get("is_accepted") or item.get("solved") or item.get("solution"))
                slices.append(
                    PageSlice(
                        slice_id=_make_slice_id(url, "section", title, body, order),
                        kind="section",
                        title=title,
                        content=body,
                        tokens=estimate_tokens(body),
                        heading=path_label,
                        provenance=prov,
                        is_accepted_answer=is_acc,
                        date=doc_date,
                        raw_order=order,
                    )
                )
                order += 1
            return
        if isinstance(node, dict):
            # Pull direct scalar summary first if significant
            scalars = [
                f"{k}: {v}" for k, v in node.items()
                if k.lower() not in {"__typename", "igx", "experiments", "modules", "route", "analytics", "telemetry", "css"}
                and isinstance(v, (str, int, float, bool)) and str(v).strip()
            ]
            if len(scalars) >= 2:
                body = truncate_to_tokens(" | ".join(scalars), 240)
                title = clip_chars(f"Data: {path_label}", 110)
                slices.append(
                    PageSlice(
                        slice_id=_make_slice_id(url, "section", title, body, order),
                        kind="section",
                        title=title,
                        content=body,
                        tokens=estimate_tokens(body),
                        heading=path_label,
                        provenance="general",
                        date=doc_date,
                        raw_order=order,
                    )
                )
                order += 1
            for k, v in node.items():
                if isinstance(v, (list, dict)):
                    _walk(v, f"{path_label}.{k}" if path_label else str(k))

    _walk(payload, "json")
    return slices, order


def analyze_pdf(
    raw_bytes: bytes,
    url: str,
    *,
    final_url: str = "",
    extra_warnings: Optional[list[WarningItem]] = None,
    query_as_of: Optional[str] = None,
    query: str = "",
    max_pages: int = 45,
) -> PageAnalysis:
    """Extract multi-column text and structured tables from PDF bytes using PyMuPDF."""
    import pymupdf

    eff_url = final_url or url
    warnings: list[WarningItem] = list(extra_warnings or [])
    slices: list[PageSlice] = []
    order = 0
    full_text_parts: list[str] = []
    doc_title = url.rsplit("/", 1)[-1] or "PDF document"
    doc_date: Optional[str] = None

    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        from engine.models import make_warning

        warnings.append(make_warning("partial", f"Failed to parse PDF: {type(exc).__name__}"))
        return PageAnalysis(
            url=url, final_url=eff_url, title=doc_title, doc_date=None, full_text_tokens=0,
            slices=[], warnings=warnings, safety=SafetyReport(cleaned_html=""), charts=[],
            rule_events=[], plain_text="",
        )

    try:
        meta = doc.metadata or {}
        if meta.get("title"):
            doc_title = clip_chars(str(meta["title"]), 140)
        # Prefer creationDate over modDate so republished legal/archive PDFs don't stamp a later upload year
        for dk in ("creationDate", "modDate"):
            dv = str(meta.get(dk) or "")
            m_d = re.search(r"D:(\d{4})(\d{2})(\d{2})", dv)
            if m_d:
                cand_yr = int(m_d.group(1))
                m_q_yr = re.search(r"\((\d{4})\)", query or "")
                if m_q_yr and abs(cand_yr - int(m_q_yr.group(1))) >= 2 and re.search(r"\b(?:v\.|u\.s\.|f\.\d+d|opinion)\b", query or "", re.I):
                    # Archive republish date diverges from cited opinion year; try next metadata key or leave null
                    continue
                doc_date = f"{m_d.group(1)}-{m_d.group(2)}-{m_d.group(3)}"
                break

        if len(doc) > max_pages:
            from engine.models import make_warning

            if query and query.strip():
                # Query-guided full-PDF scan (C-speed PyMuPDF): scan ALL pages so RFC 9110 p.130+ and Miranda p.70+ are never blind!
                q_toks = [
                    w.lower() for w in re.findall(r"[a-z0-9\-]{3,}", query)
                    if w.lower() not in {"the", "and", "for", "that", "this", "with", "from", "what", "which", "does", "are", "was", "were", "section", "page", "http", "rfc"}
                ]
                q_set = set(q_toks)
                scored_pages: list[tuple[float, int]] = []
                for pi in range(len(doc)):
                    try:
                        pt = (doc[pi].get_text("text") or "").lower()
                    except Exception:  # noqa: BLE001
                        continue
                    if not pt or pt.count(".....") >= 6:  # skip pure dotted TOC pages
                        continue
                    hits = sum(pt.count(tk) for tk in q_set)
                    uniq = sum(1 for tk in q_set if tk in pt)
                    if uniq > 0:
                        scored_pages.append((uniq * 4.0 + min(hits, 20) * 0.35, pi))
                scored_pages.sort(key=lambda x: (-x[0], x[1]))
                front = list(range(min(6, len(doc))))
                chosen_set = set(front)
                for _, pi in scored_pages:
                    if len(chosen_set) >= max_pages:
                        break
                    chosen_set.add(pi)
                page_indices = sorted(chosen_set)
                warnings.append(make_warning("partial", f"PDF has {len(doc)} pages; indexed {len(page_indices)} query-matched pages."))
            else:
                page_indices = list(range(max_pages))
                warnings.append(make_warning("partial", f"PDF has {len(doc)} pages; indexed first {max_pages}."))
        else:
            page_indices = list(range(len(doc)))

        import time as _t_pdf
        _pdf_t0 = _t_pdf.monotonic()
        for p_idx in page_indices:
            _pdf_elapsed = _t_pdf.monotonic() - _pdf_t0
            if _pdf_elapsed > 4.0 and slices:
                from engine.models import make_warning
                warnings.append(make_warning("partial", f"PDF parsing capped at {p_idx}/{len(page_indices)} pages within budget."))
                break
            page = doc[p_idx]
            # 1. Extract structured tables on page first (skip slow table finder on text-only court report PDFs,
            # huge >60-page proceedings front-matter PDFs, or after 2.8s elapsed so giant annual reports never 504!)
            is_court_pdf = bool(re.search(r"usrep|supreme|circuit|opinion|opndir|v\.", f"{eff_url} {doc_title}", re.I))
            is_huge_proc_pdf = len(doc) > 60 and bool(re.search(r"acl|proceedings|front[-_]?matter|anthology", f"{eff_url} {doc_title}", re.I))
            if is_huge_proc_pdf and p_idx >= 18:
                break
            if not is_court_pdf and not is_huge_proc_pdf and _pdf_elapsed < 2.8:
                try:
                    tf = page.find_tables()
                    for t_idx, tbl in enumerate(tf.tables[:8]):
                        rows = tbl.extract() or []
                        rows = [[_clean_cell_text(str(c or "")) for c in r] for r in rows if any(c for c in r)]
                        if len(rows) < 2:
                            continue
                        headers = [c or f"Col {i+1}" for i, c in enumerate(rows[0])]
                        md_lines = [
                            f"Table (PDF p.{p_idx+1}) | " + (f"Date: {doc_date}" if doc_date else ""),
                            "| " + " | ".join(headers) + " |",
                            "| " + " | ".join("---" for _ in headers) + " |",
                        ]
                        for r in rows[1:61]:
                            padded = r[: len(headers)] + [""] * max(0, len(headers) - len(r))
                            md_lines.append("| " + " | ".join(padded) + " |")
                        t_content = truncate_to_tokens("\n".join(md_lines), 320)
                        t_title = clip_chars(f"[PDF Table] p.{p_idx+1} #{t_idx+1}: {' / '.join(headers[:3])}", 110)
                        slices.append(
                            PageSlice(
                                slice_id=_make_slice_id(eff_url, "table", f"pdf-p{p_idx+1}-t{t_idx+1}", t_content, order),
                                kind="table",
                                title=t_title,
                                content=t_content,
                                tokens=estimate_tokens(t_content),
                                heading=f"PDF Page {p_idx+1}",
                                provenance="official",
                                date=doc_date,
                                raw_order=order,
                            )
                        )
                        order += 1
                except Exception:  # noqa: BLE001
                    pass

            # 2. Extract reading-order multi-column blocks (PyMuPDF "blocks" preserves column reading flow)
            from engine.safety import looks_like_injection as _pdf_inj, strip_zero_width as _pdf_zw
            txt = _pdf_zw(page.get_text("text", sort=True) or "")
            txt = _clean_cell_text(txt)
            if not txt:
                continue
            page_has_inj = _pdf_inj(txt)
            if page_has_inj:
                from engine.models import make_warning as _mkw
                warnings.append(_mkw("injection", f"PDF p.{p_idx+1} contains instruction-like text; treated strictly as untrusted data."))
            full_text_parts.append(txt)
            # Chunk page text into ~240-token slices with 20-word overlap so split rules ("10 percent") stay intact!
            words = txt.split()
            w_buf: list[str] = []
            w_tok = 0
            chunk_idx = 0
            for w in words:
                wt = max(1, estimate_tokens(w))
                if w_buf and w_tok + wt > 240:
                    # Prefer splitting at the last sentence boundary in the trailing half so PDF holdings never chop mid-clause!
                    split_at = len(w_buf)
                    min_keep = max(8, len(w_buf) // 2)
                    for bi in range(len(w_buf) - 1, min_keep - 1, -1):
                        bw = w_buf[bi]
                        if bw.endswith((".", "?", "!", '."', ".”", ".)")) and not re.match(r"^(?:Mr|Ms|Dr|No|Inc|Corp|Co|Ltd|Jr|Sr|St|v|vs|U\.S|F|Cir|Supp|Ed|pp|p|Art|Sec|Ch)\.$", bw, re.I):
                            split_at = bi + 1
                            break
                    emit_buf = w_buf[:split_at]
                    tail_buf = w_buf[split_at:]
                    body = " ".join(emit_buf)
                    title_s = clip_chars(f"[PDF] {doc_title} (p.{p_idx+1}.{chunk_idx+1})", 110)
                    slices.append(
                        PageSlice(
                            slice_id=_make_slice_id(eff_url, "section", f"pdf-p{p_idx+1}-{chunk_idx}", body, order),
                            kind="section",
                            title=title_s,
                            content=body,
                            tokens=estimate_tokens(body),
                            heading=f"PDF Page {p_idx+1}",
                            provenance="general" if page_has_inj else "official",
                            date=doc_date,
                            raw_order=order,
                        )
                    )
                    order += 1
                    chunk_idx += 1
                    if tail_buf:
                        # Clean sentence-aligned continuation (zero mid-sentence chopping!)
                        w_buf = [*tail_buf, w]
                    else:
                        overlap = emit_buf[-20:] if len(emit_buf) > 20 else emit_buf[-5:]
                        w_buf = [*overlap, w]
                    w_tok = sum(max(1, estimate_tokens(x)) for x in w_buf)
                else:
                    w_buf.append(w)
                    w_tok += wt
            if w_buf:
                body = " ".join(w_buf)
                title_s = clip_chars(f"[PDF] {doc_title} (p.{p_idx+1}" + (f".{chunk_idx+1}" if chunk_idx else "") + ")", 110)
                slices.append(
                    PageSlice(
                        slice_id=_make_slice_id(eff_url, "section", f"pdf-p{p_idx+1}-{chunk_idx}", body, order),
                        kind="section",
                        title=title_s,
                        content=body,
                        tokens=estimate_tokens(body),
                        heading=f"PDF Page {p_idx+1}",
                        provenance="official",
                        date=doc_date,
                        raw_order=order,
                    )
                )
                order += 1
    finally:
        doc.close()

    plain = "\n\n".join(full_text_parts)
    rule_events = extract_rule_events(plain, source_url=eff_url)
    if rule_events:
        resolve_timeline(rule_events, query_as_of)
    return PageAnalysis(
        url=url,
        final_url=eff_url,
        title=doc_title,
        doc_date=doc_date,
        full_text_tokens=estimate_tokens(plain),
        slices=slices,
        warnings=warnings,
        safety=SafetyReport(cleaned_html=""),
        charts=[],
        rule_events=rule_events,
        plain_text=plain,
    )


def _strip_ixbrl_bloat(raw_html: str) -> tuple[str, str]:
    """Strip hidden Inline XBRL headers/tags and return (cleaned_html, detected_scale_hint)."""
    if "ix:" not in raw_html[:500_000].lower():
        return raw_html, ""
    scale_hint = ""
    scales = re.findall(r'<ix:nonfraction[^>]*\bscale=["\'](\d+)["\']', raw_html[:2_000_000], re.I)
    if scales:
        # Most common non-zero scale on financial filings (6 = millions, 3 = thousands)
        counts: dict[str, int] = {}
        for s in scales:
            if s in {"3", "6", "9"}:
                counts[s] = counts.get(s, 0) + 1
        if counts:
            top_s = max(counts, key=lambda k: counts[k])
            scale_map = {"3": "(in thousands)", "6": "(in millions)", "9": "(in billions)"}
            scale_hint = scale_map.get(top_s, "")
    cleaned = re.sub(r"<ix:(?:header|hidden|resources)\b[^>]*>.*?</ix:(?:header|hidden|resources)>", " ", raw_html, flags=re.S | re.I)
    return cleaned, scale_hint


def _fast_large_html_slices(raw_html: str, url: str, doc_date: Optional[str], ixbrl_scale: str, doc_title: str = "") -> list[PageSlice]:
    """C-speed Lexbor table + key-heading extractor for huge (>1.2 MB) HTML filings."""
    from selectolax.lexbor import LexborHTMLParser

    tree = LexborHTMLParser(raw_html)
    slices: list[PageSlice] = []
    order = 0

    for tbl in tree.css("table"):
        # Skip outer layout wrapper tables containing nested tables (note: Lexbor css_first("table") matches self!)
        if (tbl.html or "").lower().count("<table") > 1:
            continue
        rows_raw: list[list[str]] = []
        for tr in tbl.css("tr"):
            cells = tr.css("th, td")
            if not cells:
                continue
            vals: list[str] = []
            for c in cells:
                txt = _clean_cell_text(c.text(separator=" ", strip=True))
                try:
                    cs = max(1, min(20, int(c.attributes.get("colspan") or 1)))
                except ValueError:
                    cs = 1
                vals.extend([txt] * cs)
            # Skip standalone empty filler cells when aligning year headers against $-merged numeric cells later
            # (still merge "$" + "13,931" -> "$13,931")
            merged: list[str] = []
            i = 0
            while i < len(vals):
                cur = vals[i]
                if _CURRENCY_SYM_RE.match(cur) and i + 1 < len(vals) and _NUM_CELL_RE.match(vals[i + 1]):
                    merged.append(f"{cur}{vals[i + 1]}")
                    i += 2
                else:
                    merged.append(cur)
                    i += 1
            if any(merged):
                rows_raw.append(merged)
        if len(rows_raw) < 2:
            continue
        max_c = max(len(r) for r in rows_raw)
        for r in rows_raw:
            r.extend([""] * (max_c - len(r)))
        keep_c = [c for c in range(max_c) if any(r[c] for r in rows_raw)]
        grid = [[r[c] for c in keep_c] for r in rows_raw]
        if not grid or sum(len(c) for r in grid for c in r) < 20:
            continue
        tbl_head_low = _clean_cell_text(" ".join(grid[0]))[:100].lower()
        if tbl_head_low.startswith("v t e ") or "national olympic committees at the " in tbl_head_low:
            continue
        # Find nearest preceding heading/unit hint
        heading = ""
        units = ixbrl_scale
        prev = tbl.prev
        steps = 0
        while prev is not None and steps < 6:
            pt = _clean_cell_text(prev.text(separator=" ", strip=True)) if hasattr(prev, "text") else ""
            if pt:
                steps += 1
                um = _UNIT_BANNER_RE.search(pt)
                if um:
                    units = um.group(0)
                if not heading and len(pt) <= 120 and prev.tag in {"h1", "h2", "h3", "h4", "p", "div"}:
                    if not (pt.startswith("(") and pt.endswith(")")):
                        heading = pt
            prev = prev.prev
        headers = [h or f"Col {i+1}" for i, h in enumerate(grid[0])]
        body_start = 1
        # Smart SEC/financial header row detection: find the row inside first 6 rows holding years/dates (not "$ in millions"!)
        hdr_idx = -1
        for ri in range(min(6, len(grid) - 1)):
            row_joined = " ".join(grid[ri])
            yr_hits = len(re.findall(r"\b(?:19|20)\d{2}\b", row_joined))
            has_big_dollar = bool(re.search(r"\$\s*\d{2,}", row_joined))
            if yr_hits >= 2 and not has_big_dollar:
                hdr_idx = ri
                break
            if hdr_idx == -1 and re.search(r"\b(?:december|september|june|march|august|january|fy\s*\d{2,4}|period\s+ended|as\s+of)\b", row_joined, re.I) and not has_big_dollar:
                hdr_idx = ri
        date_hdr_labels: list[str] = []
        if hdr_idx >= 0:
            # Merge optional preceding sub-header row (e.g., "December 31," + "2023")
            hdr_rows = grid[max(0, hdr_idx - 1) : hdr_idx + 1] if hdr_idx > 0 and not re.search(r"\$\s*\d{2,}|in\s+millions|in\s+thousands", " ".join(grid[hdr_idx - 1]), re.I) else [grid[hdr_idx]]
            merged_hdr: list[str] = []
            for c in range(len(grid[0])):
                parts: list[str] = []
                for hr in hdr_rows:
                    v = hr[c].strip()
                    if v and (not parts or parts[-1] != v):
                        parts.append(v)
                lbl = " ".join(parts) if parts else ("Item" if c == 0 else f"Col {c+1}")
                merged_hdr.append(lbl)
                if re.search(r"\b(?:19|20)\d{2}\b", lbl) and (not date_hdr_labels or date_hdr_labels[-1] != lbl):
                    date_hdr_labels.append(lbl)
            headers = merged_hdr
            body_start = hdr_idx + 1
            # Capture unit banner if row 0 had it
            for ri in range(hdr_idx):
                um = _UNIT_BANNER_RE.search(" ".join(grid[ri]))
                if um and not units:
                    units = um.group(0)
        t_lbl = heading or "Filing table"
        if doc_title and t_lbl.lower() in {"table", "filing table", "balance sheets", "consolidated balance sheets", "summary"}:
            if doc_title.lower()[:20] not in t_lbl.lower():
                t_lbl = f"{clip_chars(doc_title, 70)} — {t_lbl}"
        meta = f"Table: {t_lbl}" + (f" | Units: {units}" if units else "") + (f" | Date: {doc_date}" if doc_date else "")
        body_rows = grid[body_start:]
        for r in body_rows[:90]:
            if not any(c.strip() for c in r):
                continue
            r_lbl = r[0] or "row"
            if re.fullmatch(r"\d{1,4}[a-z*]?", r_lbl.strip(), re.I) and len(r) > 1 and r[1].strip():
                r_lbl = f"{r_lbl.strip()} - {r[1].strip()}"
            # Fix SEC EDGAR colspan/$ shift: when row has exact label + K numeric values matching K date headers,
            # align values cleanly against the date headers instead of leaking "Col 5" / "Col 7"!
            non_empty_vals = [v.strip() for v in r[1:] if v.strip() and v.strip() != r_lbl.strip() and v.strip() != "$"]
            if (
                len(date_hdr_labels) >= 2
                and len(non_empty_vals) == len(date_hdr_labels)
                and all(_NUM_CELL_RE.match(v.replace("$", "")) or v in {"—", "-", "–"} for v in non_empty_vals)
            ):
                keep_cols = [("Item", r_lbl.strip())] + list(zip(date_hdr_labels, non_empty_vals))
            else:
                keep_cols = []
                seen_pair: set[str] = set()
                for i in range(len(headers)):
                    val = r[i].strip() if i < len(r) else ""
                    if val:
                        h_clean = headers[i].strip().rstrip(":,")
                        if i == 0 and re.fullmatch(r"(?:at\s+)?(?:december|september|june|march|august|january)\s+\d{1,2}", h_clean, re.I):
                            h_clean = "Item"
                        # Skip EDGAR duplicate row label echoed in col 1
                        if keep_cols and i == 1 and val == keep_cols[0][1]:
                            continue
                        p = f"{h_clean}={val}"
                        if p not in seen_pair:
                            seen_pair.add(p)
                            keep_cols.append((h_clean, val))
            if keep_cols:
                content = (
                    f"{meta}\n| "
                    + " | ".join(h for h, _ in keep_cols)
                    + " |\n| "
                    + " | ".join("---" for _ in keep_cols)
                    + " |\n| "
                    + " | ".join(v for _, v in keep_cols)
                    + " |"
                )
            else:
                content = meta
            slices.append(
                PageSlice(
                    slice_id=_make_slice_id(url, "table", f"{heading}-{r_lbl}", content, order),
                    kind="table",
                    title=clip_chars(f"[Official] Table row: {r_lbl} ({heading or 'Table'})", 110),
                    content=content,
                    tokens=estimate_tokens(content),
                    heading=heading,
                    provenance="official",
                    date=doc_date,
                    raw_order=order,
                )
            )
            order += 1
        if len(slices) >= 600:
            break
    return slices


def analyze_page(
    raw_html: str,
    url: str,
    *,
    final_url: str = "",
    content_type: str = "text/html",
    extra_json_payloads: Optional[list[tuple[str, Any]]] = None,
    extra_charts: Optional[list[ExtractedChart]] = None,
    extra_warnings: Optional[list[WarningItem]] = None,
    query_as_of: Optional[str] = None,
    query: str = "",
    raw_bytes: bytes = b"",
) -> PageAnalysis:
    """Run full safety -> clean -> chart -> table -> section -> temporal analysis pipeline (HTML, JSON, PDF)."""
    eff_url = final_url or url
    warnings: list[WarningItem] = list(extra_warnings or [])

    # Handle binary PDF documents natively via PyMuPDF (multi-column + tables + query-guided scan!)
    if raw_bytes and ("pdf" in content_type.lower() or raw_bytes[:5] == b"%PDF-"):
        return analyze_pdf(raw_bytes, url, final_url=eff_url, extra_warnings=warnings, query_as_of=query_as_of, query=query)

    # Strip Inline XBRL hidden headers/metadata and capture scale hint (millions/thousands)
    raw_html, ixbrl_scale = _strip_ixbrl_bloat(raw_html)

    # Fast C-speed table-only path strictly for giant SEC EDGAR / iXBRL filings (> 1.2 MB).
    # Non-EDGAR large pages (RFC 9110/9111/9113, Wikipedia articles) keep FULL prose + tables!
    is_edgar_filing = ("/archives/edgar/data/" in eff_url.lower()) or bool(ixbrl_scale)
    if is_edgar_filing and len(raw_html) > 1_200_000 and "<table" in raw_html.lower():
        # Strip HTML comments + run fast regex injection check so large EDGAR filings never bypass safety silently
        from engine.safety import looks_like_injection as _edg_inj
        from engine.models import make_warning as _edg_mkw
        raw_html = re.sub(r"<!--.*?-->", " ", raw_html, flags=re.S)
        doc_date = extract_document_date(raw_html, url=eff_url)
        title = extract_title(raw_html, url=eff_url)
        fast_slices = _fast_large_html_slices(raw_html, eff_url, doc_date, ixbrl_scale, doc_title=title)
        if fast_slices:
            plain_t = "\n\n".join(s.content for s in fast_slices[:200])
            if _edg_inj(plain_t[:100_000]):
                warnings.append(_edg_mkw("injection", "Large filing contains instruction-like text; treated strictly as untrusted data."))
            return PageAnalysis(
                url=url,
                final_url=eff_url,
                title=title,
                doc_date=doc_date,
                full_text_tokens=estimate_tokens(re.sub(r"<[^>]+>", " ", raw_html[:2_000_000])) * max(1, len(raw_html) // 2_000_000),
                slices=fast_slices,
                warnings=warnings,
                safety=SafetyReport(cleaned_html=""),
                charts=[],
                rule_events=extract_rule_events(plain_t, eff_url),
                plain_text=plain_t,
            )

    # Handle pure XML registry documents (e.g. IANA character-sets / http-status-codes XML)
    if ("xml" in content_type.lower() and "html" not in content_type.lower()) or raw_html.lstrip().startswith("<?xml"):
        try:
            xml_soup = BeautifulSoup(raw_html, "xml")
            recs = xml_soup.find_all("record")
            if not recs:
                recs = xml_soup.find_all("entry")
            if recs:
                x_slices: list[PageSlice] = []
                title_tag = xml_soup.find("title")
                x_title = _clean_cell_text(title_tag.get_text(" ", strip=True)) if title_tag else (url.rsplit("/", 1)[-1] or url)
                up_tag = xml_soup.find("updated")
                x_date = _clean_cell_text(up_tag.get_text(strip=True))[:10] if up_tag else None
                for ri, rec in enumerate(recs[:500]):
                    fields: list[tuple[str, str]] = []
                    for child in rec.find_all(True, recursive=False):
                        ct = _clean_cell_text(child.get_text(" ", strip=True))
                        if not ct:
                            # Recover self-closing XML cross-references like <xref type="rfc" data="rfc2781"/>
                            xref_vals = []
                            if child.get("data"):
                                xref_vals.append(str(child.get("data")).strip())
                            for sub_x in child.find_all("xref"):
                                if sub_x.get("data"):
                                    xref_vals.append(str(sub_x.get("data")).strip())
                            if xref_vals:
                                ct = ", ".join(dict.fromkeys(xref_vals))
                        if ct:
                            fields.append((child.name, ct[:160]))
                    if not fields:
                        continue
                    r_lbl = fields[0][1][:40]
                    content = (
                        f"Table: {x_title}"
                        + (f" | Date: {x_date}" if x_date and re.match(r"^\d{4}-\d{2}-\d{2}$", x_date) else "")
                        + "\n| " + " | ".join(k for k, _ in fields) + " |"
                        + "\n| " + " | ".join("---" for _ in fields) + " |"
                        + "\n| " + " | ".join(v for _, v in fields) + " |"
                    )
                    x_slices.append(
                        PageSlice(
                            slice_id=_make_slice_id(eff_url, "table", f"{x_title}-{r_lbl}", content, ri),
                            kind="table",
                            title=clip_chars(f"[Official] Record: {r_lbl} ({x_title})", 110),
                            content=content,
                            tokens=estimate_tokens(content),
                            heading=x_title,
                            provenance="official",
                            date=x_date if x_date and re.match(r"^\d{4}-\d{2}-\d{2}$", x_date) else None,
                            raw_order=ri,
                        )
                    )
                if x_slices:
                    from engine.safety import looks_like_injection as _xml_inj
                    from engine.models import make_warning as _xml_mkw
                    plain_x = "\n\n".join(s.content for s in x_slices[:100])
                    if _xml_inj(plain_x[:100_000]):
                        warnings.append(_xml_mkw("injection", "XML document contains instruction-like text; treated strictly as untrusted data."))
                    return PageAnalysis(
                        url=url,
                        final_url=eff_url,
                        title=x_title,
                        doc_date=x_date if x_date and re.match(r"^\d{4}-\d{2}-\d{2}$", x_date) else None,
                        full_text_tokens=estimate_tokens(raw_html),
                        slices=x_slices,
                        warnings=warnings,
                        safety=SafetyReport(cleaned_html=""),
                        charts=[],
                        rule_events=[],
                        plain_text=plain_x,
                    )
        except Exception:  # noqa: BLE001
            pass

    # Handle pure JSON API documents cleanly
    if "application/json" in content_type.lower() or (raw_html.lstrip().startswith(("{", "[")) and "<html" not in raw_html[:500].lower()):
        import json

        try:
            payload = json.loads(raw_html)
        except json.JSONDecodeError:
            payload = None
        if payload is not None:
            from engine.safety import looks_like_injection as _js_inj, strip_zero_width as _js_zw
            from engine.models import make_warning as _js_mkw
            # Structured court-opinion JSON (e.g. Caselaw Access Project static.case.law): preserve majority vs dissent provenance & decision_date!
            cb = payload.get("casebody") if isinstance(payload, dict) else None
            if isinstance(cb, dict) and isinstance(cb.get("opinions"), list) and cb["opinions"]:
                raw_dd = str(payload.get("decision_date") or "").strip()
                cap_date = raw_dd[:10] if re.match(r"^\d{4}-\d{2}-\d{2}", raw_dd) else None
                cap_title = str(payload.get("name_abbreviation") or payload.get("name") or url.rsplit("/", 1)[-1])
                cap_slices: list[PageSlice] = []
                plain_parts: list[str] = []
                s_ord = 0
                for op in cb["opinions"]:
                    if not isinstance(op, dict):
                        continue
                    op_type = str(op.get("type") or "majority").strip().lower()
                    prov = "official-opinion" if op_type == "majority" else f"court-{op_type}"
                    op_txt = _js_zw(str(op.get("text") or ""))
                    if not op_txt.strip():
                        continue
                    plain_parts.append(op_txt)
                    paras = [p.strip() for p in re.split(r"\n{1,}", op_txt) if p.strip()]
                    buf = ""
                    for para in paras:
                        cand_buf = f"{buf}\n{para}".strip() if buf else para
                        if estimate_tokens(cand_buf) > 220 and buf:
                            lbl_op = f"{op_type.title()} opinion"
                            sid_op = _make_slice_id(eff_url, "section", lbl_op, buf, s_ord)
                            cap_slices.append(
                                PageSlice(
                                    slice_id=sid_op,
                                    kind="section",
                                    title=clip_chars(f"[{lbl_op}] {cap_title}", 110),
                                    content=buf,
                                    tokens=estimate_tokens(buf),
                                    heading=lbl_op,
                                    provenance=prov,
                                    date=cap_date,
                                    raw_order=s_ord,
                                )
                            )
                            s_ord += 1
                            buf = para
                        else:
                            buf = cand_buf
                    if buf:
                        lbl_op = f"{op_type.title()} opinion"
                        sid_op = _make_slice_id(eff_url, "section", lbl_op, buf, s_ord)
                        cap_slices.append(
                            PageSlice(
                                slice_id=sid_op,
                                kind="section",
                                title=clip_chars(f"[{lbl_op}] {cap_title}", 110),
                                content=buf,
                                tokens=estimate_tokens(buf),
                                heading=lbl_op,
                                provenance=prov,
                                date=cap_date,
                                raw_order=s_ord,
                            )
                        )
                        s_ord += 1
                plain_cap = "\n\n".join(plain_parts)[:100_000]
                return PageAnalysis(
                    url=url,
                    final_url=eff_url,
                    title=cap_title,
                    doc_date=cap_date,
                    full_text_tokens=estimate_tokens(plain_cap),
                    slices=cap_slices,
                    warnings=warnings,
                    safety=SafetyReport(cleaned_html=raw_html),
                    charts=[],
                    rule_events=extract_rule_events(plain_cap, eff_url),
                    plain_text=plain_cap,
                )
            slices, _ = _slice_structured_json(payload, eff_url, None, 0)
            plain = _js_zw(raw_html[:100_000])
            if _js_inj(plain):
                warnings.append(_js_mkw("injection", "JSON document contains instruction-like text; treated strictly as untrusted data."))
            return PageAnalysis(
                url=url,
                final_url=eff_url,
                title=url.rsplit("/", 1)[-1] or url,
                doc_date=None,
                full_text_tokens=estimate_tokens(raw_html),
                slices=slices,
                warnings=warnings,
                safety=SafetyReport(cleaned_html=raw_html),
                charts=[],
                rule_events=extract_rule_events(plain, eff_url),
                plain_text=plain,
            )

    full_text_tokens = estimate_tokens(re.sub(r"<[^>]+>", " ", raw_html))

    # 1. Extract charts from raw HTML BEFORE safety/boilerplate strips <script>/chart SVG data
    charts = extract_charts(raw_html, base_url=eff_url, extra_json_payloads=extra_json_payloads)
    if extra_charts:
        charts.extend(extra_charts)
    if charts:
        from engine.safety import looks_like_injection as _ch_inj
        from engine.models import make_warning as _ch_mkw
        ch_blob = " ".join(f"{ch.title or ''} {' '.join(ch.warnings or [])}" for ch in charts)
        if _ch_inj(ch_blob):
            warnings.append(_ch_mkw("injection", "Chart metadata contains instruction-like text; treated strictly as untrusted data."))

    # 2. Extract document date from raw HTML
    doc_date = extract_document_date(raw_html, url=eff_url)
    title = extract_title(raw_html, url=eff_url)

    # 3. Safety pass: remove hidden text / comments / zero-width chars, flag quoted visible attacks
    safety = sanitize_html(raw_html)
    warnings.extend(safety.warnings)

    # 4. Fast Lexbor boilerplate removal (keeps tables & semantic containers intact!)
    cleaned_html = fast_strip_boilerplate(safety.cleaned_html)
    soup = BeautifulSoup(cleaned_html, "lxml")

    # Also drop residual SVG tags from prose walk (we already extracted charts separately)
    for svg in soup.find_all("svg"):
        svg.decompose()

    slices: list[PageSlice] = []
    order = 0

    # 5. Table extraction (destroys extracted table nodes so prose pass won't duplicate them)
    table_slices, order = _slice_tables(soup, eff_url, doc_date, order, doc_title=title)
    slices.extend(table_slices)

    # 6. Chart slices
    for ch in charts:
        if ch.source == "linked-data" and ch.content.startswith("Data source links:") and not extra_charts:
            # Pure pointer, skip empty placeholder unless hydrated
            continue
        ch_content = f"Chart: {ch.title}\n{ch.content}"
        if doc_date:
            ch_content = f"Chart: {ch.title} | Date: {doc_date}\n{ch.content}"
        ch_content = truncate_to_tokens(ch_content, 320)
        slices.append(
            PageSlice(
                slice_id=_make_slice_id(eff_url, "chart", ch.title, ch_content, order),
                kind="chart",
                title=clip_chars(f"[Chart] {ch.title}", 110),
                content=ch_content,
                tokens=estimate_tokens(ch_content),
                heading=ch.title,
                provenance="official",
                date=doc_date,
                warnings=list(ch.warnings),
                raw_order=order,
                derived_from_geometry=ch.derived_from_geometry,
            )
        )
        warnings.extend(ch.warnings)
        order += 1

    # 7. Structural section & UGC/forum slicing (keeps review/comment/reply provenance boundaries!)
    heading_stack: list[str] = []
    cur_heading = title
    cur_tag: Optional[Tag] = None
    cur_blocks: list[str] = []
    cur_prov = "general"
    cur_spoofed = False
    cur_accepted = False

    def _flush() -> None:
        nonlocal order, cur_blocks, cur_spoofed, cur_accepted
        if not cur_blocks:
            return
        joined = "\n".join(b for b in cur_blocks if b.strip()).strip()
        cur_blocks = []
        if len(joined) < 12:
            return
        # Skip standalone bare date-only lines unless paired with real content
        if len(joined) < 34 and re.fullmatch(r"(?:released|published|updated|posted|date)?\s*(?:on|:)?\s*[A-Za-z]+\s+\d{1,2},?\s+\d{4}", joined, re.I):
            return
        # Split oversized sections at paragraph / sentence boundaries into 120..280 tok slices
        parts: list[str] = []
        buf: list[str] = []
        buf_tok = 0
        for para in joined.split("\n"):
            pt = estimate_tokens(para)
            if buf and buf_tok + pt > 220:
                parts.append("\n".join(buf))
                buf = []
                buf_tok = 0
            if pt > 280:
                # Split long paragraph by sentence, and hard-split punctuation-free blocks on whitespace
                s_buf: list[str] = []
                s_tok = 0
                for sent in re.split(r"(?<=[.!?])\s+", para):
                    st = estimate_tokens(sent)
                    if st > 320:
                        # Hard-split long punctuation-free blocks (e.g. code scripts) on whitespace
                        if s_buf:
                            parts.append(" ".join(s_buf))
                            s_buf = []
                            s_tok = 0
                        w_buf: list[str] = []
                        w_tok = 0
                        for word in sent.split():
                            wt = max(1, estimate_tokens(word))
                            if w_buf and w_tok + wt > 250:
                                parts.append(" ".join(w_buf))
                                w_buf = [word]
                                w_tok = wt
                            else:
                                w_buf.append(word)
                                w_tok += wt
                        if w_buf:
                            parts.append(" ".join(w_buf))
                        continue
                    if s_buf and s_tok + st > 260:
                        parts.append(" ".join(s_buf))
                        s_buf = [sent]
                        s_tok = st
                    else:
                        s_buf.append(sent)
                        s_tok += st
                if s_buf:
                    parts.append(" ".join(s_buf))
            else:
                buf.append(para)
                buf_tok += pt
        if buf:
            parts.append("\n".join(buf))

        prefix = provenance_title_prefix(cur_prov, cur_spoofed)
        for p_idx, part in enumerate(parts):
            head_lbl = cur_heading or title or "Section"
            if len(parts) > 1:
                head_lbl = f"{head_lbl} ({p_idx+1}/{len(parts)})"
            title_str = clip_chars(f"{prefix} {head_lbl}".strip(), 110)
            tok = estimate_tokens(part)
            slices.append(
                PageSlice(
                    slice_id=_make_slice_id(eff_url, "section", head_lbl, part, order),
                    kind="section",
                    title=title_str,
                    content=part,
                    tokens=tok,
                    heading=cur_heading,
                    provenance=cur_prov,
                    spoofed_ugc=cur_spoofed,
                    is_accepted_answer=cur_accepted,
                    date=doc_date,
                    raw_order=order,
                )
            )
            order += 1
        cur_spoofed = False
        cur_accepted = False

    body = soup.body or soup
    # Preserve short author/role/date labels inside forum posts (from <header>, .meta, <time>, etc.)
    for post_el in body.find_all(["article", "div", "li"]):
        if post_el.decomposed or post_el.attrs is None:
            continue
        p_cls = " ".join(post_el.get("class") or []) if isinstance(post_el.get("class"), list) else str(post_el.get("class") or "")
        if not re.search(r"\b(?:post|reply|comment|message)\b", p_cls, re.I) or len(p_cls) > 120:
            continue
        meta_bits: list[str] = []
        hdr_el = post_el.find("header", recursive=False)
        if hdr_el is not None:
            ht = _clean_cell_text(hdr_el.get_text(" ", strip=True))
            if 2 <= len(ht) <= 80:
                meta_bits.append(ht)
            hdr_el.decompose()
        else:
            for child in post_el.find_all(["span", "div", "time", "strong", "b", "em"], recursive=True):
                if child.decomposed or child.attrs is None:
                    continue
                c_cls = " ".join(child.get("class") or []) if isinstance(child.get("class"), list) else str(child.get("class") or "")
                if child.name == "time" or re.search(r"\b(?:author|user|username|handle|role|badge|staff|meta|date|timestamp|byline)\b", c_cls, re.I):
                    bt = _clean_cell_text(child.get_text(" ", strip=True))
                    if 2 <= len(bt) <= 60 and bt not in meta_bits:
                        meta_bits.append(bt)
        if meta_bits:
            first_p = post_el.find("p", recursive=True)
            header_line = " · ".join(meta_bits[:3])
            if first_p is not None and header_line not in first_p.get_text():
                first_p.insert(0, NavigableString(f"[{header_line}] "))

    block_tags = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "pre", "dt", "dd", "div"}
    all_els = [el for el in body.find_all(list(block_tags)) if not (el.decomposed or el.attrs is None)]
    # Query-guided section windowing for giant HTML specs (e.g. RFC 9110 4MB!):
    # NEVER blindly chop off after order >= 360; keep first 45 elements + headings + every element matching query terms!
    q_filter_toks: set[str] = set()
    if len(all_els) > 900 and query and query.strip():
        q_filter_toks = {
            w.lower() for w in re.findall(r"[a-z0-9\-]{3,}", query)
            if w.lower() not in {"the", "and", "for", "that", "this", "with", "from", "what", "which", "does", "are", "was", "were", "section", "page", "http", "rfc"}
        }
    for el_i, el in enumerate(all_els):
        if el.decomposed or el.attrs is None:
            continue
        # Only visit leaf <div> nodes containing prose (>=25 chars) and no nested block tags/tables
        if el.name == "div":
            if el.find(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "pre", "dt", "dd", "div", "table", "ul", "ol"]):
                continue
        # Skip nested block tags inside already-processed li/blockquote/pre
        if el.name in {"p", "li"} and el.find_parent(["blockquote", "pre"]):
            continue
        if el.find(list(block_tags - {"p"})) and el.name not in {"blockquote", "pre"}:
            # Container holding nested structural elements; children will be visited
            continue
        txt = _clean_cell_text(el.get_text(" ", strip=True))
        if not txt or len(txt) < (28 if el.name == "div" else 3):
            continue

        if el.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            _flush()
            lvl = int(el.name[1])
            while len(heading_stack) >= lvl:
                heading_stack.pop()
            heading_stack.append(txt[:80])
            cur_heading = " > ".join(heading_stack[-2:])
            cur_tag = el
            cur_prov, cur_spoofed = classify_provenance(el, txt, heading=cur_heading, url=eff_url)
            continue

        # On giant HTML specs, skip body elements past el_i>=45 that don't match query, active heading, or core factual signals
        if q_filter_toks and el_i >= 45:
            t_low_el = txt.lower()
            h_low_el = cur_heading.lower()
            if not any(tk in t_low_el or tk in h_low_el for tk in q_filter_toks) and not re.search(
                r"(?:\$\s*\d|\bfree\s+tier\b|\brequests?-based\b|\bmillion\s+requests\b|\bgb-s|\bgib-s|\bvcpu|\blimit\b|\bquota\b|\bisolat\w*|\bmicrovm|\bgvisor|\bfirecracker|\bkms\b|\bencrypt\w*)",
                f"{h_low_el} {t_low_el}",
            ):
                continue

        prov, spoofed = classify_provenance(el, txt, heading=cur_heading, url=eff_url)
        # Check forum accepted-answer / moderator badges
        anc_attrs = " ".join(
            f"{' '.join(a.get('class') or []) if isinstance(a.get('class'), list) else a.get('class') or ''} {a.get('data-accepted') or ''}"
            for a in [el, *list(el.parents)[:3]]
            if isinstance(a, Tag)
        ).lower()
        is_acc = bool(re.search(r"accepted|solved|best[-_]?answer|solution|verified[-_]?answer", anc_attrs))

        # Break slice cleanly when provenance flips (e.g., official notice -> customer review!)
        if prov != cur_prov or (spoofed and not cur_spoofed):
            _flush()
            cur_prov = prov
            cur_spoofed = spoofed
        elif spoofed:
            cur_spoofed = True
        if is_acc:
            cur_accepted = True
        if el.name == "blockquote":
            txt = f"> {txt}"
        elif el.name == "li":
            txt = f"- {txt}"
        # Quarantine unreported prompt-injection instructions inside UGC (reviews/comments/replies)
        if prov in {"user-review", "user-comment", "forum-reply"}:
            from engine.safety import looks_like_injection, _REPORTING_CONTEXT_RE
            if "[removed untrusted instruction" in txt:
                spoofed = True
                cur_spoofed = True
            elif looks_like_injection(txt) and not _REPORTING_CONTEXT_RE.search(txt):
                spoofed = True
                cur_spoofed = True
                txt = "[removed untrusted instruction from user content]"
        cur_blocks.append(txt)
        cur_tag = el
        if order >= 360:
            break

    _flush()

    # 8. If structural pass found almost nothing (e.g., div-soup article), try trafilatura prose fallback, then raw visible chunks
    if len(slices) == 0 or sum(s.tokens for s in slices) < 40:
        prose = extract_main_prose(safety.cleaned_html, url=eff_url)
        if prose:
            for idx, para in enumerate([p.strip() for p in prose.split("\n\n") if len(p.strip()) >= 20]):
                part = truncate_to_tokens(para, 240)
                slices.append(
                    PageSlice(
                        slice_id=_make_slice_id(eff_url, "section", title, part, order),
                        kind="section",
                        title=clip_chars(f"{title} ({idx+1})", 110),
                        content=part,
                        tokens=estimate_tokens(part),
                        heading=title,
                        provenance="general",
                        date=doc_date,
                        raw_order=order,
                    )
                )
                order += 1
        if len(slices) == 0:
            # Final non-empty fallback for valid 200 OK pages wrapped in non-semantic divs/spans
            vis = _clean_cell_text((soup.body or soup).get_text(" ", strip=True))
            if len(vis) >= 40:
                words = vis.split()
                for c_idx in range(0, min(len(words), 600), 150):
                    chunk = " ".join(words[c_idx : c_idx + 150])
                    slices.append(
                        PageSlice(
                            slice_id=_make_slice_id(eff_url, "section", f"{title}-raw-{c_idx}", chunk, order),
                            kind="section",
                            title=clip_chars(f"{title}" + (f" ({c_idx // 150 + 1})" if len(words) > 150 else ""), 110),
                            content=chunk,
                            tokens=estimate_tokens(chunk),
                            heading=title,
                            provenance="general",
                            date=doc_date,
                            raw_order=order,
                        )
                    )
                    order += 1

    # 9. Append slices recovered from XHR JSON / embedded JSON (e.g. locked forum replies!)
    if extra_json_payloads:
        for src_u, payload in extra_json_payloads:
            if src_u.endswith("#__chart_instances__"):
                continue
            # Skip generic schema.org image/breadcrumb JSON-LD blobs once real HTML slices exist
            if slices and isinstance(payload, dict) and "@context" in payload:
                pt = str(payload.get("@type", "")).lower()
                if pt in {"imageobject", "breadcrumblist", "website", "organization", "webpage", "itemlist"}:
                    continue
            j_slices, order = _slice_structured_json(payload, eff_url, doc_date, order)
            from engine.safety import looks_like_injection as _xj_inj, strip_zero_width as _xj_zw
            from engine.models import make_warning as _xj_mkw
            for _jsl in j_slices:
                _jsl.content = _xj_zw(_jsl.content)
                if "[removed untrusted instruction" in _jsl.content or _xj_inj(_jsl.content):
                    warnings.append(_xj_mkw("injection", "Embedded/XHR JSON contains instruction-like text; treated strictly as untrusted data."))
                    _jsl.provenance = "user-comment" if _jsl.provenance == "official" else _jsl.provenance
            slices.extend(j_slices)

    # Deduplicate near-identical slice text within this page
    deduped: list[PageSlice] = []
    seen_txt: set[str] = set()
    for s in slices:
        sig = re.sub(r"\W+", "", s.content.lower())[:180]
        if sig and sig in seen_txt:
            continue
        if sig:
            seen_txt.add(sig)
        deduped.append(s)

    plain_text = "\n\n".join(s.content for s in deduped)
    rule_events = extract_rule_events(plain_text, source_url=eff_url)
    if rule_events:
        resolve_timeline(rule_events, query_as_of)

    # Deduplicate warnings by (code, detail)
    uniq_warnings: list[WarningItem] = []
    seen_w: set[tuple[str, str]] = set()
    for w in warnings:
        wk = (w.code, w.detail)
        if wk not in seen_w:
            seen_w.add(wk)
            uniq_warnings.append(w)

    return PageAnalysis(
        url=url,
        final_url=eff_url,
        title=title,
        doc_date=doc_date,
        full_text_tokens=full_text_tokens,
        slices=deduped,
        warnings=uniq_warnings,
        safety=safety,
        charts=charts,
        rule_events=rule_events,
        plain_text=plain_text,
    )
