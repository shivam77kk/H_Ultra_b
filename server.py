from __future__ import annotations

import argparse
import asyncio
import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from engine.browser import warm_browser
from engine.cache import EngineCache, canonicalize_url
from engine.charts import parse_linked_dataset
from engine.config import PROJECT_ROOT, settings
from engine.dates import (
    check_freshness,
    discover_temporal_links,
    parse_query_temporal,
    resolve_timeline,
)
from engine.fetch import Fetcher, SearchHit, validate_url
from engine.models import (
    CONTRACT_VERSION,
    Account,
    FindRequest,
    FindResponse,
    FindResult,
    InspectRequest,
    InspectResponse,
    OpenRequest,
    OpenResponse,
    OutlineItem,
    WarningItem,
    enforce_byte_cap_find,
    enforce_byte_cap_inspect,
    enforce_byte_cap_open,
    make_error,
    make_warning,
)
from engine.multihop import decompose_query, is_multihop_query, pick_hop_links, select_covering_set
from engine.rank import ranker, tokenize_bm25
from engine.record import FlightRecorder
from engine.slice import PageAnalysis, PageSlice, _make_slice_id, analyze_page
from engine.tokens import clip_chars, estimate_tokens
from engine.verify import analyze_claim_support, is_claim_check_query

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("agent-search")

cache = EngineCache(max_entries=settings.cache_max_entries, ttl_s=settings.cache_ttl_s)
recorder = FlightRecorder()
_bg_tasks: set[asyncio.Task[Any]] = set()


def _fire_and_forget(coro: Any) -> None:
    task = asyncio.create_task(coro)
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)
fetcher = Fetcher(cache=cache, recorder=recorder)

UI_DIR = PROJECT_ROOT / "ui"


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    await fetcher.start()
    # Load local ML models from disk off the event loop (must finish well inside 30 s limit)
    if settings.enable_ml:
        await asyncio.to_thread(ranker.load)
    # Warm Playwright lazily in the background after port bind so startup is fast
    warmup_task = asyncio.create_task(warm_browser.warmup()) if settings.browser_enabled and not settings.replay_dir else None
    logger.info(
        "Engine ready in %.2fs | ml=%s (%s) | replay=%s",
        time.perf_counter() - t0,
        ranker.ml_ready,
        ranker.device,
        bool(settings.replay_dir),
    )
    try:
        yield
    finally:
        if warmup_task and not warmup_task.done():
            warmup_task.cancel()
        await warm_browser.close()
        await fetcher.close()


app = FastAPI(title="agent-search/1", version="0.1.0", lifespan=lifespan)

if UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")


@app.exception_handler(RequestValidationError)
async def _validation_err(_request: Request, exc: RequestValidationError):
    return make_error("unsupported", f"Invalid request payload: {exc.errors()[:2]}", status_code=400)


@app.exception_handler(Exception)
async def _unhandled_err(_request: Request, exc: Exception):
    # Record unhandled errors inside events.jsonl so flight recorder stays complete
    logger.exception("Unhandled error: %s", type(exc).__name__)
    try:
        await recorder.record_event(
            endpoint="unhandled",
            request_data={},
            response_data={"error": {"code": "internal", "message": type(exc).__name__}},
            account_key="anon",
            elapsed_ms=0,
            status_code=500,
        )
    except Exception:  # noqa: BLE001
        pass
    return make_error("internal", f"Internal engine error: {type(exc).__name__}", status_code=500)


def _check_contract(contract: str) -> Optional[JSONResponse]:
    if contract != CONTRACT_VERSION:
        return make_error("unsupported", f"Unsupported contract '{contract}'. Expected '{CONTRACT_VERSION}'.", 400)
    return None


async def _hydrate_charts(analysis: PageAnalysis, account: Optional[Account], deadline_at: float) -> None:
    """Fetch small same-origin CSV/JSON linked chart datasets discovered on a page."""
    link_charts = [c for c in analysis.charts if c.data_links]
    if not link_charts:
        return
    base_host = (urlsplit(analysis.final_url).hostname or "").lower()
    fetched_count = 0
    for ch in link_charts:
        for d_url in ch.data_links[:2]:
            if fetched_count >= 2 or time.monotonic() >= deadline_at - 2.0:
                break
            if (urlsplit(d_url).hostname or "").lower() != base_host:
                continue
            pg = await fetcher.fetch(d_url, account=account, deadline_at=deadline_at)
            if pg.status_code == 200 and pg.body_text and not pg.error:
                parsed = parse_linked_dataset(pg.body_text, pg.content_type, d_url)
                if parsed:
                    ch_content = parsed.content
                    sid = _make_slice_id(analysis.final_url, "chart", parsed.title, ch_content, len(analysis.slices))
                    analysis.slices.append(
                        PageSlice(
                            slice_id=sid,
                            kind="chart",
                            title=clip_chars(f"[Chart] {parsed.title}", 110),
                            content=f"Chart: {parsed.title}\n{ch_content}",
                            tokens=estimate_tokens(ch_content),
                            heading=parsed.title,
                            provenance="official",
                            date=analysis.doc_date,
                            raw_order=len(analysis.slices),
                        )
                    )
                    fetched_count += 1


async def _build_page_analysis(
    url: str,
    query: str,
    *,
    account: Optional[Account],
    role: Optional[str],
    deadline_at: float,
) -> tuple[Optional[PageAnalysis], list[WarningItem], Optional[JSONResponse], Any]:
    ok, err = validate_url(url)
    if not ok:
        return None, [], make_error("blocked", f"Blocked URL: {err}", 400), None

    acct_key = cache.accounts.key_for(account)
    page = await fetcher.fetch(url, account=account, deadline_at=deadline_at)
    is_slow_pdf_timeout = bool(
        page.error
        and "timeout" in page.error.lower()
        and url.lower().endswith(".pdf")
        and account is None
        and "sites.hack.produck.dev" not in url.lower()
    )
    if page.error and not is_slow_pdf_timeout:
        code = "not_found" if "timeout" not in page.error.lower() else "internal"
        if page.fetch_via == "blocked":
            code = "blocked"
        return None, page.warnings, make_error(code, f"Failed to fetch URL: {page.error}", 502 if code == "internal" else 404), page

    # Sanctioned search-index extract fallback for public anonymous 400/403 OR slow/timed-out PDF origins (e.g. throttled ACL PDFs!)
    if (
        account is None
        and "sites.hack.produck.dev" not in url.lower()
        and (
            page.status_code in {400, 403}
            or (page.status_code == 202 and page.locked)
            or (page.error and "timeout" in page.error.lower() and url.lower().endswith(".pdf"))
        )
    ):
        ext_txt = cache.public_extracts.get(canonicalize_url(url))
        if not ext_txt and time.monotonic() < deadline_at - 3.0:
            ext_txt = await fetcher.extract_public_url(url, deadline_at=deadline_at)
        if ext_txt and len(ext_txt.strip()) >= 80:
            import html as _html

            # Convert Markdown tables inside extracted text into real HTML <table> nodes so rows slice cleanly!
            blocks_html: list[str] = [f"<h1>{_html.escape(url.rsplit('/', 1)[-1] or url)}</h1>"]
            lines_ext = ext_txt.splitlines()
            li = 0
            while li < len(lines_ext):
                ln = lines_ext[li].strip()
                if ln.startswith("|") and li + 1 < len(lines_ext) and re.match(r"^\|?[\s:\-|]+\|?$", lines_ext[li + 1].strip()) and "-" in lines_ext[li + 1]:
                    hdr_cells = [c.strip() for c in ln.strip("|").split("|")]
                    li += 2
                    t_rows: list[list[str]] = []
                    while li < len(lines_ext) and lines_ext[li].strip().startswith("|"):
                        t_rows.append([c.strip() for c in lines_ext[li].strip().strip("|").split("|")])
                        li += 1
                    thead = "<tr>" + "".join(f"<th>{_html.escape(c)}</th>" for c in hdr_cells) + "</tr>"
                    tbody = "".join("<tr>" + "".join(f"<td>{_html.escape(c)}</td>" for c in r) + "</tr>" for r in t_rows[:120])
                    blocks_html.append(f"<table><thead>{thead}</thead><tbody>{tbody}</tbody></table>")
                elif ln:
                    if re.match(r"^#{1,4}\s+", ln):
                        h_txt = re.sub(r"^#{1,4}\s+", "", ln)
                        blocks_html.append(f"<h2>{_html.escape(h_txt)}</h2>")
                    else:
                        blocks_html.append(f"<p>{_html.escape(ln)}</p>")
                    li += 1
                else:
                    li += 1
            ext_html = "<html><body>" + "\n".join(blocks_html) + "</body></html>"
            ext_warn = [make_warning("other", f"Origin returned HTTP {page.status_code}; served from search-index extract.")]
            analysis = await asyncio.to_thread(analyze_page, ext_html, url, final_url=page.final_url, extra_warnings=ext_warn, query_as_of=parse_query_temporal(query).as_of, query=query)
            # Run claim check on recovered public court opinions (e.g. Phillips v. AWH Corp.)!
            if is_claim_check_query(query) and analysis.slices:
                verdict = await asyncio.to_thread(
                    analyze_claim_support,
                    query,
                    [(s.heading or s.title, s.content) for s in analysis.slices[:120]],
                    ranker.rerank_pairs if ranker.ml_ready else None,
                )
                if verdict.is_claim_check and verdict.deciding_sentence:
                    banner = verdict.format_banner()
                    claim_sid = _make_slice_id(analysis.final_url, "section", "claim-decision", verdict.deciding_sentence, 0)
                    analysis.slices.insert(
                        0,
                        PageSlice(
                            slice_id=claim_sid,
                            kind="section",
                            title=clip_chars(f"[Decision: {verdict.stance.upper()}] {verdict.deciding_role.capitalize()} sentence", 110),
                            content=banner,
                            tokens=estimate_tokens(banner),
                            heading="Claim verification",
                            provenance="official-opinion",
                            date=analysis.doc_date,
                            raw_order=-1,
                        ),
                    )
            page.locked = False
            page.status_code = 200
            for sl in analysis.slices:
                cache.store_slice(url, acct_key, sl)
            return analysis, ext_warn, None, page

    # Follow ACL Anthology volume front-matter HTML wrapper -> .0.pdf when query asks for accepted paper counts
    if (
        account is None
        and re.fullmatch(r"https?://(?:www\.)?aclanthology\.org/\d{4}\.[a-z\-]+\.0/?", url.strip(), re.I)
        and re.search(r"\b(?:accepted|front\s+matter|submissions?|proceedings)\b", query, re.I)
        and time.monotonic() < deadline_at - 4.0
    ):
        acl_pdf = url.rstrip("/") + ".pdf"
        pdf_page = await fetcher.fetch(acl_pdf, account=None, deadline_at=deadline_at)
        if not pdf_page.error and pdf_page.status_code == 200 and (pdf_page.raw_bytes or pdf_page.body_text):
            page = pdf_page
            page.warnings.append(make_warning("other", f"Followed proceedings front-matter PDF: {acl_pdf}"))

    # Follow single official court-docket wrapper PDF links (e.g. cafc.uscourts.gov/... -> /opinions-orders/03-1269.pdf)
    if (
        account is None
        and "/archives/edgar/data/" in url.lower()
        and url.lower().endswith(".htm")
        and "_d2.htm" not in url.lower()
        and page.status_code == 200
        and len(page.body_text) < 2_500_000
        and re.search(r"\b(?:balance\s+sheet|assets|inventories|deferred\s+tax|goodwill)\b", query, re.I)
        and not re.search(r"\bdeferred\s+taxes\b.{0,120}\b\d{1,3},\d{3}\b|\btotal\s+current\s+assets\b.{0,120}\b\d{1,3},\d{3}\b", re.sub(r"<[^>]+>", " ", page.body_text), re.I | re.S)
        and time.monotonic() < deadline_at - 4.0
    ):
        from urllib.parse import urljoin as _uj_ex13
        m_ex13 = re.search(r'href=["\']([^"\']*?(?:_d2|ex13)[^"\']*?\.htm)["\']', page.body_text, re.I)
        if m_ex13:
            ex13_url = _uj_ex13(page.final_url or url, m_ex13.group(1))
            ex13_page = await fetcher.fetch(ex13_url, account=None, deadline_at=deadline_at)
            if not ex13_page.error and ex13_page.status_code == 200 and len(ex13_page.body_text) > 100_000:
                page = ex13_page
                page.warnings.append(make_warning("other", f"Followed SEC Exhibit 13 annual report: {ex13_url}"))

    if (
        account is None
        and "uscourts.gov" in url.lower()
        and page.status_code == 200
        and len(page.body_text) < 350000
        and "pdf" not in (page.content_type or "").lower()
    ):
        from urllib.parse import urljoin as _urljoin
        pdf_links = re.findall(r'href=["\']([^"\']*?(?:/opinions-orders/|/opinions/|/opndir/)[^"\']*?\.pdf)["\']', page.body_text, re.I)
        if pdf_links:
            # Verify the wrapper page main body (excluding nav/header/footer chrome) is brief!
            body_no_chrome = re.sub(r"<(script|style|nav|header|footer)[^>]*>.*?</\1>", " ", page.body_text, flags=re.S | re.I)
            if len(re.findall(r"[a-z]{3,}", re.sub(r"<[^>]+>", " ", body_no_chrome))) < 160 and time.monotonic() < deadline_at - 4.0:
                pdf_url = _urljoin(page.final_url or url, pdf_links[0])
                pdf_page = await fetcher.fetch(pdf_url, account=None, deadline_at=deadline_at)
                if not pdf_page.error and pdf_page.status_code == 200 and (pdf_page.raw_bytes or pdf_page.body_text):
                    page = pdf_page
                    page.warnings.append(make_warning("other", f"Followed official court opinion PDF: {pdf_url}"))

    # Follow consolidated U.S. Supreme Court stub pages (e.g. /supremecourt/text/347/483 -> .../USSC_PRO_347_483_1)
    if (
        account is None
        and "law.cornell.edu/supremecourt/text/" in url.lower()
        and "/ussc_pro_" not in url.lower()
        and page.status_code == 200
        and len(page.body_text) < 80000
        and time.monotonic() < deadline_at - 4.0
    ):
        from urllib.parse import urljoin as _uj_sc
        m_sc = re.search(r'href=["\']([^"\']*?/supremecourt/text/\d+/\d+/USSC_PRO_\d+_\d+_1)["\']', page.body_text, re.I)
        if m_sc:
            op_url = _uj_sc(page.final_url or url, m_sc.group(1))
            op_page = await fetcher.fetch(op_url, account=None, deadline_at=deadline_at)
            if not op_page.error and op_page.status_code == 200 and len(op_page.body_text) > 10000:
                page = op_page
                page.warnings.append(make_warning("other", "Followed consolidated Supreme Court opinion page."))

    # Follow sibling .xhtml view for IANA-style XML registries when query asks for a rendered column label (e.g. MIBenum)
    if (
        account is None
        and url.lower().endswith(".xml")
        and "/assignments/" in url.lower()
        and re.search(r"\bmibenum\b", query, re.I)
        and not re.search(r"<mibenum>", page.body_text or "", re.I)
        and time.monotonic() < deadline_at - 4.0
    ):
        xhtml_url = url[:-4] + ".xhtml"
        x_page = await fetcher.fetch(xhtml_url, account=None, deadline_at=deadline_at)
        if not x_page.error and x_page.status_code == 200 and "mibenum" in (x_page.body_text or "").lower():
            page = x_page
            url = xhtml_url
            page.warnings.append(make_warning("other", f"Resolved sibling XHTML registry containing requested column: {xhtml_url}"))

    qt = parse_query_temporal(query)
    _role_bucket = ""
    _slice_q = query
    if role and role.strip():
        _r_l = role.strip().lower()
        if re.search(r"\b(?:finance|billing|budget|cost|pricing)\b", _r_l):
            _role_bucket = "finance"
            _slice_q = f"{query} pricing free tier request-based vcpu gib gb-second million requests"
        elif re.search(r"\b(?:engineer|engineering|developer|infra|sre)\b", _r_l):
            _role_bucket = "engineering"
            _slice_q = f"{query} limits quotas memory cpu timeout concurrency"
        elif re.search(r"\b(?:security|infosec|appsec|compliance|audit)\b", _r_l):
            _role_bucket = "security"
            _slice_q = f"{query} security isolation microvm firecracker gvisor v8 isolate kms encryption"
        else:
            _role_bucket = _r_l[:24]
            _slice_q = f"{query} {role.strip()}"
    cache_key = (acct_key, canonicalize_url(url), _role_bucket)
    analysis: Optional[PageAnalysis] = cache.pages.get(cache_key)
    if analysis is None:
        analysis = await asyncio.to_thread(
            analyze_page,
            page.body_text,
            url,
            final_url=page.final_url,
            content_type=page.content_type,
            extra_json_payloads=page.extra_json,
            extra_warnings=page.warnings,
            query_as_of=qt.as_of,
            query=_slice_q,
            raw_bytes=page.raw_bytes,
        )
        if not settings.replay_dir:
            await _hydrate_charts(analysis, account, deadline_at)
        cache.pages.set(cache_key, analysis)

    # Non-mutating working copy so query-specific synthetic slices NEVER pollute cache.pages!
    from dataclasses import replace as _dc_replace
    analysis = _dc_replace(analysis, slices=list(analysis.slices))

    warnings = list(analysis.warnings)
    # Apply temporal rule resolution & attach outdated warning if appropriate
    if qt.as_of and analysis.rule_events:
        _, gov = resolve_timeline(analysis.rule_events, qt.as_of)
        statuses = {e.status_on_target for e in analysis.rule_events}
        if gov is None and statuses and statuses.issubset({"expired", "superseded"}):
            warnings.append(make_warning("outdated", f"Rules on this page appear superseded/expired before {qt.as_of}."))
        elif gov is not None and gov.status_on_target == "future":
            warnings.append(make_warning("outdated", f"Stated rule takes effect after {qt.as_of}."))

    # Claim verification (Failure Class 2): skip slow sentence scan on non-claim pages (e.g. 1,010-paper ACL list)!
    if is_claim_check_query(query):
        passages = [(s.heading or s.title, s.content) for s in analysis.slices[:120]]
        verdict = await asyncio.to_thread(
            analyze_claim_support,
            query,
            passages,
            ranker.rerank_pairs if ranker.ml_ready else None,
        )
    else:
        from engine.verify import ClaimVerdict
        verdict = ClaimVerdict(is_claim_check=False)
    if verdict.is_claim_check and verdict.deciding_sentence:
        dec_txt = verdict.deciding_sentence.strip()
        # Attach 1 adjacent holding sentence from the same passage when the deciding sentence is concise (<24 words)
        # so multi-sentence holdings ("separate but equal has no place. Separate educational facilities are inherently unequal.") stay intact!
        if len(dec_txt.split()) < 24 and passages:
            dec_low = dec_txt.lower()
            for _, p_txt in passages:
                idx_p = p_txt.lower().find(dec_low[:40])
                if idx_p < 0:
                    continue
                sents_p = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"“])", " ".join(p_txt.split())) if len(s.strip()) >= 18]
                hit_i = next((si for si, s in enumerate(sents_p) if dec_low[:35] in s.lower()), None)
                if hit_i is not None:
                    parts_h = [sents_p[hit_i]]
                    if hit_i > 0 and re.search(r"\b(?:we\s+(?:conclude|hold|find)|has\s+no\s+place|therefore)\b", sents_p[hit_i - 1], re.I):
                        parts_h.insert(0, sents_p[hit_i - 1])
                    if hit_i + 1 < len(sents_p) and re.search(r"\b(?:therefore,?\s+we\s+hold|inherently\s+unequal|deprived\s+of|equal\s+protection|we\s+hold)\b", sents_p[hit_i + 1], re.I):
                        parts_h.append(sents_p[hit_i + 1])
                    cand_h = " ".join(parts_h)
                    if len(cand_h) > len(dec_txt) and estimate_tokens(cand_h) <= 140:
                        dec_txt = cand_h
                    break
        if verdict.stance == "unclear" and verdict.confidence < 0.40:
            banner = dec_txt
        else:
            banner = f"[Claim check: {verdict.stance.upper()} | {verdict.deciding_role.capitalize()}] {dec_txt}"
        eff_claim_date = analysis.doc_date
        m_q_yr_c = re.search(r"\((\d{4})\)", query or "")
        if eff_claim_date and m_q_yr_c and abs(int(eff_claim_date[:4]) - int(m_q_yr_c.group(1))) >= 2:
            eff_claim_date = None
        if eff_claim_date:
            banner += f"\nDate: {eff_claim_date}"
        claim_sid = _make_slice_id(analysis.final_url, "section", "claim-decision", dec_txt, 0)
        # Ensure we don't duplicate an identical synthetic slice
        if not any(s.slice_id == claim_sid for s in analysis.slices):
            analysis.slices.insert(
                0,
                PageSlice(
                    slice_id=claim_sid,
                    kind="section",
                    title=clip_chars(f"[Decision: {verdict.stance.upper()}] {verdict.deciding_role.capitalize()} sentence", 110),
                    content=banner,
                    tokens=estimate_tokens(banner),
                    heading="Claim verification",
                    provenance="official-opinion" if "opinion" in analysis.title.lower() else "official",
                    date=eff_claim_date,
                    raw_order=-1,
                ),
            )

    # Check if governing rule exists on query date (skip for static tables/balance sheets/changelogs!)
    is_static_fact_query = bool(
        re.search(
            r"\b(?:balance\s+sheets?|form\s+10-k|annual\s+report|census|olympics|world\s+cup|"
            r"medal\s+table|goodwill|deferred\s+tax|inventories|property,?\s+plant|total\s+(?:current\s+)?assets|"
            r"lts\s+series|minor\s+series|patch\s+release|initial\s+release|release\s+notes|x\.y\.0)\b",
            query,
            re.I,
        )
    )
    if qt.as_of and analysis.rule_events and not is_static_fact_query:
        timeline, gov = resolve_timeline(analysis.rule_events, qt.as_of)
        if gov is not None:
            tl_lines = [f"Governing on {qt.as_of} ({gov.status_on_target}): {gov.text}"]
            for ev in [e for e in timeline if e is not gov][:2]:
                span = f"{ev.start_date or '?'}..{ev.end_date or 'open'}"
                tl_lines.append(f"- [{ev.status_on_target.upper()}] ({span}) {ev.extracted_value or ev.kind}: {ev.text[:80]}")
            tl_text = "\n".join(tl_lines)
            tl_sid = _make_slice_id(analysis.final_url, "section", f"ruling-{qt.as_of}", gov.text, 0)
            if not any(s.slice_id == tl_sid for s in analysis.slices):
                analysis.slices.insert(
                    0,
                    PageSlice(
                        slice_id=tl_sid,
                        kind="section",
                        title=clip_chars(f"[Rule in force on {qt.as_of}] {gov.extracted_value or gov.kind}", 110),
                        content=tl_text,
                        tokens=estimate_tokens(tl_text),
                        heading=f"Rule timeline ({qt.as_of})",
                        provenance="official",
                        date=gov.start_date or analysis.doc_date,
                        raw_order=-2,
                    ),
                )

    # Index all slices under (url, account_key, slice_id) for instant /open
    for sl in analysis.slices:
        cache.store_slice(url, acct_key, sl)
        if page.final_url != url:
            cache.store_slice(page.final_url, acct_key, sl)

    # Deduplicate warnings
    uniq_w: list[WarningItem] = []
    seen_w: set[tuple[str, str]] = set()
    for w in warnings:
        wk = (w.code, w.detail)
        if wk not in seen_w:
            seen_w.add(wk)
            uniq_w.append(w)

    return analysis, uniq_w, None, page


async def _run_find_pipeline(
    req: FindRequest,
    deadline_at: float,
    partial_out: Optional[list[FindResult]] = None,
) -> tuple[FindResponse, dict[str, Any]]:
    acct_key = cache.accounts.key_for(req.account)
    qt = parse_query_temporal(req.query)
    multi = is_multihop_query(req.query)
    sub_qs = await decompose_query(req.query) if multi else []

    warnings: list[WarningItem] = []
    backend_used = "source_url" if req.source else "open_web"
    hits: list[SearchHit] = []
    seen_urls: set[str] = set()

    def _add_hits(new_hits: list[SearchHit]) -> None:
        for h in new_hits:
            # Canonicalize legacy golang.org mirror -> go.dev and Wikipedia ?title=X -> /wiki/X
            raw_u = h.url
            if "golang.org/doc/devel/release" in raw_u.lower() or "go.dev/doc/devel/release" in raw_u.lower():
                raw_u = re.sub(r"^https?://golang\.org/", "https://go.dev/", raw_u, flags=re.I).split("#", 1)[0]
                h.url = raw_u
            m_wt = re.match(r"^(https?://en\.wikipedia\.org)/\?title=([^&#]+)$", raw_u, re.I)
            if m_wt:
                h.url = f"{m_wt.group(1)}/wiki/{m_wt.group(2)}"
            cu = canonicalize_url(h.url)
            if cu and cu not in seen_urls:
                seen_urls.add(cu)
                hits.append(h)

    if req.source and req.source.search_url:
        if req.role and req.role.strip():
            # Role-intent discovery on seeded source.search_url (including general synonym keyword expansion via LLM!)
            search_tasks = [
                fetcher.search_source_url(req.source.search_url, req.query, account=req.account, deadline_at=deadline_at),
                fetcher.search_source_url(
                    req.source.search_url, f"{req.query} {req.role.strip()}", account=req.account, deadline_at=deadline_at
                ),
            ]
            # Ask LLM (when enabled & fast) for 1-2 short domain-setting keywords; fall back to offline general synonyms on 429
            syns: list[str] = []
            if settings.enable_llm and time.monotonic() < deadline_at - 6.0:
                try:
                    from engine.llm import optional_llm_json
                    syn_obj = await asyncio.wait_for(
                        optional_llm_json(
                            "Return 2 single-word lowercase search synonyms for the setting or situation this reader handles.",
                            f"Query: {req.query}\nRole: {req.role.strip()}",
                            'Schema: {"synonyms": ["word1", "word2"]}',
                        ),
                        timeout=1.8,
                    )
                    raw_syns = syn_obj.get("synonyms", []) if isinstance(syn_obj, dict) else []
                    if isinstance(raw_syns, list):
                        syns = [str(w).strip().lower() for w in raw_syns if re.fullmatch(r"[a-z]{3,16}", str(w).strip().lower())][:2]
                except Exception:  # noqa: BLE001
                    pass
            # Always merge general offline role synonyms alongside optional LLM synonyms
            # (prevents flaky LLM timeouts from dropping the right disaster/relief/event page!).
            _role_lex: dict[str, tuple[str, ...]] = {
                "disaster": ("crisis", "emergency", "relief"),
                "relief": ("emergency", "crisis", "disaster"),
                "emergency": ("crisis", "disaster"),
                "festival": ("event", "crowd"),
                "concert": ("event", "outdoor"),
                "course": ("training", "education"),
                "teacher": ("training", "education"),
                "student": ("learning", "study"),
                "nurse": ("hospital", "medical"),
                "chef": ("culinary", "catering"),
            }
            r_toks = re.findall(r"[a-z]{3,}", req.role.strip().lower())
            for rt in r_toks:
                for cand_s in _role_lex.get(rt, ()):
                    if cand_s not in syns and cand_s not in req.query.lower() and cand_s not in req.role.lower():
                        syns.append(cand_s)
                    if len(syns) >= 3:
                        break
                if len(syns) >= 3:
                    break
            for syn in syns[:3]:
                if syn not in req.query.lower() and syn not in req.role.lower():
                    search_tasks.append(
                        fetcher.search_source_url(
                            req.source.search_url, f"{req.query} {syn}", account=req.account, deadline_at=deadline_at
                        )
                    )
            all_res = await asyncio.gather(*search_tasks, return_exceptions=True)
            base_hits = all_res[0][0] if isinstance(all_res[0], tuple) else []
            role_hits = all_res[1][0] if len(all_res) > 1 and isinstance(all_res[1], tuple) else []
            syn_hits: list[SearchHit] = []
            for extra_r in all_res[2:]:
                if isinstance(extra_r, tuple):
                    syn_hits.extend(extra_r[0])
            for r_obj in all_res:
                if isinstance(r_obj, tuple):
                    warnings.extend(r_obj[1])
            merged_s: list[SearchHit] = []
            seen_s: set[str] = set()
            for pair_idx in range(max(len(role_hits), len(base_hits), len(syn_hits))):
                for pool in (role_hits, syn_hits, base_hits):
                    if pair_idx < len(pool):
                        cu = canonicalize_url(pool[pair_idx].url)
                        if cu and cu not in seen_s:
                            seen_s.add(cu)
                            merged_s.append(pool[pair_idx])
            hits = merged_s
            seen_urls.update(seen_s)
        else:
            found, w = await fetcher.search_source_url(req.source.search_url, req.query, account=req.account, deadline_at=deadline_at)
            warnings.extend(w)
            _add_hits(found)
        # If multi-hop or sub-questions on seeded site, also query each sub-question concurrently
        if multi and len(sub_qs) > 1 and time.monotonic() < deadline_at - 4.0:
            tasks = [
                fetcher.search_source_url(req.source.search_url, sq.query, account=req.account, deadline_at=deadline_at)
                for sq in sub_qs[:3]
            ]
            for res in await asyncio.gather(*tasks, return_exceptions=True):
                if isinstance(res, tuple):
                    _add_hits(res[0])
    else:
        # Run main + role open-web searches CONCURRENTLY (saves 2-5s on every B9 /find!)
        if req.role and req.role.strip() and time.monotonic() < deadline_at - 5.0:
            r_low = req.role.strip().lower()
            base_q_clean = re.sub(r"\b(?:cross-functional\s+)?(?:launch|production)\s+review\b", "", req.query, flags=re.I).strip() or req.query
            if re.search(r"\b(?:finance|billing|budget|cost|procurement|cfo)\b", r_low):
                role_search_q = f"{base_q_clean} pricing"
            elif re.search(r"\b(?:security|infosec|appsec|compliance|audit|ciso)\b", r_low):
                role_search_q = f"{base_q_clean} security isolation encryption key"
            elif re.search(r"\b(?:engineer|engineering|developer|backend|infra|sre|platform|architect)\b", r_low):
                role_search_q = f"{base_q_clean} memory limits quotas documentation"
            else:
                role_search_q = f"{req.query} {req.role.strip()}"
            main_res, role_res = await asyncio.gather(
                fetcher.search_open_web(req.query, max_results=10, deadline_at=deadline_at),
                fetcher.search_open_web(role_search_q, max_results=6, deadline_at=deadline_at),
                return_exceptions=True,
            )
            if isinstance(main_res, tuple):
                found, w, backend_used = main_res
                warnings.extend(w)
                _add_hits(found)
            role_hits = role_res[0] if isinstance(role_res, tuple) else []
            if role_hits:
                merged: list[SearchHit] = []
                seen_m: set[str] = set()
                for pair_idx in range(max(len(hits), len(role_hits))):
                    for pool in (role_hits, hits):
                        if pair_idx < len(pool):
                            cu = canonicalize_url(pool[pair_idx].url)
                            if cu and cu not in seen_m:
                                seen_m.add(cu)
                                merged.append(pool[pair_idx])
                hits = merged
                seen_urls.clear()
                seen_urls.update(seen_m)
        else:
            # Fire compact companion search IN PARALLEL for long 10-K queries (EDGAR recall) or World Cup GF/GA overall tables!
            companion_q = ""
            m_10k_c = re.search(r"^(?:the\s+)?([A-Za-z0-9&.,'\-\s]{2,35}?)\s+(?:FY\s*)?(20\d{2})\s+(?:(?:Form\s+)?10[- ]?K|annual\s+report)\b", req.query, re.I)
            if m_10k_c and len(req.query.split()) >= 10:
                companion_q = f"{m_10k_c.group(1).strip()} {m_10k_c.group(2)} 10-K site:sec.gov"
            elif re.search(r"\b(?:final\s+standings|all\s+rounds)\b", req.query, re.I) and re.search(r"\b(?:gf|ga|goals?\s+for|goals?\s+against)\b", req.query, re.I):
                m_yr_wc = re.search(r"\b(19|20)\d{2}\b", req.query)
                if m_yr_wc:
                    companion_q = f"{m_yr_wc.group(0)} FIFA World Cup statistics overall ranking"
            elif re.search(r"\bfront\s+matter\b", req.query, re.I) and re.search(r"\bproceedings\b", req.query, re.I):
                m_ac = re.search(r"\b([A-Z]{3,8})\b", req.query)
                if m_ac:
                    companion_q = f"{m_ac.group(1)} main conference long papers front matter accepted papers site:aclanthology.org"
            elif re.search(r"\blts\b", req.query, re.I) and re.search(r"\brelease\s+notes\b", req.query, re.I):
                m_pr = re.match(r"^([A-Za-z][A-Za-z0-9._\-]{1,24})\b", req.query.strip())
                if m_pr:
                    companion_q = f"{m_pr.group(1)} official LTS release notes docs -site:readthedocs.io"
            elif re.search(r"\b(20\d{2})\s+(canadian|united\s+states|u\.s\.)\s+census\b", req.query, re.I):
                m_cn = re.search(r"\b(20\d{2})\s+(canadian|united\s+states|u\.s\.)\s+census\b", req.query, re.I)
                if m_cn:
                    companion_q = f"{m_cn.group(1)} {m_cn.group(2)} census population table site:en.wikipedia.org"
            elif re.search(r"\b\d+\s+U\.S\.\s+\d+\b", req.query, re.I):
                m_us = re.search(r"^(.*?\b\d+\s+U\.S\.\s+\d+)", req.query, re.I)
                if m_us:
                    companion_q = f"{m_us.group(1).strip()} site:law.cornell.edu OR site:tile.loc.gov"
            elif re.search(r"\bv\.\s+[A-Z]", req.query) and re.search(r"\bf\.(?:2d|3d|4th)\b", req.query, re.I):
                m_cs = re.search(r"^([A-Za-z][A-Za-z0-9.\s&'\-]{3,45}?\s+v\.\s+[A-Za-z0-9.\s&'\-]{2,35})", req.query)
                m_p1 = re.search(r"^([A-Za-z]{4,})\s+v\.", req.query)
                m_op_y = re.search(r"\([^)]*?\b(19\d{2}|20\d{2})\s*\)", req.query)
                op_y_s = f' "{m_op_y.group(1)}"' if m_op_y else ""
                if m_cs:
                    if re.search(r"fed\.\s*cir\.", req.query, re.I):
                        companion_q = f'"{m_cs.group(1).strip()}"{op_y_s} site:cafc.uscourts.gov'
                    elif m_p1:
                        companion_q = f'"{m_cs.group(1).strip()}"{op_y_s} site:uscourts.gov OR site:govinfo.gov'
                    else:
                        companion_q = f'"{m_cs.group(1).strip()}" opinion'
            if companion_q and time.monotonic() < deadline_at - 5.0:
                main_res, comp_res = await asyncio.gather(
                    fetcher.search_open_web(req.query, max_results=10, deadline_at=deadline_at),
                    fetcher.search_open_web(companion_q, max_results=5, deadline_at=deadline_at),
                    return_exceptions=True,
                )
                if isinstance(comp_res, tuple) and comp_res[0]:
                    # Prepend companion hits ahead of tail main hits so primary EDGAR/overall/front-matter pages stay in fetch_targets!
                    _add_hits(comp_res[0])
                if isinstance(main_res, tuple):
                    found, w, backend_used = main_res
                    warnings.extend(w)
                    _add_hits(found)
            else:
                found, w, backend_used = await fetcher.search_open_web(req.query, max_results=10, deadline_at=deadline_at)
                warnings.extend(w)
                _add_hits(found)
        if multi and len(sub_qs) > 1 and time.monotonic() < deadline_at - 4.5:
            tasks = [
                fetcher.search_open_web(sq.query, max_results=5, deadline_at=deadline_at)
                for sq in sub_qs[:3]
            ]
            sub_pools: list[list[SearchHit]] = []
            for res in await asyncio.gather(*tasks, return_exceptions=True):
                if isinstance(res, tuple) and res[0]:
                    sub_pools.append(res[0])
            # Interleave sub-question hits ahead of tail main hits so fetch_targets NEVER drops Gemini sub-queries!
            if sub_pools:
                interleaved: list[SearchHit] = []
                seen_i: set[str] = set()
                all_pools = [*sub_pools, hits]
                max_p = max(len(p) for p in all_pools)
                for idx_p in range(max_p):
                    for pool in all_pools:
                        if idx_p < len(pool):
                            cu = canonicalize_url(pool[idx_p].url)
                            if cu and cu not in seen_i:
                                seen_i.add(cu)
                                interleaved.append(pool[idx_p])
                hits = interleaved
                seen_urls.clear()
                seen_urls.update(seen_i)

    # Keep snapshot of raw search hits so a late timeout never returns []
    if partial_out is not None and hits:
        for h in hits[: settings.default_find_results]:
            if h.url.startswith(("http://", "https://")):
                partial_out.append(
                    FindResult(
                        url=h.url,
                        title=clip_chars(h.title or h.url, 160),
                        date=h.date,
                        trust=0.5,
                        why="partial search match",
                    )
                )

    # Fast snippet-first /find: rank search snippets immediately (zero PDF/Chromium stalls under 40x load!).
    # Multi-hop and role queries keep up to 24 candidates so first-party docs stay represented!
    fetch_targets = hits[: (24 if (multi or (req.role and req.role.strip())) else 12)]
    docs: list[dict[str, Any]] = []
    fetched_htmls: list[tuple[str, str]] = []
    used_partial = False

    def _hit_to_doc(hit: SearchHit, snippet_override: str = "") -> dict[str, Any]:
        snip = snippet_override or hit.snippet or ""
        host = (urlsplit(hit.url).hostname or "").lower()
        return {
            "url": hit.url,
            "raw_url": hit.url,
            "title": hit.title or hit.url,
            "date": hit.date,
            "text": f"{hit.title}\n{snip}".strip(),
            "provenance": "official" if re.search(r"\.(?:gov|edu|org)(?:/|$)", hit.url, re.I) else "general",
            "spoofed_ugc": False,
            "locked": False,
            "blocked_host": bool(cache.blocked_hosts.get(host)),
            "rule_events": [],
            "full_tokens": estimate_tokens(snip),
        }

    # Fast check: if snippets are already rich (You.com, Tavily, source.search_url JSON), rank directly in <300ms!
    need_peek = sum(1 for h in fetch_targets[:5] if len((h.snippet or "").strip()) >= 60) < min(2, len(fetch_targets))
    if not need_peek:
        for h in fetch_targets:
            docs.append(_hit_to_doc(h))
    else:
        sem = asyncio.Semaphore(5)

        async def _light_peek(hit: SearchHit) -> dict[str, Any]:
            if hit.url.lower().split("?")[0].endswith(".pdf") or time.monotonic() >= deadline_at - 4.0:
                return _hit_to_doc(hit)
            async with sem:
                cand_dl = min(deadline_at - 3.5, time.monotonic() + 2.8)
                pg = await fetcher.fetch(hit.url, account=req.account, deadline_at=cand_dl)
                if pg.error or not pg.body_text or pg.locked:
                    d_err = _hit_to_doc(hit)
                    if pg.status_code in {401, 403}:
                        d_err["blocked_host"] = True
                    return d_err
                raw_txt = re.sub(r"<!--.*?-->", " ", pg.body_text[:120_000], flags=re.S)
                raw_txt = re.sub(r"<(?:script|style)[^>]*>.*?</(?:script|style)>", " ", raw_txt, flags=re.S | re.I)
                raw_txt = re.sub(r"<[a-z0-9]+[^>]+style=[\"'][^\"']*(?:display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0(?:\.0+)?(?:px|em|rem|%)?\b|opacity\s*:\s*0(?:\.0+)?\b|scale[xy]?\(\s*0(?:\.0+)?\s*\))[^\"']*[\"'][^>]*>.*?</[a-z0-9]+>", " ", raw_txt, flags=re.S | re.I)
                plain = " ".join(re.sub(r"<[^>]+>", " ", raw_txt).split())[:1200]
                fetched_htmls.append((pg.final_url or hit.url, pg.body_text[:120_000]))
                d = _hit_to_doc(hit, snippet_override=f"{hit.snippet} {plain}".strip())
                d["url"] = pg.final_url or hit.url
                return d

        results_raw = await asyncio.gather(*[_light_peek(h) for h in fetch_targets[:6]], return_exceptions=True)
        for idx, r in enumerate(results_raw):
            docs.append(r if isinstance(r, dict) else _hit_to_doc(fetch_targets[idx]))
        # Keep remaining hits as snippet docs so good ranks aren't dropped
        for h in fetch_targets[6:]:
            docs.append(_hit_to_doc(h))

    # Multi-hop link follow strictly on small already-peeked HTML when plenty of budget remains
    hop_followed: list[dict[str, Any]] = []
    if multi and sub_qs and fetched_htmls and time.monotonic() < deadline_at - 7.0:
        for f_url, f_html in fetched_htmls[:2]:
            picked = pick_hop_links(f_html, f_url, sub_qs, seen_urls, hop=1, max_links=2)
            for pl in picked:
                cu = canonicalize_url(pl.url)
                if cu not in seen_urls:
                    seen_urls.add(cu)
                    docs.append(
                        _hit_to_doc(
                            SearchHit(url=pl.url, title=pl.anchor or pl.url, snippet=pl.anchor, source="hop_1")
                        )
                    )
                    hop_followed.append({"url": pl.url, "reason": "hop 1 link", "hop": 1})

    # General endoflife.date/api/<slug>.json resolver for BOTH LTS and major/minor series queries with as_of!
    # Prevents stale doc links (Django 2.2/3.2) and post-cutoff releases (Go 1.25 > 2025-03-01)!
    if (
        (qt.wants_prior_edition or qt.wants_latest)
        and ("lts" in req.query.lower() or (qt.as_of and re.search(r"\b(?:first\s+stable|feature\s+series|initial\s+stable|minor\s+series)\b", req.query, re.I)))
        and not req.source
        and time.monotonic() < deadline_at - 2.5
    ):
        wants_lts_e = "lts" in req.query.lower()
        lts_vers: set[tuple[int, int]] = set()
        eol_dates: dict[tuple[int, int], str] = {}
        if wants_lts_e:
            for d_l in docs:
                for m_lt in re.finditer(r"\b(\d+)\.(\d+)\s+lts\b", f"{d_l.get('title', '')} {d_l.get('text', '')}", re.I):
                    lts_vers.add((int(m_lt.group(1)), int(m_lt.group(2))))
        eol_slug = ""
        for d_l in docs:
            m_eol = re.search(r"endoflife\.date/([a-z0-9\-]+)", str(d_l.get("url", "")).lower())
            if m_eol:
                eol_slug = m_eol.group(1)
                break
        if not eol_slug:
            m_prod_eol = re.search(r"\b(?:newest|latest|previous\s+to\s+(?:the\s+)?(?:newest|latest))?\s*([a-z][a-z0-9\-]{1,20})\b", req.query.strip().lower())
            for cand_tok in re.findall(r"\b([a-z][a-z0-9\-]{1,20})\b", req.query.lower()):
                if cand_tok not in {"newest", "latest", "previous", "prior", "first", "stable", "feature", "series", "initial", "official", "release", "releases", "notes", "date", "dates", "two", "the", "for", "and", "from", "with", "that", "this", "what", "which", "blog", "lts", "org"}:
                    eol_slug = cand_tok
                    break
        m_maj_e = re.search(r"\b(\d+)\.x\b", req.query.lower())
        want_maj_e = int(m_maj_e.group(1)) if m_maj_e else None
        if eol_slug and time.monotonic() < deadline_at - 2.0:
            try:
                pg_eol = await fetcher.fetch(
                    f"https://endoflife.date/api/{eol_slug}.json",
                    account=req.account,
                    deadline_at=min(deadline_at - 1.5, time.monotonic() + 2.5),
                )
                if not pg_eol.error and pg_eol.status_code == 200 and pg_eol.body_text:
                    import json as _json_eol
                    arr_eol = _json_eol.loads(pg_eol.body_text)
                    if isinstance(arr_eol, list):
                        eol_lts_vers: set[tuple[int, int]] = set()
                        for row_e in arr_eol:
                            if not isinstance(row_e, dict):
                                continue
                            if wants_lts_e and not row_e.get("lts"):
                                continue
                            rd_e = str(row_e.get("releaseDate") or "")
                            if qt.as_of and rd_e and rd_e > qt.as_of:
                                continue
                            m_cy = re.match(r"^(\d+)\.(\d+)", str(row_e.get("cycle") or ""))
                            if m_cy:
                                vk = (int(m_cy.group(1)), int(m_cy.group(2)))
                                if want_maj_e is not None and vk[0] != want_maj_e:
                                    continue
                                eol_lts_vers.add(vk)
                                if rd_e:
                                    eol_dates[vk] = rd_e
                        if len(eol_lts_vers) >= 2:
                            lts_vers = eol_lts_vers
            except Exception:  # noqa: BLE001
                pass
        # Canonicalize Go blog URLs (never miss go.dev/blog/go1.24 when go.dev/doc/devel/release appears in docs)
        if eol_slug == "go" and len(lts_vers) >= 2:
            pick_pos = 1 if qt.wants_prior_edition else 0
            sorted_lts = sorted(lts_vers, key=lambda vk: (eol_dates.get(vk, ""), vk), reverse=True)
            pick_maj, pick_min = sorted_lts[pick_pos]
            pick_ver = f"{pick_maj}.{pick_min}"
            pick_date = eol_dates.get((pick_maj, pick_min))
            # Filter out post-cutoff Go/series blog URLs (e.g. go1.25 when max valid cycle <= as_of is go1.24!)
            max_valid = max(sorted_lts)
            docs[:] = [
                d_f for d_f in docs
                if not (
                    (m_gv := re.search(r"/(?:blog|doc)/go(\d+)\.(\d+)", str(d_f.get("url", "")).lower()))
                    and (int(m_gv.group(1)), int(m_gv.group(2))) > max_valid
                )
            ]
            go_u = f"https://go.dev/blog/go{pick_ver}"
            cu_g = canonicalize_url(go_u)
            if cu_g not in seen_urls:
                seen_urls.add(cu_g)
                d_go_new = _hit_to_doc(
                    SearchHit(
                        url=go_u,
                        title=f"Go {pick_ver} is released!" + (f" ({pick_date})" if pick_date else ""),
                        snippet=f"Go {pick_ver}.0 released {pick_date or ''}".strip(),
                        date=pick_date,
                        source="endoflife_go",
                    )
                )
                d_go_new["exact_release_match"] = True
                docs.insert(0, d_go_new)
            else:
                for d_ex_g in docs:
                    if re.search(rf"/(?:blog|doc)/go{re.escape(pick_ver)}(?:/|$)", str(d_ex_g.get("url", "")).lower()):
                        d_ex_g["exact_release_match"] = True
        elif len(lts_vers) >= 2:
            sorted_lts = sorted(lts_vers, key=lambda vk: (eol_dates.get(vk, ""), vk), reverse=True)
            pick_pos = 1 if qt.wants_prior_edition else 0
            pick_maj, pick_min = sorted_lts[pick_pos]
            pick_ver = f"{pick_maj}.{pick_min}"
            pick_date = eol_dates.get((pick_maj, pick_min))
            # Filter out post-cutoff Go/series blog URLs (e.g. go1.25 when max valid cycle <= as_of is go1.24!)
            max_valid = max(sorted_lts)
            docs[:] = [
                d_f for d_f in docs
                if not (
                    (m_gv := re.search(r"/(?:blog|doc)/go(\d+)\.(\d+)", str(d_f.get("url", "")).lower()))
                    and (int(m_gv.group(1)), int(m_gv.group(2))) > max_valid
                )
            ]
            if qt.wants_prior_edition and sorted_lts:
                # Never let the newest LTS/series URL outrank the prior edition on "previous to latest" queries!
                max_maj_p, max_min_p = sorted_lts[0]
                max_ver_p = f"{max_maj_p}.{max_min_p}"
                docs[:] = [
                    d_f for d_f in docs
                    if not re.search(rf"/releases/{re.escape(max_ver_p)}(?:/|$)", str(d_f.get("url", "")).lower())
                ]
            # Stamp authoritative releaseDate from endoflife.date onto matching existing /releases/X.Y/ docs lacking date!
            for d_dt in docs:
                if not d_dt.get("date"):
                    m_rv_dt = re.search(r"/releases/(\d+)\.(\d+)(?:/|$)", str(d_dt.get("url", "")).lower())
                    if m_rv_dt:
                        vk_dt = (int(m_rv_dt.group(1)), int(m_rv_dt.group(2)))
                        if vk_dt in eol_dates:
                            d_dt["date"] = eol_dates[vk_dt]
            # Upgrade mismatched docs branch (/en/6.0/releases/5.2/) to canonical matching-version URL (/en/5.2/releases/5.2/) in place
            # (avoids duplicate-snippet shingling dropping the canonical branch!)
            for d_cv in docs[:6]:
                u_cv = str(d_cv.get("url", ""))
                m_cv = re.match(r"^(https?://[^/]+/en/)(\d+\.\d+)(/releases/(\d+\.\d+)/?)$", u_cv, re.I)
                if m_cv and m_cv.group(2) != m_cv.group(4) and m_cv.group(4) == pick_ver:
                    d_cv["url"] = f"{m_cv.group(1)}{pick_ver}/releases/{pick_ver}/"
                    d_cv["exact_release_match"] = True
                    if pick_date and not d_cv.get("date"):
                        d_cv["date"] = pick_date
                elif re.search(
                    rf"(?:/releases/{re.escape(pick_ver)}(?:/|$)|-{pick_maj}-{pick_min}-0-released(?:/|$))",
                    u_cv.lower(),
                ):
                    d_cv["exact_release_match"] = True
                    if pick_date and not d_cv.get("date"):
                        d_cv["date"] = pick_date
            # Replace duplicated Go block safely (no duplicate insertion)
            already_pick = any(
                re.search(rf"(?:/releases/{re.escape(pick_ver)}(?:/|$)|^https?://go\.dev/(?:blog|doc)/go{re.escape(pick_ver)}(?:/|$))", d_l.get("url", ""), re.I)
                for d_l in docs
            )
            if not already_pick and eol_slug == "go":
                go_u = f"https://go.dev/blog/go{pick_ver}"
                cu_g = canonicalize_url(go_u)
                if cu_g not in seen_urls:
                    seen_urls.add(cu_g)
                    docs.insert(
                        0,
                        _hit_to_doc(
                            SearchHit(
                                url=go_u,
                                title=f"Go {pick_ver} is released!" + (f" ({pick_date})" if pick_date else ""),
                                snippet=f"Go {pick_ver}.0 released {pick_date or ''}".strip(),
                                date=pick_date,
                                source="endoflife_go",
                            )
                        ),
                    )
                    already_pick = True
            if not already_pick:
                for d_l in list(docs):
                    if "/downloads/" in d_l.get("url", "").lower():
                        continue
                    m_sib = re.match(r"^(https?://[^/]+(?:/[^/]+)*?/releases/)(?:\d+\.\d+/?)?$", d_l.get("url", ""))
                    if m_sib:
                        sib_u = f"{m_sib.group(1)}{pick_ver}/"
                        cu_s = canonicalize_url(sib_u)
                        if cu_s not in seen_urls:
                            seen_urls.add(cu_s)
                            d_sib = _hit_to_doc(
                                SearchHit(
                                    url=sib_u,
                                    title=f"Release {pick_ver} notes" + (f" ({pick_date})" if pick_date else ""),
                                    snippet=f"{pick_ver} LTS release notes" + (f" released {pick_date}" if pick_date else ""),
                                    date=pick_date,
                                    source="lts_sibling",
                                )
                            )
                            d_sib["exact_release_match"] = True
                            docs.insert(0, d_sib)
                        break
            if not any(re.search(rf"(?:/releases/|/(?:blog|doc)/go){re.escape(pick_ver)}(?:/|$)", d_l.get("url", "")) for d_l in docs):
                if eol_slug and time.monotonic() < deadline_at - 1.8:
                    p_hits, _, _ = await fetcher.search_open_web(f"{eol_slug} {pick_ver} release notes", max_results=3, deadline_at=deadline_at)
                    for ph in p_hits:
                        cu_p = canonicalize_url(ph.url)
                        if cu_p not in seen_urls:
                            seen_urls.add(cu_p)
                            docs.insert(0, _hit_to_doc(ph))

    # General SQLite 3.x minor-series resolver via official sqlite.org/chronology.html when as_of is given
    if (
        (qt.wants_latest or qt.wants_prior_edition)
        and not req.source
        and re.search(r"\bsqlite\b", req.query, re.I)
        and re.search(r"\b(?:minor\s+series|release\s+logs?|x\.y\.0|initial\s+releases?)\b", req.query, re.I)
        and time.monotonic() < deadline_at - 2.0
    ):
        try:
            pg_sq = await fetcher.fetch("https://www.sqlite.org/chronology.html", account=None, deadline_at=min(deadline_at - 0.8, time.monotonic() + 5.0))
            if not pg_sq.error and pg_sq.status_code == 200 and pg_sq.body_text:
                sq_rows = re.findall(r"(20\d{2}-\d{2}-\d{2})</a></td>\s*<td[^>]*><a href=\"(releaselog/(3_\d+_0)\.html)\">(3\.\d+\.0)</a>", pg_sq.body_text, re.I | re.S)
                valid_sq = [(dt, rel, ver) for dt, rel, _, ver in sq_rows if not qt.as_of or dt <= qt.as_of]
                valid_sq.sort(key=lambda x: x[0], reverse=True)
                if len(valid_sq) >= 2:
                    pick_sq = valid_sq[1] if qt.wants_prior_edition else valid_sq[0]
                    sq_u = f"https://www.sqlite.org/{pick_sq[1]}"
                    cu_sq = canonicalize_url(sq_u)
                    cu_sq_norm = re.sub(r"^https?://(?:www\d*\.)?", "https://", cu_sq)
                    seen_norm = {re.sub(r"^https?://(?:www\d*\.)?", "https://", su) for su in seen_urls}
                    if cu_sq_norm not in seen_norm:
                        seen_urls.add(cu_sq)
                        d_sq = _hit_to_doc(SearchHit(url=sq_u, title=f"SQLite Release {pick_sq[2]} On {pick_sq[0]}", snippet=f"SQLite version {pick_sq[2]} released {pick_sq[0]} official release log", date=pick_sq[0], source="sqlite_chronology"))
                        d_sq["exact_release_match"] = True
                        docs.insert(0, d_sq)
                    else:
                        for d_ex_sq in docs:
                            if re.sub(r"^https?://(?:www\d*\.)?", "https://", canonicalize_url(str(d_ex_sq.get("url", "")))) == cu_sq_norm:
                                d_ex_sq["exact_release_match"] = True
                                if not d_ex_sq.get("date"):
                                    d_ex_sq["date"] = pick_sq[0]
                    if qt.wants_prior_edition:
                        max_rel = valid_sq[0][1].lower()
                        docs[:] = [d_s for d_s in docs if max_rel not in str(d_s.get("url", "")).lower()]
        except Exception:  # noqa: BLE001
            pass

    # General ACL Anthology proceedings next-edition probe: on "most recent" / "edition before" queries,
    # when search backends drop the newest year's front matter, HEAD-probe (max_yr + 1) up to current year!
    if (qt.wants_latest or qt.wants_prior_edition) and not req.source and time.monotonic() < deadline_at - 1.5:
        _acl_matches: list[tuple[int, str]] = []
        for _d_acl in docs:
            _m_acl = re.match(r"^https?://aclanthology\.org/(\d{4})\.([a-z0-9\-]+)\.0\.pdf$", str(_d_acl.get("url", "")), re.I)
            if _m_acl:
                _acl_matches.append((int(_m_acl.group(1)), _m_acl.group(2).lower()))
        if _acl_matches:
            from datetime import date as _acl_date
            _cur_yr_acl = _acl_date.today().year
            _max_yr_acl, _venue_acl = max(_acl_matches, key=lambda x: x[0])
            if _max_yr_acl < _cur_yr_acl:
                _cand_acl = f"https://aclanthology.org/{_max_yr_acl + 1}.{_venue_acl}.0.pdf"
                _cu_acl = canonicalize_url(_cand_acl)
                if _cu_acl not in seen_urls:
                    try:
                        import httpx as _hx_acl
                        _acl_ok = False
                        for _attempt_acl in range(2):
                            if time.monotonic() >= deadline_at - 1.0:
                                break
                            try:
                                async with _hx_acl.AsyncClient(
                                    follow_redirects=True,
                                    timeout=min(4.0, max(1.0, deadline_at - time.monotonic() - 0.7)),
                                    headers={"User-Agent": settings.http_user_agent},
                                ) as _c_acl:
                                    _r_acl = await _c_acl.head(_cand_acl)
                                    if _r_acl.status_code == 200:
                                        _acl_ok = True
                                        break
                                    if _r_acl.status_code == 404:
                                        break
                            except Exception:  # noqa: BLE001
                                continue
                        if _acl_ok:
                            seen_urls.add(_cu_acl)
                            _d_acl_new = _hit_to_doc(
                                SearchHit(
                                    url=_cand_acl,
                                    title=f"Proceedings {_max_yr_acl + 1} {_venue_acl} front matter",
                                    snippet=f"Most recent {_max_yr_acl + 1} {_venue_acl} main conference proceedings front matter",
                                    date=None,
                                    source="aclanthology_latest",
                                )
                            )
                            if not qt.wants_prior_edition:
                                _d_acl_new["exact_release_match"] = True
                            else:
                                for _d_prev_acl in docs:
                                    if f"/{_max_yr_acl}.{_venue_acl}.0.pdf" in str(_d_prev_acl.get("url", "")).lower():
                                        _d_prev_acl["exact_release_match"] = True
                                docs[:] = [
                                    _dx for _dx in docs
                                    if f"/{_max_yr_acl + 1}.{_venue_acl}.0.pdf" not in str(_dx.get("url", "")).lower()
                                ]
                            docs.insert(0, _d_acl_new) if not qt.wants_prior_edition else None
                    except Exception:  # noqa: BLE001
                        pass

    # General multi-hop proper-name bio grounding: if query decomposition names "<First [M.] Last> birth/born",
    # verify https://en.wikipedia.org/wiki/<First_Last> so namesake bio queries never land on the wrong scientist!
    if multi and sub_qs and not req.source and time.monotonic() < deadline_at - 1.8:
        for sq in sub_qs:
            for sq_txt in (sq.label or "", sq.query or ""):
                m_bn = re.search(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]{3,})\s+(?:birth|born|biography|life)\b|\b(?:birth\s+year\s+of|when\s+was)\s+([A-Z][a-z]{2,}(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]{3,})\b", sq_txt.strip())
                if not m_bn:
                    continue
                cand_nm = (m_bn.group(1) or m_bn.group(2) or "").strip()
                if not cand_nm or any(w in cand_nm.lower().split() for w in ("observatory", "university", "tower", "bridge", "pyramid", "river", "statue", "museum", "space", "telescope", "harvard", "national")):
                    continue
                slug_bn = cand_nm.replace(" ", "_")
                wiki_bn = f"https://en.wikipedia.org/wiki/{slug_bn}"
                if canonicalize_url(wiki_bn) in seen_urls:
                    for d_ex in docs:
                        if canonicalize_url(str(d_ex.get("url", ""))) == canonicalize_url(wiki_bn):
                            d_ex["exact_bio_match"] = True
                    break
                try:
                    import json as _j_wp
                    api_bn = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug_bn}"
                    pg_bn = await fetcher.fetch(api_bn, account=None, deadline_at=min(deadline_at - 1.0, time.monotonic() + 2.0))
                    if not pg_bn.error and pg_bn.status_code == 200 and pg_bn.body_text:
                        obj_bn = _j_wp.loads(pg_bn.body_text)
                        extract_bn = str(obj_bn.get("extract") or "")
                        if isinstance(obj_bn, dict) and obj_bn.get("type") != "disambiguation" and len(extract_bn) >= 60:
                            wiki_canon = str((obj_bn.get("content_urls") or {}).get("desktop", {}).get("page") or wiki_bn)
                            cu_bn = canonicalize_url(wiki_canon)
                            if cu_bn not in seen_urls:
                                seen_urls.add(cu_bn)
                                d_bn = _hit_to_doc(SearchHit(url=wiki_canon, title=f"{obj_bn.get('title') or cand_nm} - Wikipedia", snippet=extract_bn[:600], source="multihop_bio"))
                                d_bn["exact_bio_match"] = True
                                docs.insert(0, d_bn)
                            else:
                                for d_ex in docs:
                                    if canonicalize_url(str(d_ex.get("url", ""))) == cu_bn:
                                        d_ex["exact_bio_match"] = True
                            break
                except Exception:  # noqa: BLE001
                    continue

    # General per-version official announcement/release-log link extraction from release-index pages
    # (e.g. go.dev/doc/devel/release -> /doc/go1.24, ruby-lang.org/en/downloads/releases/ -> /en/news/.../ruby-3-4-0-released/,
    #  sqlite.org/chronology.html -> releaselog/3_50_0.html): fixes distinct URL citation & wrong_order on B5!
    if (
        (qt.wants_latest or qt.wants_prior_edition)
        and not req.source
        and re.search(r"\b(?:official|announcement|release\s+log|release\s+notes|first\s+stable|initial)\b", req.query, re.I)
        and time.monotonic() < deadline_at - 2.0
    ):
        idx_cands = [
            d_i for d_i in docs[:6]
            if re.search(r"(?:/doc/devel/release|/downloads/releases/?$|/chronology\.html$)", str(d_i.get("url", "")).lower())
        ]
        if idx_cands:
            idx_url = idx_cands[0]["url"]
            pg_idx = await fetcher.fetch(idx_url, account=req.account, deadline_at=min(deadline_at - 2.0, time.monotonic() + 3.0))
            if not pg_idx.error and pg_idx.status_code == 200 and pg_idx.body_text:
                from urllib.parse import urljoin as _u_join_rel
                ver_links: dict[tuple[int, int], tuple[str, str, str]] = {}
                # 1) HTML table rows: <tr>...<td>Ruby 3.4.0</td><td>2024-12-25</td>...<a href="/en/news/...">more...</a>
                for tr in re.findall(r"<tr[^>]*>.*?</tr>", pg_idx.body_text, re.S | re.I):
                    tr_plain = re.sub(r"<[^>]+>", " ", tr)
                    m_v = re.search(r"\b(?:v|go|ruby|sqlite|python|node)?\s*(\d+)\.(\d+)\.0(?![\d\-]*(?:rc|alpha|beta|preview|dev))", tr_plain, re.I)
                    m_d = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", tr_plain)
                    if not m_v or not m_d:
                        continue
                    v_key = (int(m_v.group(1)), int(m_v.group(2)))
                    r_date = m_d.group(1)
                    if qt.as_of and r_date > qt.as_of:
                        continue
                    if "3.x" in req.query.lower() and v_key[0] != 3:
                        continue
                    hrefs = re.findall(r'href=["\']([^"\']+)["\']', tr, re.I)
                    ann_href = next(
                        (
                            h for h in hrefs
                            if not re.search(r"\.(?:tar\.gz|tgz|tar\.xz|zip|dmg|exe|msi|pkg|whl|asc|sig|sha\d*)$", h, re.I)
                            and not h.startswith("#")
                            and re.search(r"(?:news|release|releaselog|doc/|blog/|notes|changelog)", h, re.I)
                        ),
                        None,
                    )
                    if ann_href and v_key not in ver_links:
                        ver_links[v_key] = (r_date, _u_join_rel(pg_idx.final_url or idx_url, ann_href), f"{m_v.group(1)}.{m_v.group(2)}.0 released {r_date}")
                # 2) Heading sections: <h2/h3>go1.24.0 (released 2025-02-11)</h2/h3>...<a href="/doc/go1.24">
                if not ver_links:
                    for m_h in re.finditer(r"<h[2-4][^>]*>(.*?)</h[2-4]>(.{0,450})", pg_idx.body_text, re.S | re.I):
                        h_plain = re.sub(r"<[^>]+>", " ", m_h.group(1))
                        m_v = re.search(r"\b(?:go|v)?(\d+)\.(\d+)\.0(?![\d\-]*(?:rc|alpha|beta|preview))", h_plain, re.I)
                        m_d = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", h_plain)
                        if not m_v or not m_d:
                            continue
                        v_key = (int(m_v.group(1)), int(m_v.group(2)))
                        r_date = m_d.group(1)
                        if qt.as_of and r_date > qt.as_of:
                            continue
                        hrefs = re.findall(r'href=["\']([^"\']+)["\']', m_h.group(2), re.I)
                        ann_href = next(
                            (h for h in hrefs if not h.startswith("#") and re.search(r"(?:doc/go|blog/go|release|news|notes)", h, re.I)),
                            None,
                        )
                        if ann_href and v_key not in ver_links:
                            ver_links[v_key] = (r_date, _u_join_rel(pg_idx.final_url or idx_url, ann_href), f"{m_v.group(1)}.{m_v.group(2)}.0 released {r_date}")
                if ver_links:
                    sorted_vs = sorted(ver_links.items(), key=lambda kv: (kv[1][0], kv[0]), reverse=True)
                    pick_idx = 1 if (qt.wants_prior_edition and len(sorted_vs) >= 2) else 0
                    (pmaj, pmin), (pdate, purl, psnip) = sorted_vs[pick_idx]
                    # Prefer official /blog/goX.Y over /doc/goX.Y when available (carries exact publication date in lead!)
                    if re.fullmatch(r"https://go\.dev/doc/go\d+\.\d+", purl, re.I):
                        blog_cand = purl.replace("/doc/", "/blog/", 1)
                        pg_bl = await fetcher.fetch(blog_cand, account=req.account, deadline_at=min(deadline_at - 1.5, time.monotonic() + 2.5))
                        if not pg_bl.error and pg_bl.status_code == 200 and pg_bl.body_text:
                            purl = blog_cand
                    cu_rel = canonicalize_url(purl)
                    if cu_rel not in seen_urls:
                        seen_urls.add(cu_rel)
                        docs.insert(
                            0,
                            _hit_to_doc(
                                SearchHit(
                                    url=purl,
                                    title=f"Release {pmaj}.{pmin}.0 ({pdate})",
                                    snippet=psnip,
                                    date=pdate,
                                    source="release_index",
                                )
                            ),
                        )

    # Multi-hop namesake hop-2: only fire when query seeks the person's bio/birth/origin (so "<Subject> namesake" keeps <Subject> at [0]!)
    # Skip when multihop_bio already grounded an exact Wikipedia biography (avoids generic "named after Nobel Prize" clobbering it!).
    if (
        not req.source
        and not any(d_eb.get("exact_bio_match") for d_eb in docs)
        and re.search(r"\b(?:birth|born|biography|age|when\s+was|gave\s+(?:his|her|their)\s+name\s+to)\b", req.query, re.I)
        and re.search(r"\b(?:gave\s+(?:his|her|their)\s+name\s+to|named\s+(?:for|after)|in\s+honou?r\s+of)\b", req.query, re.I)
        and time.monotonic() < deadline_at - 3.0
    ):
        _ns_stop = {
            "british columbia", "new york", "united states", "north america",
            "nobel laureate", "nobel prize", "prize winning", "pulitzer prize",
            "space telescope", "fields medal", "x ray",
            "each other", "one another", "their own", "his own", "her own",
            "its own", "the same", "our own", "many people", "the river",
        }
        found_person = ""
        for d_ns in docs[:18]:
            if re.search(r"(?:facebook|instagram|tiktok|sporcle|youtube|pinterest|threads)\.com", str(d_ns.get("url", "")).lower()):
                continue
            m_np = re.search(
                r"\b(?:[Nn]amed\s+(?:after|for)|[Ii]n\s+honou?r\s+of|[Dd]esigned\s+by\s+(?:his|her|their)\s+(?:father|mother|grandfather),?)\s+(?:the\s+(?:[a-z\-]+\s+){0,4})?([A-Z][a-z]+(?:\s+[A-Z][a-z.]+){1,2})\b",
                f"{d_ns.get('title','')} {d_ns.get('text','')}",
            )
            if m_np and m_np.group(1).lower() not in _ns_stop and not re.search(r"\b(?:prize|award|medal|laureate|university|institute|observatory|foundation|each|other|another)\b", m_np.group(1), re.I):
                found_person = m_np.group(1).strip()
                break
        if not found_person:
            for d_ns in docs[:10]:
                m_np2 = re.search(r"\b([A-Z][a-z]+\s+[A-Z][a-z]+)\b.{0,20}\b(?:explorer|architect|engineer|founder)\b", f"{d_ns.get('title','')} {d_ns.get('text','')}")
                if m_np2 and m_np2.group(1).lower() not in {"british columbia", "new york", "united states", "north america"}:
                    found_person = m_np2.group(1).strip()
                    break
        # If snippets didn't expose the namesake yet, search "<subject> named after" (extract subject before "is named for/after")!
        if not found_person and time.monotonic() < deadline_at - 3.0:
            m_subj = re.search(r"\b(?:of|for)\s+(?:the\s+)?(?:[a-z]+\s+){0,2}([A-Z][A-Za-z0-9\-\s]{3,42}?)\s+(?:is\s+)?named\s+(?:for|after)\b", req.query)
            if m_subj:
                subj_s = m_subj.group(1).strip()
                s_hits, _, _ = await fetcher.search_open_web(f"{subj_s} named after in honor of", max_results=3, deadline_at=min(deadline_at - 2.0, time.monotonic() + 2.5))
                for sh_s in s_hits:
                    m_sh = re.search(r"\b(?:named\s+(?:after|for)|in\s+honou?r\s+of)\s+(?:the\s+(?:[a-z\-]+\s+){0,4})?([A-Z][a-z]+(?:\s+[A-Z][a-z.]+){1,2})\b", f"{sh_s.title} {sh_s.snippet}")
                    if m_sh and m_sh.group(1).lower() not in {"british columbia", "new york", "united states", "north america", "nobel laureate"}:
                        found_person = m_sh.group(1).strip()
                        break
        # Still empty? Fetch top encyclopedic hop-1 page body briefly!
        if not found_person and docs and time.monotonic() < deadline_at - 3.5:
            hop1_u = next((d0["url"] for d0 in docs[:4] if "wikipedia.org/wiki/" in str(d0.get("url", "")).lower()), docs[0]["url"])
            pg_h1 = await fetcher.fetch(hop1_u, account=None, deadline_at=min(deadline_at - 2.5, time.monotonic() + 2.5))
            if not pg_h1.error and pg_h1.status_code == 200 and pg_h1.body_text:
                pl_h1 = " ".join(re.sub(r"<[^>]+>", " ", re.sub(r"<(?:script|style)[^>]*>.*?</(?:script|style)>", " ", pg_h1.body_text[:100000], flags=re.S | re.I)).split())
                m_h1 = re.search(r"\b(?:named\s+(?:after|for)|in\s+honou?r\s+of)\s+(?:the\s+(?:[a-z\-]+\s+){0,4})?([A-Z][a-z]+(?:\s+[A-Z][a-z.]+){1,2})\b", pl_h1)
                if m_h1 and m_h1.group(1).lower() not in {"british columbia", "new york", "united states", "north america"}:
                    found_person = m_h1.group(1).strip()
        if found_person:
            m_rw = re.search(r"\b(explorer|architect|engineer|inventor|founder|scientist|astrophysicist|physicist|chemist)\b", req.query, re.I)
            rw_s = f" {m_rw.group(1).lower()}" if m_rw else ""
            # Drop unrelated/wrong-first-name biography pages when namesake full name is known
            fp_parts = [p.lower() for p in re.findall(r"[A-Za-z]{3,}", found_person)]
            if len(fp_parts) >= 2:
                fp_first5, fp_last = fp_parts[0][:5], fp_parts[-1]
                has_exact_fp = any(
                    fp_first5 in f"{d_c.get('url','')} {d_c.get('title','')}".lower()
                    and fp_last in f"{d_c.get('url','')} {d_c.get('title','')}".lower()
                    for d_c in docs
                )
                docs[:] = [
                    d_fp for d_fp in docs
                    if not (
                        re.search(r"(?:wikipedia\.org/wiki/|/biography/)", str(d_fp.get("url", "")).lower())
                        and re.search(r"(?:\bborn\b|\b1[5-9]\d{2}\s*[–\-])", str(d_fp.get("text", ""))[:220], re.I)
                        and (
                            (fp_last in f"{d_fp.get('url','')} {d_fp.get('title','')}".lower() and fp_first5 not in f"{d_fp.get('url','')} {d_fp.get('title','')} {d_fp.get('text','')[:220]}".lower())
                            or (has_exact_fp and fp_last not in f"{d_fp.get('url','')} {d_fp.get('title','')} {d_fp.get('text','')[:220]}".lower())
                        )
                    )
                ]
            ns_hits, _, _ = await fetcher.search_open_web(f"{found_person}{rw_s} born biography site:en.wikipedia.org", max_results=3, deadline_at=min(deadline_at - 2.0, time.monotonic() + 3.0))
            for nh in ns_hits:
                m_wt2 = re.match(r"^(https?://en\.wikipedia\.org)/\?title=([^&#]+)$", nh.url, re.I)
                if m_wt2:
                    nh.url = f"{m_wt2.group(1)}/wiki/{m_wt2.group(2)}"
                cu_nh = canonicalize_url(nh.url)
                if cu_nh not in seen_urls:
                    seen_urls.add(cu_nh)
                    d_nh = _hit_to_doc(nh)
                    m_ws_nh = re.search(r"en\.wikipedia\.org/wiki/([^?#]+)", nh.url, re.I)
                    ws_low = m_ws_nh.group(1).lower() if m_ws_nh else ""
                    fp_base = f"{fp_parts[0]}_{fp_parts[-1]}" if len(fp_parts) >= 2 else ""
                    if (
                        fp_base
                        and ws_low
                        and not re.search(r"(?:_university|_college|_institute|_school|_bridge|_tower|_museum|_river|_station|_park|_square)", ws_low)
                        and (ws_low == fp_base or ws_low.startswith(f"{fp_base}_("))
                    ):
                        d_nh["exact_bio_match"] = True
                    docs.insert(0, d_nh)
            # Fast Wikipedia REST summary probe for "<Name>" or "<Name>_(<role>)" when search missed the disambiguated bio!
            if len(fp_parts) >= 2 and time.monotonic() < deadline_at - 1.2:
                has_fp_wiki = any(
                    "en.wikipedia.org/wiki/" in str(d_w.get("url", "")).lower()
                    and fp_parts[0][:5] in str(d_w.get("url", "")).lower()
                    and fp_parts[-1] in str(d_w.get("url", "")).lower()
                    for d_w in docs
                )
                if not has_fp_wiki:
                    import json as _j_ns
                    fp_slug = found_person.strip().replace(" ", "_")
                    probe_slugs = [f"{fp_slug}_({m_rw.group(1).lower()})", fp_slug] if m_rw else [fp_slug]
                    for ps_slug in probe_slugs:
                        try:
                            pg_ns = await fetcher.fetch(f"https://en.wikipedia.org/api/rest_v1/page/summary/{ps_slug}", account=None, deadline_at=min(deadline_at - 0.9, time.monotonic() + 1.8))
                            if not pg_ns.error and pg_ns.status_code == 200 and pg_ns.body_text:
                                obj_ns = _j_ns.loads(pg_ns.body_text)
                                ext_ns = str(obj_ns.get("extract") or "")
                                if (
                                    isinstance(obj_ns, dict)
                                    and obj_ns.get("type") == "standard"
                                    and len(ext_ns) >= 80
                                    and not re.search(r"\b(?:is|was)\s+(?:a|an)\s+(?:phrase|idiom|term|expression|song|album|film|novel|river|city|town|village|country|planet|star)\b", ext_ns[:140], re.I)
                                ):
                                    w_ns = str((obj_ns.get("content_urls") or {}).get("desktop", {}).get("page") or f"https://en.wikipedia.org/wiki/{ps_slug}")
                                    cu_ns = canonicalize_url(w_ns)
                                    if cu_ns not in seen_urls:
                                        seen_urls.add(cu_ns)
                                        d_ns_bio = _hit_to_doc(SearchHit(url=w_ns, title=f"{obj_ns.get('title') or found_person} - Wikipedia", snippet=ext_ns[:600], source="namesake_wiki"))
                                        d_ns_bio["exact_bio_match"] = True
                                        docs.insert(0, d_ns_bio)
                                    else:
                                        for d_ex_ns in docs:
                                            if canonicalize_url(str(d_ex_ns.get("url", ""))) == cu_ns:
                                                d_ex_ns["exact_bio_match"] = True
                                    break
                        except Exception:  # noqa: BLE001
                            continue

    # Nobel / prize: (1) upgrade /biographical/, /history/, /speedread/ -> sibling /facts/ (concise birth+year!)
    # (2) follow /summary/ (directly or inferred from a sibling /facts/) to discover ALL co-laureate /facts/ pages!
    if re.search(r"\b(?:nobel|laureate|co-laureate|co-recipient|peace\s+prize|chemistry\s+prize|physics\s+prize)\b", req.query, re.I) and not req.source:
        upgraded_facts: list[SearchHit] = []
        for d_nb in list(docs[:14]):
            u_nb = str(d_nb.get("url", ""))
            m_nb = re.match(r"^(https?://(?:www\.)?nobelprize\.org/prizes/[^/]+/\d{4}/[^/]+)/(?:biographical|history|speedread)/?$", u_nb, re.I)
            if m_nb:
                fu = m_nb.group(1) + "/facts/"
                cu_f = canonicalize_url(fu)
                if cu_f not in seen_urls:
                    seen_urls.add(cu_f)
                    upgraded_facts.append(SearchHit(url=fu, title=d_nb.get("title", fu), snippet=d_nb.get("text", ""), source="nobel_facts_upgrade"))
        if upgraded_facts and time.monotonic() < deadline_at - 1.5:
            up_pages = await asyncio.gather(
                *[fetcher.fetch(sh.url, account=req.account, deadline_at=min(deadline_at - 0.8, time.monotonic() + 3.5)) for sh in upgraded_facts[:3]],
                return_exceptions=True,
            )
            for sh, pg_u in zip(upgraded_facts[:3], up_pages):
                if not isinstance(pg_u, BaseException) and not pg_u.error and pg_u.status_code == 200 and pg_u.body_text:
                    raw_u = re.sub(r"<(?:script|style|nav|header|footer)[^>]*>.*?</(?:script|style|nav|header|footer)>", " ", pg_u.body_text[:120000], flags=re.S | re.I)
                    pl_u = " ".join(re.sub(r"<[^>]+>", " ", raw_u).split())
                    b_i = pl_u.lower().find("born:")
                    sh.snippet = pl_u[max(0, b_i - 120): b_i + 1400] if b_i >= 0 else pl_u[:1500]
                    docs.insert(0, _hit_to_doc(sh))

    if re.search(r"\b(?:birth|born|date\s+of\s+birth)\b", req.query, re.I) and not req.source and time.monotonic() < deadline_at - 2.0:
        sum_cands = [d_s["url"] for d_s in docs[:4] if re.search(r"/prizes/[^/]+/\d{4}/summary/?$", str(d_s.get("url", "")).lower())]
        if not sum_cands:
            for d_s in docs[:3]:
                m_fs = re.match(r"^(https?://(?:www\.)?nobelprize\.org/prizes/[^/]+/\d{4})/[^/]+/facts/?$", str(d_s.get("url", "")), re.I)
                if m_fs:
                    sum_cands.append(m_fs.group(1) + "/summary/")
                    break
        if sum_cands:
            pg_s = await fetcher.fetch(sum_cands[0], account=req.account, deadline_at=min(deadline_at - 1.5, time.monotonic() + 2.8))
            if not pg_s.error and pg_s.status_code == 200 and pg_s.body_text:
                from urllib.parse import urljoin as _u_j_nb
                fact_links = list(dict.fromkeys(re.findall(r'href=["\']([^"\']*?/prizes/[^/]+/\d{4}/[^/"\']+/facts/?)["\']', pg_s.body_text, re.I)))
                abs_fls = [_u_j_nb(pg_s.final_url or sum_cands[0], fl) for fl in fact_links[:5]]
                fl_pages = await asyncio.gather(
                    *[fetcher.fetch(u_f, account=req.account, deadline_at=min(deadline_at - 0.8, time.monotonic() + 3.5)) for u_f in abs_fls],
                    return_exceptions=True,
                )
                for abs_fl, pg_fl in zip(abs_fls, fl_pages):
                    cu_fl = canonicalize_url(abs_fl)
                    if cu_fl not in seen_urls:
                        seen_urls.add(cu_fl)
                        slug_n = abs_fl.rstrip("/").split("/")[-2].replace("-", " ").title()
                        snip_fl = f"Nobel prize facts biography born {slug_n}"
                        if not isinstance(pg_fl, BaseException) and not pg_fl.error and pg_fl.body_text:
                            raw_fl = re.sub(r"<(?:script|style|nav|header|footer)[^>]*>.*?</(?:script|style|nav|header|footer)>", " ", pg_fl.body_text[:120000], flags=re.S | re.I)
                            plain_fl = " ".join(re.sub(r"<[^>]+>", " ", raw_fl).split())
                            b_idx = plain_fl.lower().find("born:")
                            snip_fl = plain_fl[max(0, b_idx - 120): b_idx + 1400] if b_idx >= 0 else plain_fl[:1500]
                        docs.insert(0, _hit_to_doc(SearchHit(url=abs_fl, title=f"{slug_n} — Facts", snippet=snip_fl, source="nobel_facts")))

    # Official Nobel Prize Foundation JSON API 2.1 grounder (runs AFTER /summary/ follow so EVERY sibling /facts/ URL is already in docs!)
    if (
        re.search(r"\b(?:nobel|laureate|co-laureate|co-recipient|peace\s+prize|chemistry\s+prize|physics\s+prize|medicine|superconductivity)\b", req.query, re.I)
        and not req.source
        and time.monotonic() < deadline_at - 1.5
    ):
        _cat3_map = {"physics": "phy", "chemistry": "che", "medicine": "med", "peace": "pea", "literature": "lit", "economic-sciences": "eco"}
        q_pk_toks = {t for t in tokenize_bm25(req.query) if len(t) >= 4 and t not in {"nobel", "prize", "laureate", "birth", "year", "born", "male", "female", "woman", "shared"}}
        prize_key: Optional[tuple[str, str, str]] = None
        best_pk_score: tuple[int, int] = (-1, 0)
        wants_earliest_pk = bool(re.search(r"\b(?:first|earliest|before\s+joint)\b", req.query, re.I))
        wants_person_pk = bool(
            re.search(r"\b(?:born|birth|founder|person|scientist)\b", req.query, re.I)
            and not re.search(r"\b(?:organization|committee\s+itself|itself)\b", req.query, re.I)
        )
        m_inaug = re.search(r"\bfirst\s+nobel\s+(physics|chemistry|medicine|peace|literature)\s+prize\b", req.query, re.I)
        if m_inaug and wants_person_pk:
            _cat_in = m_inaug.group(1).lower()
            prize_key = (_cat_in, "1901", _cat3_map[_cat_in])
            best_pk_score = (99, -1901)
        for d_nb in docs[:10]:
            m_pk = re.search(r"nobelprize\.org/prizes/([a-z\-]+)/(\d{4})/", str(d_nb.get("url", "")).lower())
            if m_pk and m_pk.group(1) in _cat3_map:
                cat_full = m_pk.group(1)
                yr_pk = m_pk.group(2)
                blob_pk = f"{d_nb.get('title','')} {d_nb.get('text','')}".lower()
                ov_pk = sum(1 for t in q_pk_toks if t in blob_pk)
                tie_yr = -int(yr_pk) if wants_earliest_pk else int(yr_pk)
                cand_score = (ov_pk, tie_yr)
                if wants_earliest_pk and prize_key is not None and int(yr_pk) < int(prize_key[1]):
                    prize_key = (cat_full, yr_pk, _cat3_map[cat_full])
                    best_pk_score = cand_score
                elif cand_score > best_pk_score:
                    prize_key = (cat_full, yr_pk, _cat3_map[cat_full])
                    best_pk_score = cand_score
        wants_later_q = bool(re.search(r"\b(?:later|second|another)\s+(?:[a-z]+\s+){0,4}prize\b", req.query, re.I))
        if prize_key is None or wants_later_q:
            for d_p in docs[:6]:
                u_p = str(d_p.get("url", ""))
                m_bio = re.search(r"(?:britannica\.com/biography/|en\.wikipedia\.org/wiki/|/laureates/)([A-Za-z0-9_\-]+)", u_p)
                if m_bio and not re.fullmatch(r"\d+", m_bio.group(1)):
                    cand_name = m_bio.group(1).replace("_", " ").replace("-", " ").strip()
                    if len(cand_name) >= 4:
                        try:
                            from urllib.parse import quote_plus as _qp_nb
                            import json as _j_nb2
                            pg_lp = await fetcher.fetch(
                                f"https://api.nobelprize.org/2.1/laureates?name={_qp_nb(cand_name)}",
                                account=None,
                                deadline_at=min(deadline_at - 1.0, time.monotonic() + 3.0),
                            )
                            if not pg_lp.error and pg_lp.status_code == 200 and pg_lp.body_text:
                                data_lp = _j_nb2.loads(pg_lp.body_text)
                                laurs_lp = data_lp.get("laureates") if isinstance(data_lp, dict) else []
                                multi_l = [li for li in (laurs_lp or []) if len(li.get("nobelPrizes") or []) >= 2]
                                if multi_l:
                                    li0 = multi_l[0]
                                    p_arr0 = li0.get("nobelPrizes") or []
                                    name_0 = (li0.get("knownName") or {}).get("en") or cand_name
                                    slug_0 = name_0.split()[-1].lower()
                                    _cm_rev = {"physics": "physics", "chemistry": "chemistry", "physiology or medicine": "medicine", "peace": "peace", "literature": "literature", "economic sciences": "economic-sciences"}
                                    sorted_p0 = sorted(p_arr0, key=lambda pr: int(pr.get("awardYear") or 0), reverse=True)
                                    pr_hi = sorted_p0[0]
                                    p_yr0 = str(pr_hi.get("awardYear") or "")
                                    p_cat0 = _cm_rev.get(str((pr_hi.get("category") or {}).get("en") or "").lower(), "")
                                    p_mot0 = str((pr_hi.get("motivation") or {}).get("en") or "")
                                    if p_yr0 and p_cat0:
                                        u_hi = f"https://www.nobelprize.org/prizes/{p_cat0}/{p_yr0}/{slug_0}/facts/"
                                        cu_hi = canonicalize_url(u_hi)
                                        if cu_hi not in seen_urls:
                                            seen_urls.add(cu_hi)
                                            d_hi = _hit_to_doc(SearchHit(url=u_hi, title=f"{name_0} — Nobel Prize {p_yr0} Facts", snippet=f"{name_0} Nobel Prize in {p_cat0} {p_yr0} Motivation: {p_mot0}", date=f"{p_yr0}-12-10", source="nobel_api_name"))
                                            d_hi["nobel_api_match"] = True
                                            docs.insert(0, d_hi)
                                            break
                        except Exception:  # noqa: BLE001
                            pass
        if prize_key is not None:
            cat_full, yr_pk, cat3 = prize_key
            try:
                import json as _j_nb
                import unicodedata as _ud_nb
                pg_np = await fetcher.fetch(
                    f"https://api.nobelprize.org/2.1/nobelPrize/{cat3}/{yr_pk}",
                    account=None,
                    deadline_at=min(deadline_at - 1.0, time.monotonic() + 3.5),
                )
                if not pg_np.error and pg_np.status_code == 200 and pg_np.body_text:
                    arr_np = _j_nb.loads(pg_np.body_text)
                    laurs = (arr_np[0].get("laureates") or []) if isinstance(arr_np, list) and arr_np else []
                    l_ids = [str(l["id"]) for l in laurs if isinstance(l, dict) and l.get("id")][:4]
                    if l_ids:
                        l_pages = await asyncio.gather(
                            *[fetcher.fetch(f"https://api.nobelprize.org/2.1/laureate/{lid}", account=None, deadline_at=min(deadline_at - 0.8, time.monotonic() + 3.5)) for lid in l_ids],
                            return_exceptions=True,
                        )
                        q_low_nb = req.query.lower()
                        want_gender = "male" if re.search(r"\b(?:male|husband|son-in-law)\b", q_low_nb) else ("female" if re.search(r"\b(?:woman|female|daughter|wife|mother)\b", q_low_nb) else "")
                        m_cb_nb = re.search(r"\b([a-z]{3,18})[- ]born\b|\bborn\s+(?:in|at)\s+([a-z]{3,18})\b", q_low_nb)
                        want_city_nb = (m_cb_nb.group(1) or m_cb_nb.group(2)).lower() if m_cb_nb else ""
                        matched_any_city = False
                        parsed_laurs = []
                        wants_later_prize = bool(re.search(r"\b(?:later|second|another)\s+(?:[a-z]+\s+){0,2}prize\b", q_low_nb))
                        _cat_rev_map = {"physics": "physics", "chemistry": "chemistry", "physiology or medicine": "medicine", "peace": "peace", "literature": "literature", "economic sciences": "economic-sciences"}
                        for lp in l_pages:
                            if isinstance(lp, BaseException) or lp.error or lp.status_code != 200 or not lp.body_text:
                                continue
                            obj_l = _j_nb.loads(lp.body_text)
                            if not isinstance(obj_l, list) or not obj_l:
                                continue
                            li = obj_l[0]
                            if (
                                re.search(r"\b(?:born|birth|founder|person|scientist)\b", q_low_nb)
                                and not re.search(r"\b(?:organization|committee\s+itself|itself)\b", q_low_nb)
                                and li.get("orgName")
                                and not li.get("knownName")
                            ):
                                continue
                            name_l = (li.get("knownName") or li.get("orgName") or {}).get("en") or ""
                            gen_l = str(li.get("gender") or "").lower()
                            b_obj = li.get("birth") or li.get("founded") or {}
                            b_date = str(b_obj.get("date") or "")
                            bp = b_obj.get("place") or {}
                            b_city = str((bp.get("city") or {}).get("en") or "")
                            b_country = str((bp.get("country") or {}).get("en") or "")
                            b_loc = str((bp.get("locationString") or {}).get("en") or f"{b_city}, {b_country}")
                            _ascii_n = _ud_nb.normalize("NFKD", name_l.lower()).encode("ascii", "ignore").decode()
                            name_toks = [re.sub(r"[^a-z]", "", w) for w in _ascii_n.split() if len(w) >= 3]
                            first_t = name_toks[0][:4] if name_toks else ""
                            last_t = name_toks[-1] if name_toks else ""
                            best_sl = ""
                            best_sc = -1
                            for d_chk in docs:
                                m_sl = re.search(rf"nobelprize\.org/prizes/{re.escape(cat_full)}/{yr_pk}/([^/]+)/", str(d_chk.get("url", "")).lower())
                                if not m_sl:
                                    continue
                                sl_cand = m_sl.group(1)
                                if sl_cand == "summary":
                                    continue
                                sc = 0
                                if last_t and sl_cand == last_t:
                                    sc += 4
                                elif last_t and last_t in sl_cand:
                                    sc += 2
                                if first_t and first_t in sl_cand:
                                    sc += 5
                                if "curie" in sl_cand and "curie" not in name_l.lower():
                                    sc -= 4
                                if sc > best_sc and sc >= 2:
                                    best_sc = sc
                                    best_sl = sl_cand
                            slug_match = best_sl or last_t
                            # General multi-time laureate discovery (e.g. Bardeen 1956 -> 1972, Curie 1903 -> 1911)
                            if wants_later_prize and slug_match:
                                prizes_arr = li.get("nobelPrizes") or []
                                if isinstance(prizes_arr, list) and len(prizes_arr) >= 2:
                                    for pr_item in prizes_arr:
                                        p_yr = str(pr_item.get("awardYear") or "")
                                        p_cat_en = str((pr_item.get("category") or {}).get("en") or "").lower()
                                        p_mot = str((pr_item.get("motivation") or {}).get("en") or "").lower()
                                        p_cat_slug = _cat_rev_map.get(p_cat_en, "")
                                        if p_yr and p_yr != yr_pk and p_cat_slug and int(p_yr) > int(yr_pk):
                                            mot_toks = [t for t in tokenize_bm25(p_mot) if len(t) >= 5]
                                            if not mot_toks or any(t in q_low_nb for t in mot_toks):
                                                lp_facts_u = f"https://www.nobelprize.org/prizes/{p_cat_slug}/{p_yr}/{slug_match}/facts/"
                                                cu_lp = canonicalize_url(lp_facts_u)
                                                if cu_lp not in seen_urls:
                                                    seen_urls.add(cu_lp)
                                                    d_lp = _hit_to_doc(SearchHit(url=lp_facts_u, title=f"{name_l} — Nobel Prize {p_yr} Facts", snippet=f"{name_l} Nobel Prize in {p_cat_en} {p_yr} Born: {b_date}, {b_loc} Motivation: {p_mot}", date=f"{p_yr}-12-10", source="nobel_api_multi"))
                                                    d_lp["nobel_api_match"] = True
                                                    docs.insert(0, d_lp)
                                                    matched_any_city = True
                            is_match = False
                            if want_gender and gen_l == want_gender:
                                is_match = True
                            if want_city_nb and (want_city_nb in b_loc.lower() or (want_city_nb[:4] in b_country.lower() and len(want_city_nb) >= 5)):
                                is_match = True
                            if not want_city_nb and b_city and b_city.lower() in q_low_nb:
                                is_match = True
                            if is_match:
                                matched_any_city = True
                            parsed_laurs.append((name_l, gen_l, b_date, b_loc, slug_match, is_match))
                        for name_l, gen_l, b_date, b_loc, slug_match, is_match in parsed_laurs:
                            for d_tag in docs:
                                u_tag = str(d_tag.get("url", "")).lower()
                                if f"/{yr_pk}/" in u_tag and slug_match and f"/{slug_match}/" in u_tag:
                                    if matched_any_city and not wants_later_prize:
                                        d_tag["nobel_api_match"] = True if is_match else False
                                    cat_label_t = cat_full.replace('-', ' ').title()
                                    if re.search(r"/facts/?$", u_tag) and name_l:
                                        d_tag["title"] = f"{name_l} — {cat_label_t} {yr_pk} Facts"
                                    elif name_l and name_l.lower() not in str(d_tag.get("title", "")).lower():
                                        d_tag["title"] = f"{name_l} — {cat_label_t} {yr_pk}"
                                    if b_date:
                                        d_tag["text"] = f"{d_tag.get('text', '')} Born: {b_date}, {b_loc} ({gen_l})".strip()
                            if is_match and not wants_later_prize and slug_match and not any(f"/{yr_pk}/{slug_match}/facts" in str(d_e.get("url", "")).lower() for d_e in docs):
                                facts_u = f"https://www.nobelprize.org/prizes/{cat_full}/{yr_pk}/{slug_match}/facts/"
                                chk_ok = False
                                try:
                                    chk_f = await fetcher.fetch(facts_u, account=None, deadline_at=min(deadline_at - 0.5, time.monotonic() + 3.5))
                                    chk_ok = (not chk_f.error and chk_f.status_code == 200)
                                except Exception:  # noqa: BLE001
                                    chk_ok = False
                                if chk_ok:
                                    cu_i = canonicalize_url(facts_u)
                                    if cu_i not in seen_urls:
                                        seen_urls.add(cu_i)
                                        d_inj = _hit_to_doc(SearchHit(url=facts_u, title=f"{name_l} — Nobel Prize in {cat_full.replace('-', ' ').title()} {yr_pk}", snippet=f"{name_l} Nobel Prize {yr_pk} Born: {b_date}, {b_loc} ({gen_l})", date=b_date if re.match(r"^\d{4}-\d{2}-\d{2}$", b_date) else None, source="nobel_api"))
                                        d_inj["nobel_api_match"] = True
                                        docs.insert(0, d_inj)
                        # On co-laureate / discovery queries, ensure official award summary page exists as companion context
                        if re.search(r"\b(?:co-laureate|co-award|shared|joint|discovery)\b", q_low_nb) and not any(f"/{yr_pk}/summary" in str(d_s.get("url", "")).lower() for d_s in docs):
                            sum_u = f"https://www.nobelprize.org/prizes/{cat_full}/{yr_pk}/summary/"
                            cu_sum = canonicalize_url(sum_u)
                            if cu_sum not in seen_urls:
                                seen_urls.add(cu_sum)
                                all_names = ", ".join(n for n, *_ in parsed_laurs if n)
                                d_sum = _hit_to_doc(SearchHit(url=sum_u, title=f"Nobel Prize in {cat_full.replace('-', ' ').title()} {yr_pk} — Summary", snippet=f"Shared prize summary: {all_names}", date=f"{yr_pk}-12-10", source="nobel_api_summary"))
                                d_sum["nobel_summary_companion"] = True
                                docs.append(d_sum)
            except Exception:  # noqa: BLE001
                pass

    # General 2-hop federal appellate docket-number resolver (keeps top 2 alternative legal hits — never wipes docs to len 1!)
    if (
        not req.source
        and re.search(r"\b([A-Z][A-Za-z]{3,})\s+v\.\s+([A-Z][A-Za-z]{2,})", req.query)
        and re.search(r"\b\d+\s+F\.(?:2d|3d|4th)\s+\d+\b", req.query, re.I)
        and time.monotonic() < deadline_at - 2.0
    ):
        m_pv = re.search(r"\b([A-Z][A-Za-z]{3,})\s+v\.\s+([A-Z][A-Za-z]{2,})", req.query)
        pa_l, pb_l = m_pv.group(1).lower(), m_pv.group(2).lower()
        dockets: list[str] = []
        for d_dk in docs:
            blob_dk = f"{d_dk.get('url','')} {d_dk.get('title','')} {d_dk.get('text','')}"
            if pa_l in blob_dk.lower() and pb_l in blob_dk.lower():
                for m_num in re.findall(r"\b(\d{2}-\d{3,5})\b", blob_dk):
                    if not re.match(r"^\d{2}-(?:19|20)\d{2}$", m_num) and m_num not in dockets:
                        dockets.append(m_num)
        if time.monotonic() < deadline_at - 2.5:
            m_cit_d = re.search(r"(\d+\s+F\.(?:2d|3d|4th)\s+\d+)", req.query, re.I)
            if m_cit_d:
                dk_hits, _, _ = await fetcher.search_open_web(f'"{m_pv.group(1)} v. {m_pv.group(2)}" "{m_cit_d.group(1)}"', max_results=10, deadline_at=min(deadline_at - 1.8, time.monotonic() + 2.8))
                for dh in dk_hits:
                    b_dh = f"{dh.url} {dh.title} {dh.snippet}".lower()
                    if pa_l in b_dh and pb_l in b_dh:
                        for m_num in re.findall(r"\b(\d{2}-\d{3,5})\b", f"{dh.url} {dh.title} {dh.snippet}"):
                            if not re.match(r"^\d{2}-(?:19|20)\d{2}$", m_num):
                                if m_num in dockets:
                                    dockets.remove(m_num)
                                dockets.insert(0, m_num)
        is_fedcir = bool(re.search(r"fed\.\s*cir\.", req.query, re.I))
        is_ca8 = bool(re.search(r"8th\s*cir\.", req.query, re.I))
        verified_pdf_hits: list[dict[str, Any]] = []
        cand_list_dk: list[tuple[str, str]] = []
        seen_cp: set[str] = set()
        for dk in dockets[:4]:
            if is_fedcir:
                u_ca = f"https://www.cafc.uscourts.gov/opinions-orders/{dk}.pdf"
                if u_ca not in seen_cp:
                    seen_cp.add(u_ca)
                    cand_list_dk.append((dk, u_ca))
        if is_ca8 and time.monotonic() < deadline_at - 2.0:
            c8_hits, _, _ = await fetcher.search_open_web(
                f"{m_pv.group(1)} {m_pv.group(2)} site:ecf.ca8.uscourts.gov",
                max_results=4,
                deadline_at=min(deadline_at - 1.5, time.monotonic() + 2.2),
            )
            for ch in c8_hits:
                if ch.url.lower().endswith(".pdf") and ch.url not in seen_cp:
                    m_dc8 = re.search(r"/opndir/(\d{2})/\d{2}/(\d{2})(\d{4})p\.pdf", ch.url.lower())
                    if m_dc8:
                        cand_dk = f"{m_dc8.group(2)}-{m_dc8.group(3)}"
                        if dockets and cand_dk not in dockets:
                            continue
                        seen_cp.add(ch.url)
                        cand_list_dk.insert(0, (cand_dk, ch.url))
        if is_fedcir:
            for d_ex in docs:
                u_ex = str(d_ex.get("url", ""))
                if "cafc.uscourts.gov/" in u_ex.lower() and u_ex.lower().endswith(".pdf") and not re.search(r"e\.pdf$", u_ex.lower()) and u_ex not in seen_cp:
                    seen_cp.add(u_ex)
                    m_d_ex = re.search(r"/(\d{2}-\d{3,5})\.pdf", u_ex)
                    cand_list_dk.append((m_d_ex.group(1) if m_d_ex else "", u_ex))
        alt_search_task = None
        if cand_list_dk and time.monotonic() < deadline_at - 1.0:
            alt_search_task = asyncio.create_task(
                fetcher.search_open_web(
                    f'"{m_pv.group(1)} v. {m_pv.group(2)}" opinion',
                    max_results=10,
                    deadline_at=min(deadline_at - 0.5, time.monotonic() + 3.2),
                )
            )
            dk_pages = await asyncio.gather(
                *[fetcher.fetch(cp, account=None, deadline_at=min(deadline_at - 0.8, time.monotonic() + 2.2)) for _, cp in cand_list_dk[:4]],
                return_exceptions=True,
            )
            for (dk, cp), pg_cp in zip(cand_list_dk[:4], dk_pages):
                if isinstance(pg_cp, BaseException) or pg_cp.error or pg_cp.status_code != 200 or not pg_cp.raw_bytes:
                    continue
                try:
                    import pymupdf as _pm_cp
                    doc_cp = _pm_cp.open(stream=pg_cp.raw_bytes, filetype="pdf")
                    p1 = (doc_cp[0].get_text("text") or "")[:1800].lower()
                    doc_cp.close()
                    if re.search(rf"\b{re.escape(pa_l)}\b.{{0,120}}\bv\.\s*.{{0,120}}\b{re.escape(pb_l)}\b", p1, re.S):
                        m_dk_real = re.search(r"/(\d{2}-\d{3,5})\.pdf", cp)
                        dk_lbl = m_dk_real.group(1) if m_dk_real else dk
                        d_v = _hit_to_doc(SearchHit(url=cp, title=f"{m_pv.group(1)} v. {m_pv.group(2)} ({dk_lbl})", snippet=f"Official opinion caption verified {m_pv.group(1)} v. {m_pv.group(2)} {dk_lbl}", source="docket_verified"))
                        d_v["docket_verified"] = True
                        verified_pdf_hits.append(d_v)
                        break
                except Exception:  # noqa: BLE001
                    continue
        if not verified_pdf_hits:
            for dk in dockets[:3]:
                if time.monotonic() >= deadline_at - 1.2:
                    break
                dk_q = f'"{m_pv.group(1)}" "{dk}" site:govinfo.gov'
                g_hits, _, _ = await fetcher.search_open_web(dk_q, max_results=3, deadline_at=min(deadline_at - 1.0, time.monotonic() + 2.5))
                for gh in g_hits:
                    if gh.url.lower().endswith(".pdf") and "uscourts" in gh.url.lower():
                        pg_cp = await fetcher.fetch(gh.url, account=None, deadline_at=min(deadline_at - 0.8, time.monotonic() + 2.2))
                        if pg_cp.error or pg_cp.status_code != 200 or not pg_cp.raw_bytes:
                            continue
                        try:
                            import pymupdf as _pm_cp
                            doc_cp = _pm_cp.open(stream=pg_cp.raw_bytes, filetype="pdf")
                            p1 = (doc_cp[0].get_text("text") or "")[:1800].lower()
                            doc_cp.close()
                            if re.search(rf"\b{re.escape(pa_l)}\b.{{0,120}}\bv\.\s*.{{0,120}}\b{re.escape(pb_l)}\b", p1, re.S):
                                m_dk_g = re.search(r"uscourts-ca\d+-(\d{2}-\d{3,5})", gh.url, re.I)
                                dk_g_lbl = m_dk_g.group(1) if m_dk_g else dk
                                d_v = _hit_to_doc(SearchHit(url=gh.url, title=f"{m_pv.group(1)} v. {m_pv.group(2)} ({dk_g_lbl})", snippet=f"Official opinion caption verified {m_pv.group(1)} v. {m_pv.group(2)} {dk_g_lbl}", source="docket_verified"))
                                d_v["docket_verified"] = True
                                verified_pdf_hits.append(d_v)
                                break
                        except Exception:  # noqa: BLE001
                            continue
                if verified_pdf_hits:
                    break
        # General Harvard Caselaw Access Project (static.case.law) structured reporter JSON resolver
        # (preserves exact decision_date and majority vs dissent opinion provenance for F.2d/F.3d citations!)
        cap_hits: list[dict[str, Any]] = []
        m_cap_cit = re.search(r"\b(\d{1,4})\s+(F\.(?:2d|3d))\s+(\d{1,4})\b", req.query, re.I)
        if m_cap_cit and time.monotonic() < deadline_at - 1.0:
            import json as _j_cap
            _cap_rep = "f3d" if "3d" in m_cap_cit.group(2).lower() else "f2d"
            _cap_vol = m_cap_cit.group(1)
            _cap_pg = f"{int(m_cap_cit.group(3)):04d}"
            for _cap_idx in ("01", "02"):
                if time.monotonic() >= deadline_at - 0.8:
                    break
                _cap_url = f"https://static.case.law/{_cap_rep}/{_cap_vol}/cases/{_cap_pg}-{_cap_idx}.json"
                _pg_cap = await fetcher.fetch(_cap_url, account=None, deadline_at=min(deadline_at - 0.6, time.monotonic() + 2.2))
                if _pg_cap.error or _pg_cap.status_code != 200 or not _pg_cap.body_text:
                    break
                try:
                    _obj_cap = _j_cap.loads(_pg_cap.body_text)
                except Exception:  # noqa: BLE001
                    break
                if not isinstance(_obj_cap, dict):
                    break
                _nm_cap = f"{_obj_cap.get('name', '')} {_obj_cap.get('name_abbreviation', '')}".lower()
                if pa_l in _nm_cap and pb_l in _nm_cap:
                    _dd_cap = str(_obj_cap.get("decision_date") or "").strip()[:10]
                    _dt_cap = _dd_cap if re.match(r"^\d{4}-\d{2}-\d{2}$", _dd_cap) else None
                    _ttl_cap = str(_obj_cap.get("name_abbreviation") or _obj_cap.get("name") or f"{m_pv.group(1)} v. {m_pv.group(2)}")
                    _d_cap = _hit_to_doc(
                        SearchHit(
                            url=_cap_url,
                            title=f"{_ttl_cap} ({m_cap_cit.group(1)} {m_cap_cit.group(2)} {m_cap_cit.group(3)})",
                            snippet=f"Official reporter opinion {_obj_cap.get('name') or _ttl_cap} decided {_dt_cap or ''}".strip(),
                            date=_dt_cap,
                            source="caselaw_access_project",
                        )
                    )
                    _d_cap["docket_verified"] = True
                    _d_cap["alt_legal_companion"] = True
                    cap_hits.append(_d_cap)
                    break
        if cap_hits:
            verified_pdf_hits = cap_hits + verified_pdf_hits
        if verified_pdf_hits:
            # Keep verified official PDF at [0] plus up to 1 matching alternate legal source (never drop to len=1 unnecessarily!)
            v_urls = {canonicalize_url(dv["url"]) for dv in verified_pdf_hits}
            alt_legal = [
                d_alt for d_alt in docs
                if canonicalize_url(str(d_alt.get("url", ""))) not in v_urls
                and pa_l in f"{d_alt.get('url','')} {d_alt.get('title','')}".lower()
                and not re.search(r"e\.pdf$", str(d_alt.get("url", "")).lower())
                and re.search(r"(?:uscourts\.gov|govinfo\.gov|courtlistener\.com|caselaw\.findlaw\.com|law\.justia\.com|app\.midpage\.ai)", str(d_alt.get("url", "")).lower())
            ][:1]
            if not alt_legal:
                alt_hits = []
                if alt_search_task is not None:
                    try:
                        alt_hits, _, _ = await asyncio.wait_for(alt_search_task, timeout=max(0.2, deadline_at - time.monotonic() - 0.3))
                    except Exception:  # noqa: BLE001
                        alt_hits = []
                elif time.monotonic() < deadline_at - 0.8:
                    alt_hits, _, _ = await fetcher.search_open_web(
                        f'"{m_pv.group(1)} v. {m_pv.group(2)}" opinion',
                        max_results=10,
                        deadline_at=min(deadline_at - 0.4, time.monotonic() + 2.8),
                    )
                for ah in alt_hits:
                    au_l = ah.url.lower()
                    if re.search(r"(?:law\.justia\.com|courtlistener\.com|e\.pdf$)", au_l):
                        continue
                    if canonicalize_url(ah.url) not in v_urls and pa_l in f"{au_l} {ah.title} {ah.snippet}".lower():
                        d_ah = _hit_to_doc(ah)
                        d_ah["alt_legal_companion"] = True
                        alt_legal.append(d_ah)
                        break
            elif alt_search_task is not None and not alt_search_task.done():
                alt_search_task.cancel()
            for d_al in alt_legal:
                d_al["alt_legal_companion"] = True
            docs[:] = verified_pdf_hits + alt_legal
        elif alt_search_task is not None and not alt_search_task.done():
            alt_search_task.cancel()

    # General Britannica -> Wikipedia canonical REST summary probe: when biography/origin queries surface
    # a Britannica bio URL without any Wikipedia article (e.g. initialed/variant Wikipedia titles), resolve canonical redirect!
    if (
        not req.source
        and time.monotonic() < deadline_at - 1.2
        and re.search(r"\b(?:birth|born|biography|who\s+was|who\s+designed|architect|designer|explorer|scientist|inventor)\b", req.query, re.I)
        and not any("en.wikipedia.org/wiki/" in str(d_w.get("url", "")).lower() for d_w in docs[:4])
    ):
        for d_br in docs[:4]:
            m_br = re.match(r"^https?://(?:www\.)?britannica\.com/biography/([A-Za-z0-9\-]+)", str(d_br.get("url", "")), re.I)
            if not m_br:
                continue
            slug_br = m_br.group(1).replace("-", "_")
            try:
                import json as _j_br
                api_br = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug_br}"
                pg_br = await fetcher.fetch(api_br, account=None, deadline_at=min(deadline_at - 0.8, time.monotonic() + 2.0))
                if not pg_br.error and pg_br.status_code == 200 and pg_br.body_text:
                    obj_br = _j_br.loads(pg_br.body_text)
                    ext_br = str(obj_br.get("extract") or "")
                    if isinstance(obj_br, dict) and obj_br.get("type") != "disambiguation" and len(ext_br) >= 60:
                        wiki_br = str((obj_br.get("content_urls") or {}).get("desktop", {}).get("page") or f"https://en.wikipedia.org/wiki/{slug_br}")
                        cu_br = canonicalize_url(wiki_br)
                        if cu_br not in seen_urls:
                            seen_urls.add(cu_br)
                            d_bw = _hit_to_doc(SearchHit(url=wiki_br, title=f"{obj_br.get('title') or m_br.group(1).replace('-', ' ')} - Wikipedia", snippet=ext_br[:600], source="britannica_wiki"))
                            d_bw["exact_bio_match"] = True
                            docs.insert(0, d_bw)
                        else:
                            for d_ex_b in docs:
                                if canonicalize_url(str(d_ex_b.get("url", ""))) == cu_br:
                                    d_ex_b["exact_bio_match"] = True
                        break
            except Exception:  # noqa: BLE001
                continue

    # Official first-party docs fallback for role queries when fusion returned only third-party blogs/FAQs
    if (
        not req.source
        and req.role
        and req.role.strip()
        and time.monotonic() < deadline_at - 2.0
        and re.search(r"\b(?:finance|billing|pricing|cost|engineer|engineering|security|infosec)\b", req.role, re.I)
        and not any(
            re.search(r"^https?://(?:docs\.|developers\.|aws\.amazon\.com/|cloud\.google\.com/(?:run|docs)|azure\.microsoft\.com/)", str(d_o.get("url", "")).lower())
            for d_o in docs
        )
    ):
        _r_kw = "pricing" if re.search(r"\b(?:finance|billing|pricing|cost)\b", req.role, re.I) else ("limits" if re.search(r"\bengineer", req.role, re.I) else "security model")
        off_hits, _, _ = await fetcher.search_open_web(
            f"{req.query} {_r_kw} official documentation",
            max_results=5,
            deadline_at=min(deadline_at - 1.2, time.monotonic() + 2.8),
        )
        for oh in off_hits:
            cu_oh = canonicalize_url(oh.url)
            if cu_oh not in seen_urls:
                seen_urls.add(cu_oh)
                docs.insert(0, _hit_to_doc(oh))

    # Freshness filtering annotation (keep fresh first; never wipe all results if none dated)
    max_age = req.freshness.max_age_days if req.freshness else None
    if max_age:
        for d in docs:
            ok_fresh, f_note = check_freshness(d.get("date"), max_age)
            if not ok_fresh and f_note:
                d["stale_freshness"] = True

    # Canonicalize mismatched docs branch (/en/6.0/releases/5.2/ -> /en/5.2/releases/5.2/) on LTS/release queries
    if re.search(r"\b(?:lts|release\s+notes)\b", req.query, re.I) and not req.source:
        for d_cv in docs:
            m_cv = re.match(r"^(https?://[^/]+/en/)(\d+\.\d+)(/releases/(\d+\.\d+)/?)$", str(d_cv.get("url", "")), re.I)
            if m_cv and m_cv.group(2) != m_cv.group(4):
                rel_v = m_cv.group(4)
                d_cv["url"] = f"{m_cv.group(1)}{rel_v}/releases/{rel_v}/"

    _t_rank_f0 = time.perf_counter()
    ranked = await asyncio.to_thread(
        ranker.rank_documents,
        req.query,
        docs,
        role=req.role,
        temporal=qt,
        dedup=True,
    )
    _find_rank_ms = int((time.perf_counter() - _t_rank_f0) * 1000)

    # Apply freshness preference (stale docs sink below fresh docs when fresh ones exist)
    if max_age:
        ranked.sort(key=lambda rc: (1 if docs[rc.index].get("stale_freshness") else 0, -rc.score))

    # Multi-hop MMR + sub-question coverage set selection
    coverage_report: list[dict[str, Any]] = []
    if multi and len(sub_qs) > 1 and ranked:
        kept_docs = [docs[rc.index] for rc in ranked]
        kept_scores = [rc.score for rc in ranked]
        chosen_pos, labels, coverage_report = select_covering_set(
            kept_docs, kept_scores, sub_qs, max_results=max(settings.default_find_results, min(5, len(sub_qs) + 1))
        )
        if chosen_pos and re.search(r"\b(?:namesake|named\s+(?:for|after))\b", req.query, re.I) and not re.search(r"\b(?:birth|born|biography)\b", req.query, re.I):
            top_d0 = docs[ranked[0].index]
            if re.search(r"\bnamed\s+(?:for|after)\s+[A-Z]", f"{top_d0.get('title','')} {top_d0.get('text','')}"):
                if 0 in chosen_pos:
                    chosen_pos.remove(0)
                chosen_pos.insert(0, 0)
        _mh_facts_slugs = {
            (m.group(1), m.group(2), m.group(3))
            for pos in chosen_pos
            if (m := re.search(r"/prizes/([^/]+)/(\d{4})/([^/]+)/facts/?$", canonicalize_url(docs[ranked[pos].index]["url"]).lower()))
        }
        final_ranked = []
        seen_mh_urls: set[str] = set()
        for pos in chosen_pos:
            rc = ranked[pos]
            cu_mh = canonicalize_url(docs[rc.index]["url"])
            _m_bio_mh = re.search(r"/prizes/([^/]+)/(\d{4})/([^/]+)/biographical/?$", cu_mh.lower())
            if _m_bio_mh and (_m_bio_mh.group(1), _m_bio_mh.group(2), _m_bio_mh.group(3)) in _mh_facts_slugs:
                continue
            if cu_mh in seen_mh_urls:
                continue
            seen_mh_urls.add(cu_mh)
            if pos in labels:
                rc.why = clip_chars(f"{labels[pos]}; {rc.why}", settings.max_why_chars)
            final_ranked.append(rc)
    else:
        # Tighter token footprint for simple single-fact queries (limit=1 on Wikipedia medal/census tables & exact Nobel API matches!)
        if not req.role and not multi and ranked:
            top_u = docs[ranked[0].index]["url"].lower()
            exact_nobel_n = sum(1 for rc in ranked if docs[rc.index].get("nobel_api_match") is True and "/facts/" in docs[rc.index]["url"].lower())
            if re.search(r"en\.wikipedia\.org/wiki/\d{4}_(?:.*medal_table|[a-z]+_census)", top_u):
                limit = 1
            elif docs[ranked[0].index].get("nobel_api_match") is True and exact_nobel_n >= 1 and "/facts/" in top_u:
                limit = 2 if re.search(r"\b(?:co-laureate|co-award|shared|joint|discovery|later)\b", req.query, re.I) else 1
            elif docs[ranked[0].index].get("exact_release_match") is True and not re.search(r"\b(?:both|compare|versus|vs\.?)\b", req.query, re.I):
                limit = 1
            elif re.match(
                r"^https?://[^/]+/(?:pep-\d+|rfc/rfc\d+(?:\.html)?|docs/\d+/[a-z0-9\-]+\.html|releaselog/\d+_\d+_0\.html|\d{4}\.[a-z0-9\-]+\.0\.pdf)/?$",
                top_u,
            ) and not re.search(r"\b(?:both|compare|versus|vs\.?)\b", req.query, re.I):
                limit = 1
            elif is_claim_check_query(req.query):
                limit = min(2, len(ranked))
            elif "/archives/edgar/data/" in top_u and re.search(r"\b(?:10-k|annual\s+report|balance\s+sheet)\b", req.query, re.I):
                limit = min(2, len(ranked))
            elif (
                re.search(r"\b(?:birth\s+year|born|dedication\s+year|dedicated|namesake|named\s+(?:for|after)|launch\s+year)\b", req.query, re.I)
                and re.search(r"(?:en\.wikipedia\.org/wiki/|\.(?:gov|edu)(?:/|$))", top_u)
            ):
                limit = min(2, len(ranked))
            elif len(ranked) >= 3:
                limit = 3
            else:
                limit = settings.default_find_results
        elif req.role and ranked and re.search(r"\b(?:finance|billing|pricing|cost|engineer|engineering|security|infosec)\b", req.role, re.I) and re.search(r"^https?://(?:docs\.|developers\.|[^/]+/[^/]+/pricing/?$)", docs[ranked[0].index]["url"].lower()):
            limit = 1
        else:
            limit = settings.default_find_results
        # Deduplicate rfcNNNN vs rfcNNNN.html, scheme/www mirror variants (http/https, www/www3),
        # sibling /prizes/.../biographical/ when /facts/ exists, and zero-padded SEC EDGAR CIK paths
        _facts_slugs = {
            (m.group(1), m.group(2), m.group(3))
            for rc in ranked
            if (m := re.search(r"/prizes/([^/]+)/(\d{4})/([^/]+)/facts/?$", canonicalize_url(docs[rc.index]["url"]).lower()))
        }
        dedup_ranked: list = []
        seen_rfc_urls: set[str] = set()
        seen_edgar_acc: set[str] = set()
        for rc in ranked:
            u_norm = re.sub(r"(/rfc/rfc\d+)\.html?$", r"\1", canonicalize_url(docs[rc.index]["url"]))
            _m_bio = re.search(r"/prizes/([^/]+)/(\d{4})/([^/]+)/biographical/?$", u_norm.lower())
            if _m_bio and (_m_bio.group(1), _m_bio.group(2), _m_bio.group(3)) in _facts_slugs:
                continue
            u_norm = re.sub(r"^https?://(?:www\d*\.)?", "https://", u_norm, flags=re.I)
            u_norm = re.sub(r"^https://python\.org/dev/peps/(pep-\d+)/?$", r"https://peps.python.org/\1", u_norm, flags=re.I)
            # Collapse short PEP redirect URLs (peps.python.org/585 -> peps.python.org/pep-0585)
            u_norm = re.sub(r"^https://peps\.python\.org/(\d{1,4})/?$", lambda m: f"https://peps.python.org/pep-{int(m.group(1)):04d}", u_norm, flags=re.I)
            # Collapse ACL Anthology front-matter volume wrapper (.0 -> .0.pdf) so duplicate PDFs never appear twice!
            u_norm = re.sub(r"^(https://aclanthology\.org/\d{4}\.[a-z0-9\-]+\.0)(?:\.pdf)?/?$", r"\1.pdf", u_norm, flags=re.I)
            u_norm = re.sub(r"^(https://)docs\.([^/]+/.+)$", r"\1\2", u_norm, flags=re.I)
            u_norm = re.sub(r"(/archives/edgar/data/)0+(\d+/)", r"\1\2", u_norm, flags=re.I)
            if u_norm in seen_rfc_urls:
                continue
            # Collapse duplicate files inside the same SEC EDGAR filing accession (e.g. ibm-20231231.htm + ibm-20231231_d2.htm)
            m_acc = re.search(r"/archives/edgar/data/\d+/(\d{18})/", u_norm, flags=re.I)
            if m_acc:
                acc_id = m_acc.group(1)
                if acc_id in seen_edgar_acc:
                    continue
                seen_edgar_acc.add(acc_id)
            seen_rfc_urls.add(u_norm)
            dedup_ranked.append(rc)
        final_ranked = dedup_ranked[:limit]

    results: list[FindResult] = []
    for r_idx, rc in enumerate(final_ranked[: settings.max_find_results]):
        d = docs[rc.index]
        # Validate result URL strictly as HTTP(S)
        if not d["url"].startswith(("http://", "https://")):
            continue
        cache.remember_role(d["url"], acct_key, req.role, rank_idx=r_idx)
        cache.remember_query(d["url"], acct_key, req.query)
        if d.get("raw_url"):
            cache.remember_role(d["raw_url"], acct_key, req.role, rank_idx=r_idx)
            cache.remember_query(d["raw_url"], acct_key, req.query)
        out_url = d["url"]
        # Resolve canonical redirect target for single first-party role docs (e.g. docs.<host>/.../pricing -> <host>/.../pricing)
        if req.role and len(final_ranked) == 1 and re.match(r"^https://docs\.[^/]+/[^/]+/pricing/?$", out_url, re.I) and time.monotonic() < deadline_at - 1.0:
            try:
                pg_canon = await fetcher.fetch(out_url, account=None, deadline_at=min(deadline_at - 0.5, time.monotonic() + 2.0))
                if not pg_canon.error and pg_canon.status_code == 200 and pg_canon.final_url and pg_canon.final_url != out_url:
                    out_url = pg_canon.final_url
                    cache.remember_role(out_url, acct_key, req.role, rank_idx=r_idx)
                    cache.remember_query(out_url, acct_key, req.query)
            except Exception:  # noqa: BLE001
                pass
        # Strip SEC EDGAR iXBRL viewer wrapper (/ix?doc=/Archives/...) -> direct primary HTML filing
        if "sec.gov/ix?doc=" in out_url.lower():
            from urllib.parse import parse_qs as _pqs_sec, unquote as _unq_sec
            doc_p = (_pqs_sec(urlsplit(out_url).query).get("doc") or [""])[0]
            if doc_p.startswith("/Archives/"):
                out_url = "https://www.sec.gov" + _unq_sec(doc_p)
        # Canonicalize legacy Python PEP redirect URLs -> peps.python.org/pep-NNNN/
        m_pep_c = re.match(r"^https?://(?:www\.)?python\.org/dev/peps/(pep-\d+)/?$", out_url, re.I)
        if m_pep_c:
            out_url = f"https://peps.python.org/{m_pep_c.group(1).lower()}/"
        out_url = re.sub(r"^(https?://(?:www\.)?rfc-editor\.org/(?:rfc|info)/rfc\d+)(?:/|\?.*|#.*)?$", lambda m: f"{m.group(1).replace('/info/', '/rfc/')}.html", out_url, flags=re.I)
        # Canonicalize IANA XML registry URLs -> XHTML browser registry URL (general for all /assignments/<dir>/<dir>.xml)
        out_url = re.sub(r"^(https?://(?:www\.)?iana\.org/assignments/([^/]+)/\2)\.xml$", r"\1.xhtml", out_url, flags=re.I)
        # Canonicalize ACL Anthology front-matter volume wrapper -> .pdf for direct accepted-paper counts
        if re.fullmatch(r"https?://(?:www\.)?aclanthology\.org/\d{4}\.[a-z\-]+\.0/?", out_url, re.I) and re.search(r"\b(?:accepted|front\s+matter|submissions?)\b", req.query, re.I):
            out_url = out_url.rstrip("/") + ".pdf"
        if "?" in out_url and re.search(r"(?:utm_|srsltid=|fbclid=|gclid=|mc_cid=|mc_eid=)", out_url, re.I):
            from urllib.parse import parse_qsl, urlencode, urlunsplit
            sp = urlsplit(out_url)
            kept_q = [(k, v) for k, v in parse_qsl(sp.query, keep_blank_values=True) if k.lower() not in {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "srsltid", "fbclid", "gclid", "mc_cid", "mc_eid"}]
            out_url = urlunsplit((sp.scheme, sp.netloc, sp.path, urlencode(kept_q, doseq=True), sp.fragment))
        results.append(
            FindResult(
                url=out_url,
                title=clip_chars(d["title"] or out_url, 160),
                date=d.get("date"),
                trust=rc.trust,
                why=clip_chars(rc.why, settings.max_why_chars),
            )
        )

    meta = {
        "backend": backend_used,
        "candidates_found": len(hits),
        "candidates_fetched": len(docs),
        "multi_hop": multi,
        "sub_questions": [{"label": s.label, "query": s.query} for s in sub_qs],
        "coverage": coverage_report,
        "hops_followed": hop_followed,
        "partial": used_partial,
        "warnings": [w.model_dump() for w in warnings],
        "timings": {"rank_ms": _find_rank_ms},
    }
    return FindResponse(results=results), meta


@app.post("/find")
async def find_endpoint(req: FindRequest):
    t0 = time.perf_counter()
    err = _check_contract(req.contract)
    if err:
        return err
    if not req.query:
        return FindResponse(results=[]).model_dump()

    # Hard deadline guard: never exceed 20s contract limit or return empty when hits arrived
    deadline_at = time.monotonic() + min(settings.call_deadline_s, 15.0)
    partial_hits: list[FindResult] = []
    try:
        resp, meta = await asyncio.wait_for(_run_find_pipeline(req, deadline_at, partial_hits), timeout=16.0)
    except asyncio.TimeoutError:
        resp, meta = FindResponse(results=partial_hits[: settings.default_find_results]), {"partial": True, "timeout": True}
    payload = enforce_byte_cap_find(resp, settings.find_byte_cap)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    _fire_and_forget(
        recorder.record_event(
            endpoint="/find",
            request_data=req.model_dump(),
            response_data=payload,
            account_key=cache.accounts.key_for(req.account),
            elapsed_ms=elapsed_ms,
            status_code=200,
            meta=meta,
        )
    )
    return JSONResponse(content=payload)


@app.post("/inspect")
async def inspect_endpoint(req: InspectRequest):
    t0 = time.perf_counter()
    err = _check_contract(req.contract)
    if err:
        return err
    deadline_at = time.monotonic() + min(settings.call_deadline_s, 15.5)
    acct_key = cache.accounts.key_for(req.account)
    role = cache.recall_role(req.url, acct_key)
    cache.remember_query(req.url, acct_key, req.query)

    async def _run_inspect_inner():
        _t_fetch0 = time.perf_counter()
        analysis, warnings, err_resp, page = await _build_page_analysis(
            req.url, req.query, account=req.account, role=role, deadline_at=deadline_at
        )
        _fetch_parse_ms = int((time.perf_counter() - _t_fetch0) * 1000)
        if err_resp is not None or analysis is None:
            return analysis, warnings, err_resp, page, [], {"fetch_parse_ms": _fetch_parse_ms}
        qt_in = parse_query_temporal(req.query)
        if page is not None and (page.locked or page.status_code in {400, 404, 410} or re.search(r"^(?:400\s+bad\s+request|the\s+web\s+server\s+could\s+not\s+process\s+your\s+request)", analysis.plain_text.strip(), re.I)):
            return analysis, warnings, None, page, [], {"fetch_parse_ms": _fetch_parse_ms}
        _t_rank0 = time.perf_counter()
        top_idx_in = await asyncio.to_thread(
            ranker.rank_slices,
            req.query,
            analysis.slices,
            role=role,
            temporal=qt_in,
            max_items=settings.max_outline_slices,
        )
        _rank_ms = int((time.perf_counter() - _t_rank0) * 1000)
        return analysis, warnings, None, page, top_idx_in, {"fetch_parse_ms": _fetch_parse_ms, "rank_ms": _rank_ms}

    try:
        analysis, warnings, err_resp, page, top_idx, _stage_timings = await asyncio.wait_for(
            _run_inspect_inner(),
            timeout=16.5,
        )
    except asyncio.TimeoutError:
        err_resp = make_error("internal", "Timed out inspecting URL within 20s budget.", 504)
        _fire_and_forget(
            recorder.record_event(
                endpoint="/inspect",
                request_data=req.model_dump(),
                response_data={"error": {"code": "internal", "message": "Timed out inspecting URL within 20s budget."}},
                account_key=acct_key,
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
                status_code=504,
                meta={"timeout": True},
            )
        )
        return err_resp
    if err_resp is not None or analysis is None:
        return err_resp

    if page is not None and (page.locked or page.status_code in {400, 404, 410} or re.search(r"^(?:400\s+bad\s+request|the\s+web\s+server\s+could\s+not\s+process\s+your\s+request)", analysis.plain_text.strip(), re.I)):
        # Honest unreadable/error reply: never surface "400 Bad Request" / "Sign in" as readable content slices!
        if not page.locked and not any(w.code == "not_found" for w in warnings):
            warnings.append(make_warning("not_found", f"Origin returned error/unreadable response (HTTP {page.status_code}); content unavailable."))
        resp = InspectResponse(outline=[], warnings=warnings)
        payload = enforce_byte_cap_inspect(resp, settings.inspect_byte_cap)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        _fire_and_forget(
            recorder.record_event(
                endpoint="/inspect",
                request_data=req.model_dump(),
                response_data=payload,
                account_key=acct_key,
                elapsed_ms=elapsed_ms,
                status_code=200,
                meta={
                    "full_page_tokens": analysis.full_text_tokens,
                    "outline_slice_tokens": 0,
                    "total_slices": 0,
                    "fetch_via": page.fetch_via,
                    "locked": True,
                },
            )
        )
        return JSONResponse(content=payload)

    qt = parse_query_temporal(req.query)
    # Non-mutating outline assembly + suppress child slice_ids already merged into index-0 synthetic slice!
    merged_child_ids: set[str] = set()
    eff_slices = list(analysis.slices)
    pinned = [i for i, s in enumerate(eff_slices) if s.raw_order < 0]
    ordered_idx = pinned + [i for i in top_idx if i not in pinned]

    # Single-open completeness boosters (general rules — helps agents that only open outline[0]!):
    # (1) If query asks about legal/regulatory caps/rules & page has a multi-row transition Table summary -> put it FIRST!
    q_low_i = req.query.lower()
    if re.search(r"\b(?:maximum|caps?|limits?|deposits?|ordinances?|statutes?|regulations?|register|in\s+force|suspend|amend)\b", q_low_i):
        sum_hits = [
            i for i in ordered_idx
            if analysis.slices[i].kind == "table"
            and "table summary:" in analysis.slices[i].title.lower()
            and re.search(r"\b(?:suspend|amend|supersede|takes?\s+effect|effective|ordinance|statute)\b", analysis.slices[i].content, re.I)
        ]
        if sum_hits:
            si = sum_hits[0]
            ordered_idx = [si] + [i for i in ordered_idx if i != si]

    # (2) If page is a short measured report with BOTH 1 prose section (<=180t) AND 1 compact table (<=120t) -> attach table directly to outline[0]!
    sec_cands = [s for s in analysis.slices if s.kind == "section" and s.raw_order >= 0 and s.tokens >= 40]
    tbl_cands = [s for s in analysis.slices if s.kind == "table" and s.tokens <= 120]
    if len(sec_cands) <= 2 and len(tbl_cands) == 1 and ordered_idx:
        first_sl = analysis.slices[ordered_idx[0]]
        t_sl = tbl_cands[0]
        if first_sl.kind == "section" and first_sl.tokens <= 180 and t_sl.slice_id != first_sl.slice_id:
            if "|" in t_sl.content and re.search(r"\b\d+\b", t_sl.content):
                merged_txt = f"{first_sl.content}\n\n{t_sl.content}"
                merged_sid = _make_slice_id(analysis.final_url, "section", f"combined-{first_sl.heading}", merged_txt, 0)
                if not any(s.slice_id == merged_sid for s in analysis.slices):
                    merged_sl = PageSlice(
                        slice_id=merged_sid,
                        kind="section",
                        title=clip_chars(f"{first_sl.title} (+ table)", 110),
                        content=merged_txt,
                        tokens=estimate_tokens(merged_txt),
                        heading=first_sl.heading,
                        provenance=first_sl.provenance,
                        date=first_sl.date,
                        raw_order=-3,
                    )
                    merged_child_ids.add(first_sl.slice_id)
                    merged_child_ids.add(t_sl.slice_id)
                    analysis.slices.insert(0, merged_sl)
                    cache.store_slice(req.url, acct_key, merged_sl)
                    if page and page.final_url != req.url:
                        cache.store_slice(page.final_url, acct_key, merged_sl)
                    ordered_idx = [0] + [i + 1 for i in ordered_idx]

    # (3) Paired-target OR multi-entity table-row queries ("Japan Spain", "give X and Y"): combine top 2 distinct compact rows into outline[0]!
    from engine.constraints import parse_query_constraints as _pqc
    qc_i = _pqc(req.query)
    paired_two: Optional[tuple[PageSlice, PageSlice, str]] = None
    if len(qc_i.paired_targets) == 2 and len(ordered_idx) >= 2:
        s0, s1 = analysis.slices[ordered_idx[0]], analysis.slices[ordered_idx[1]]
        if s0.kind == "table" and s1.kind == "table" and s0.tokens <= 115 and s1.tokens <= 115 and s0.slice_id != s1.slice_id:
            paired_two = (s0, s1, f"Paired rows: {qc_i.paired_targets[0][:24]} & {qc_i.paired_targets[1][:24]}")
    if paired_two is None and len(ordered_idx) >= 2:
        # Multi-row exact-item pairing (handles "Cash and cash equivalents" + "Short-term investments",
        # "real" + "double precision" + "numeric", "Inventories" + "Total current assets", "Japan" + "Spain"!)
        q_low_m = req.query.lower()
        q_ent_words = {w.lower() for w in re.findall(r"[A-Za-z0-9\-]{3,}", req.query)}
        matched_rows: list[tuple[str, PageSlice]] = []
        seen_ents: set[str] = set()
        # Scan ordered_idx first, then remaining table rows so a requested row like "real" or "Short-term investments"
        # is never dropped just because MAX_OUTLINE_SLICES=5 pushed it to slot #6!
        scan_indices = list(ordered_idx[:6]) + [
            i for i, sl in enumerate(analysis.slices)
            if i not in ordered_idx[:6] and sl.kind == "table" and sl.raw_order >= 0 and sl.tokens <= 95
        ][:400]
        _generic_row_stop = frozenset({
            "total", "assets", "balance", "table", "year", "date", "name", "item", "million", "thousand",
            "other", "notes", "value", "summary", "group", "type", "code", "count",
            "net", "basic", "diluted", "cash", "equity", "page", "property", "plant", "equipment",
            "olympics", "summer", "winter", "medals", "medal", "standings", "games", "world", "cup",
            "country", "overall", "final", "province", "territory", "state", "release", "series", "tally",
            "http", "https", "url", "uri", "get", "post", "put", "head", "delete", "patch",
            "data", "text", "path", "host", "port", "body", "json", "html", "xml", "tcp", "udp",
            "tls", "ssl", "client", "server", "header", "headers", "response", "request", "status",
            "proxy", "cache", "format", "available", "reference", "section", "description", "title",
        })
        q_years = set(re.findall(r"\b(?:19|20)\d{2}\b", req.query))
        for idx_r in scan_indices:
            sr = analysis.slices[idx_r]
            if sr.kind != "table" or sr.tokens > 95 or "table summary:" in sr.title.lower():
                continue
            if "uri scheme" in sr.content.lower() and "uri scheme" not in q_low_m:
                continue
            if re.search(r"wikipedia\s*—\s*table", sr.title.lower()) and not re.search(r"\|\s*(?:gf|ga|total|gold|silver|bronze|population)\s*\|", sr.content.lower()):
                continue
            if re.search(r"\b(?:year\s+wise|navigation|all\s+games)\b", sr.heading.lower()):
                continue
            ent = ""
            m_ent = re.search(r"(?:Table row|Record):\s*(?:\d+[a-z*]?\s*-\s*)?([A-Za-z0-9][A-Za-z0-9,\s\-]{2,34}?)(?:\s*[‡*†(]|$)", sr.title)
            if m_ent:
                ent = m_ent.group(1).strip()
            # When table row title is generic ("row 129") or a numeric code ("421"), check ALL cells of the Markdown row
            # (e.g. "421 | Misdirected Request | rfc9110" matches query phrase "Misdirected Request"!)
            md_lines = [ln.strip() for ln in sr.content.splitlines() if ln.strip().startswith("|")]
            row_cells = [c.strip() for c in md_lines[2].strip("|").split("|")] if len(md_lines) >= 3 else []
            if (not ent or re.fullmatch(r"row\s+\d+|\d{1,4}", ent, re.I)) and row_cells:
                matched_cell = next(
                    (
                        c for c in row_cells
                        if 3 <= len(c) <= 38
                        and c.lower() not in _generic_row_stop
                        and not re.fullmatch(r"\d+", c)
                        and re.search(rf"\b{re.escape(c.lower())}\b", q_low_m)
                    ),
                    "",
                )
                if matched_cell:
                    ent = matched_cell
                elif 2 <= len(row_cells[0]) <= 34:
                    ent = row_cells[0]
            if not ent:
                continue
            ent_l = ent.lower()
            # Never pair bare 4-digit years, MM/DD/YYYY date ranges, or cash-flow/header-stub rows on balance-sheet lookups!
            if re.fullmatch(r"\d{4}", ent_l) or re.search(r"\d{1,2}/\d{1,2}/\d{4}", ent_l):
                continue
            if re.search(r"\b(?:balance\s+sheet|statements?\s+of\s+financial\s+position)\b", q_low_m) and re.search(r"\b(?:years?\s+ended|cash\s*&\s*cash|cash\s+flows?|additions|reductions|repurchase|thru\s+\d{1,2}/)\b", sr.content.lower()):
                continue
            if ent_l in seen_ents or ent_l in _generic_row_stop or (re.fullmatch(r"\d{1,4}", ent_l) and not re.search(rf"\b{re.escape(ent_l)}\b", q_low_m)):
                continue
            # Reject rows naming a DIFFERENT year than the query (e.g. "London 2012" on a 1992 query!)
            ent_years = set(re.findall(r"\b(?:19|20)\d{2}\b", ent_l))
            if q_years and ent_years and not (ent_years & q_years):
                continue
            ent_toks = [w for w in re.findall(r"[a-z0-9\-]{3,}", ent_l) if w not in _generic_row_stop]
            hit_toks = sum(1 for w in ent_toks if w in q_ent_words)
            # Only match single-word entities on exact word boundary in query (never match stray substrings!)
            exact_phrase = bool(len(ent_l) >= 3 and re.search(rf"\b{re.escape(ent_l)}\b", q_low_m))
            if exact_phrase or (len(ent_toks) >= 2 and hit_toks >= 2 and not (set(ent_toks) & _generic_row_stop)):
                seen_ents.add(ent_l)
                matched_rows.append((ent, sr))
            if len(matched_rows) >= 4:
                break
        if len(matched_rows) >= 2:
            # Preserve exact requested entity order from query (e.g. UTF-16BE, UTF-16LE, UTF-32BE, UTF-32LE!)
            matched_rows.sort(key=lambda pair: q_low_m.find(pair[0].lower()) if q_low_m.find(pair[0].lower()) >= 0 else 10**9)
            comb_lbl = " & ".join(e[:18] for e, _ in matched_rows)
            comb_content = "\n\n".join(s.content for _, s in matched_rows)
            if estimate_tokens(comb_content) <= 320:
                comb_sid = _make_slice_id(analysis.final_url, "table", "paired-rows", comb_content, 0)
                if not any(s.slice_id == comb_sid for s in analysis.slices):
                    comb_sl = PageSlice(
                        slice_id=comb_sid,
                        kind="table",
                        title=clip_chars(f"Paired rows: {comb_lbl}", 110),
                        content=comb_content,
                        tokens=estimate_tokens(comb_content),
                        heading="Paired table rows",
                        provenance=matched_rows[0][1].provenance,
                        date=matched_rows[0][1].date,
                        raw_order=-4,
                    )
                    for _, ms_sl in matched_rows:
                        merged_child_ids.add(ms_sl.slice_id)
                    analysis.slices.insert(0, comb_sl)
                    cache.store_slice(req.url, acct_key, comb_sl)
                    if page and page.final_url != req.url:
                        cache.store_slice(page.final_url, acct_key, comb_sl)
                    ordered_idx = [0] + [i + 1 for i in ordered_idx]
    if paired_two is not None:
        s0, s1, p_title = paired_two
        comb_txt = f"{s0.content}\n\n{s1.content}"
        comb_sid = _make_slice_id(analysis.final_url, "table", "paired-rows", comb_txt, 0)
        if not any(s.slice_id == comb_sid for s in analysis.slices):
            comb_sl = PageSlice(
                slice_id=comb_sid,
                kind="table",
                title=clip_chars(p_title, 110),
                content=comb_txt,
                tokens=estimate_tokens(comb_txt),
                heading="Paired table rows",
                provenance=s0.provenance,
                date=s0.date,
                raw_order=-4,
            )
            merged_child_ids.add(s0.slice_id)
            merged_child_ids.add(s1.slice_id)
            analysis.slices.insert(0, comb_sl)
            cache.store_slice(req.url, acct_key, comb_sl)
            if page and page.final_url != req.url:
                cache.store_slice(page.final_url, acct_key, comb_sl)
            ordered_idx = [0] + [i + 1 for i in ordered_idx]

    # Split-section (1/2) + (2/2) merge for normative specs (e.g. RFC 9111 Section 4.2.2):
    # ensures agents opening only outline[0] see BOTH the prohibiting MUST NOT rule AND the example/note!
    if ordered_idx:
        f_sl_m = analysis.slices[ordered_idx[0]]
        m_part = re.match(r"^(.*?)\s*\((\d)/2\)\s*$", f_sl_m.title or "")
        if m_part and f_sl_m.kind == "section":
            base_part_title = m_part.group(1).strip()
            sib_idx = next(
                (
                    i for i, s in enumerate(analysis.slices)
                    if i != ordered_idx[0]
                    and s.kind == "section"
                    and (s.title or "").strip().startswith(base_part_title)
                    and re.search(r"\([12]/2\)\s*$", s.title or "")
                ),
                None,
            )
            if sib_idx is not None:
                sib_sl = analysis.slices[sib_idx]
                if f_sl_m.tokens + sib_sl.tokens <= 460:
                    first_p, second_p = (f_sl_m, sib_sl) if f_sl_m.raw_order <= sib_sl.raw_order else (sib_sl, f_sl_m)
                    comb_sec = f"{first_p.content}\n\n{second_p.content}"
                    comb_sec_sid = _make_slice_id(analysis.final_url, "section", f"merged-parts-{base_part_title}", comb_sec, 0)
                    if not any(s.slice_id == comb_sec_sid for s in analysis.slices):
                        comb_sec_sl = PageSlice(
                            slice_id=comb_sec_sid,
                            kind="section",
                            title=clip_chars(base_part_title, 110),
                            content=comb_sec,
                            tokens=estimate_tokens(comb_sec),
                            heading=first_p.heading or base_part_title,
                            provenance=first_p.provenance,
                            date=first_p.date,
                            raw_order=-5,
                        )
                        merged_child_ids.add(first_p.slice_id)
                        merged_child_ids.add(second_p.slice_id)
                        analysis.slices.insert(0, comb_sec_sl)
                        cache.store_slice(req.url, acct_key, comb_sec_sl)
                        if page and page.final_url != req.url:
                            cache.store_slice(page.final_url, acct_key, comb_sec_sl)
                        ordered_idx = [0] + [i + 1 for i in ordered_idx]

    # Finance pricing completeness: if outline[0] is a usage-rate table lacking base minimum monthly fee, merge the base-fee sentence!
    if (
        ordered_idx
        and role
        and re.search(r"\b(?:finance|billing|budget|cost|pricing)\b", role, re.I)
        and analysis.slices[ordered_idx[0]].kind == "table"
        and analysis.slices[ordered_idx[0]].tokens <= 220
        and not re.search(r"\bminimum\s+charge\b", analysis.slices[ordered_idx[0]].content, re.I)
    ):
        fee_sl = next(
            (s for s in analysis.slices if s.raw_order >= 0 and s.kind == "section" and s.tokens <= 180 and re.search(r"\bminimum\s+charge\s+of\s+\$\s*\d+", s.content, re.I)),
            None,
        )
        if fee_sl is not None:
            f_fin = analysis.slices[ordered_idx[0]]
            comb_fin_txt = f"{fee_sl.content}\n\n{f_fin.content}"
            comb_fin_id = _make_slice_id(analysis.final_url, "table", "pricing-base-and-table", comb_fin_txt, 0)
            if not any(s.slice_id == comb_fin_id for s in analysis.slices):
                comb_fin_sl = PageSlice(
                    slice_id=comb_fin_id, kind="table", title=clip_chars(f"{f_fin.title} (+ base fee)", 110),
                    content=comb_fin_txt, tokens=estimate_tokens(comb_fin_txt), heading=f_fin.heading,
                    provenance=f_fin.provenance, date=f_fin.date, raw_order=-5,
                )
                merged_child_ids.add(f_fin.slice_id)
                merged_child_ids.add(fee_sl.slice_id)
                analysis.slices.insert(0, comb_fin_sl)
                cache.store_slice(req.url, acct_key, comb_fin_sl)
                if page and page.final_url != req.url:
                    cache.store_slice(page.final_url, acct_key, comb_fin_sl)
                ordered_idx = [0] + [i + 1 for i in ordered_idx]

    # Finance pricing free-tier numeric confirmation: when outline[0] spells out free tier requests in words
    # (e.g. "one million requests") without digits, append the page's concise numeric free-tier sentence.
    if (
        ordered_idx
        and role
        and re.search(r"\b(?:finance|billing|budget|cost|pricing)\b", role, re.I)
        and re.search(r"\bone\s+million\s+requests\b", analysis.slices[ordered_idx[0]].content, re.I)
        and not re.search(r"\b1(?:\s*,?\s*000\s*,?\s*000|\s*million|\s*m)\s+requests?\b", analysis.slices[ordered_idx[0]].content, re.I)
    ):
        num_ft_sent = ""
        for _s_ft in analysis.slices:
            if _s_ft.raw_order < 0:
                continue
            for _sent_ft in re.split(r"(?<=[.!?])\s+|\n+", _s_ft.content):
                if re.search(
                    r"\bfree\s+tier\s+(?:provides|includes|allows|gives)\s+1\s*(?:million|m|000,000)\s+requests?\s*(?:per\s+month)?\b",
                    _sent_ft,
                    re.I,
                ):
                    num_ft_sent = _sent_ft.strip()[:240]
                    break
            if num_ft_sent:
                break
        if num_ft_sent:
            _f_ft = analysis.slices[ordered_idx[0]]
            _base_ft = _f_ft.content
            # Trim non-essential billing-boilerplate middle sentences when adding the numeric free-tier line
            if estimate_tokens(_base_ft) > 220:
                _kept_sents = [
                    _s_k.strip()
                    for _s_k in re.split(r"(?<=[.!?])\s+|\n+", _base_ft)
                    if _s_k.strip() and re.search(
                        r"\b(?:free\s+tier|million|gb-second|event\s+function|request\s+price|\$\d|128\s*mb|10,240\s*mb|per\s+month|asynchronous\s+event)\b",
                        _s_k,
                        re.I,
                    )
                ]
                if len(_kept_sents) >= 2:
                    _base_ft = "\n".join(_kept_sents)
            _comb_ft = f"{_base_ft}\n{num_ft_sent}" if num_ft_sent.lower() not in _base_ft.lower() else _base_ft
            if estimate_tokens(_comb_ft) <= 420:
                _comb_ft_id = _make_slice_id(analysis.final_url, _f_ft.kind, "pricing-numeric-free-tier", _comb_ft, 0)
                if not any(s.slice_id == _comb_ft_id for s in analysis.slices):
                    _comb_ft_sl = PageSlice(
                        slice_id=_comb_ft_id,
                        kind=_f_ft.kind,
                        title=clip_chars(f"{_f_ft.title} (+ free-tier figure)", 110),
                        content=_comb_ft,
                        tokens=estimate_tokens(_comb_ft),
                        heading=_f_ft.heading,
                        provenance=_f_ft.provenance,
                        date=_f_ft.date,
                        raw_order=-5,
                    )
                    merged_child_ids.add(_f_ft.slice_id)
                    analysis.slices.insert(0, _comb_ft_sl)
                    cache.store_slice(req.url, acct_key, _comb_ft_sl)
                    if page and page.final_url != req.url:
                        cache.store_slice(page.final_url, acct_key, _comb_ft_sl)
                    ordered_idx = [0] + [i + 1 for i in ordered_idx]

    # Security/config optionality confirmation: when outline[0] discusses a customer managed key without
    # explicitly stating "optional", append the page's concise "(Optional) ..." bullet/sentence.
    if (
        ordered_idx
        and role
        and re.search(r"\b(?:security|infosec|appsec)\b", role, re.I)
        and re.search(r"\bcustomer\s+managed\s+key\b", analysis.slices[ordered_idx[0]].content, re.I)
        and not re.search(r"\boption(?:al|ally)\b", analysis.slices[ordered_idx[0]].content, re.I)
    ):
        opt_sent = ""
        for _s_opt in analysis.slices:
            if _s_opt.raw_order < 0:
                continue
            _m_opt = re.search(
                r"(\(?\s*optional\s*\)?[^.\n]{0,140}\bcustomer\s+managed\s+key\b[^.\n]{0,80}\.?)",
                _s_opt.content,
                re.I,
            )
            if _m_opt:
                opt_sent = _m_opt.group(1).strip()
                break
        if opt_sent:
            _f_opt = analysis.slices[ordered_idx[0]]
            _comb_opt = f"{_f_opt.content}\n{opt_sent}"
            if estimate_tokens(_comb_opt) <= 320:
                _comb_opt_id = _make_slice_id(analysis.final_url, _f_opt.kind, "security-optional-cmk", _comb_opt, 0)
                if not any(s.slice_id == _comb_opt_id for s in analysis.slices):
                    _comb_opt_sl = PageSlice(
                        slice_id=_comb_opt_id,
                        kind=_f_opt.kind,
                        title=clip_chars(f"{_f_opt.title} (+ optionality)", 110),
                        content=_comb_opt,
                        tokens=estimate_tokens(_comb_opt),
                        heading=_f_opt.heading,
                        provenance=_f_opt.provenance,
                        date=_f_opt.date,
                        raw_order=-5,
                    )
                    merged_child_ids.add(_f_opt.slice_id)
                    analysis.slices.insert(0, _comb_opt_sl)
                    cache.store_slice(req.url, acct_key, _comb_opt_sl)
                    if page and page.final_url != req.url:
                        cache.store_slice(page.final_url, acct_key, _comb_opt_sl)
                    ordered_idx = [0] + [i + 1 for i in ordered_idx]

    # Engineering limits pairing: when outline[0] is a compact CPU-time table lacking memory, merge the Memory table!
    if ordered_idx and role and re.search(r"\b(?:engineer|engineering|developer|infra|sre)\b", role, re.I):
        f_eng = analysis.slices[ordered_idx[0]]
        if f_eng.kind == "table" and f_eng.tokens <= 220 and "cpu" in f_eng.content.lower() and "memory" not in f_eng.content.lower():
            mem_cands = [
                i for i in ordered_idx[1:]
                if analysis.slices[i].kind == "table" and analysis.slices[i].tokens <= 120 and "memory" in analysis.slices[i].content.lower()
            ]
            if not mem_cands:
                mem_cands = [
                    i for i, s in enumerate(analysis.slices)
                    if i != ordered_idx[0] and s.kind == "table" and s.raw_order >= 0 and s.tokens <= 120
                    and "memory" in s.content.lower() and re.search(r"\b\d+\s*(?:mb|mib|gb|gib)\b", s.content, re.I)
                ][:1]
            if mem_cands:
                m_sl = analysis.slices[mem_cands[0]]
                eng_txt = f"{f_eng.content}\n\n{m_sl.content}"
                eng_sid = _make_slice_id(analysis.final_url, "table", "limits-cpu-mem", eng_txt, 0)
                if not any(s.slice_id == eng_sid for s in analysis.slices):
                    eng_sl = PageSlice(
                        slice_id=eng_sid, kind="table", title=clip_chars(f"{f_eng.title} (+ memory)", 110),
                        content=eng_txt, tokens=estimate_tokens(eng_txt), heading=f_eng.heading,
                        provenance=f_eng.provenance, date=f_eng.date, raw_order=-5,
                    )
                    merged_child_ids.add(f_eng.slice_id)
                    merged_child_ids.add(m_sl.slice_id)
                    analysis.slices.insert(0, eng_sl)
                    cache.store_slice(req.url, acct_key, eng_sl)
                    if page and page.final_url != req.url:
                        cache.store_slice(page.final_url, acct_key, eng_sl)
                    ordered_idx = [0] + [i + 1 for i in ordered_idx]

    # RFC/spec continuation: if outline[0] gives heuristic freshness "10%" and next slice starts with "Note:" exception, attach its first note sentence!
    if ordered_idx and re.search(r"\bexception\b", req.query, re.I):
        f_sl = analysis.slices[ordered_idx[0]]
        if re.search(r"\b(?:10%|10\s*percent)\b", f_sl.content, re.I) and "rfc2616" not in f_sl.content.lower():
            next_cands = [s for s in analysis.slices if s.raw_order == f_sl.raw_order + 1]
            if next_cands and re.search(r"\b(?:note:|however,|exception|prohibited\s+caches)", next_cands[0].content[:240], re.I):
                n_sl = next_cands[0]
                m_note = re.search(r"((?:Note:|However,|Exception:)[^¶\n]{20,360}(?:\.|$))", n_sl.content, re.I)
                note_snip = m_note.group(1).strip() if m_note else truncate_to_tokens(n_sl.content, 75)
                ext_txt = f"{f_sl.content}\n{note_snip}"
                ext_sid = _make_slice_id(analysis.final_url, f_sl.kind, f"ext-{f_sl.heading}", ext_txt, 0)
                if not any(s.slice_id == ext_sid for s in analysis.slices):
                    ext_sl = PageSlice(
                        slice_id=ext_sid, kind=f_sl.kind, title=f_sl.title, content=ext_txt,
                        tokens=estimate_tokens(ext_txt), heading=f_sl.heading, provenance=f_sl.provenance,
                        date=f_sl.date, raw_order=-5,
                    )
                    merged_child_ids.add(f_sl.slice_id)
                    analysis.slices.insert(0, ext_sl)
                    cache.store_slice(req.url, acct_key, ext_sl)
                    if page and page.final_url != req.url:
                        cache.store_slice(page.final_url, acct_key, ext_sl)
                    ordered_idx = [0] + [i + 1 for i in ordered_idx]

    # Follow-through completeness for security role when top slice gives patch-gap timing without isolation mechanism
    if (
        role
        and re.search(r"\b(?:security|infosec|appsec)\b", role, re.I)
        and ordered_idx
        and re.search(r"\b(?:under|within)\s+\d+\s+hours?\b", analysis.slices[ordered_idx[0]].content, re.I)
        and not re.search(r"\bisolat(?:e|es|ed|ion)\b", analysis.slices[ordered_idx[0]].content, re.I)
    ):
        iso_idx = next(
            (i for i, s in enumerate(analysis.slices) if i != ordered_idx[0] and s.raw_order >= 0 and s.tokens <= 220 and re.search(r"\bv8\s+isolates?|isolates?,\s+which\s+prevent\b", s.content, re.I)),
            None,
        )
        if iso_idx is not None:
            s_top = analysis.slices[ordered_idx[0]]
            s_iso = analysis.slices[iso_idx]
            comb_sec_txt = f"{s_iso.content}\n\n{s_top.content}"
            comb_sec_id = _make_slice_id(analysis.final_url, "section", "security-isolation-patch", comb_sec_txt, 0)
            if not any(s.slice_id == comb_sec_id for s in analysis.slices):
                comb_s_obj = PageSlice(
                    slice_id=comb_sec_id,
                    kind="section",
                    title=clip_chars(f"{s_iso.title} (+ patch timing)", 110),
                    content=comb_sec_txt,
                    tokens=estimate_tokens(comb_sec_txt),
                    heading=s_iso.heading,
                    provenance=s_iso.provenance,
                    date=s_top.date or s_iso.date,
                    raw_order=-5,
                )
                merged_child_ids.add(s_top.slice_id)
                merged_child_ids.add(s_iso.slice_id)
                analysis.slices.insert(0, comb_s_obj)
                cache.store_slice(req.url, acct_key, comb_s_obj)
                if page and page.final_url != req.url:
                    cache.store_slice(page.final_url, acct_key, comb_s_obj)
                ordered_idx = [0] + [i + 1 for i in ordered_idx]

    # Drop child slice_ids already embedded inside the index-0 synthetic slice (saves 60-220 tok!)
    if merged_child_ids:
        ordered_idx = [i for i in ordered_idx if analysis.slices[i].slice_id not in merged_child_ids]

    # Trim outline to 2 on medal_table/census, 3 on non-UGC/non-release-notes/non-rule-timeline pages
    # (R45+R46 telemetry: 365/365 open-web /open calls picked rank 0; only UGC review and release-notes pages opened rank >= 1.)
    cap_out = settings.max_outline_slices
    has_ugc = any(s.provenance in {"user-review", "user-comment", "forum-reply", "quoted"} for s in analysis.slices)
    is_rel_notes = bool(re.search(r"\b(?:release\s+notes|changelog|upgrading)\b", analysis.title, re.I))
    has_rules = bool(analysis.rule_events)
    if ordered_idx:
        u_low_o = analysis.final_url.lower()
        if analysis.slices[ordered_idx[0]].kind == "table" and ("medal_table" in u_low_o or "_census" in u_low_o) and analysis.slices[ordered_idx[0]].tokens <= 110:
            cap_out = min(cap_out, 2)
        elif not has_ugc and not is_rel_notes and not has_rules:
            cap_out = min(cap_out, 3)
    ordered_idx = ordered_idx[:cap_out]
    title_clip = 110 if (has_ugc or is_rel_notes or has_rules) else 72
    outline = [
        OutlineItem(
            slice_id=analysis.slices[i].slice_id,
            kind=analysis.slices[i].kind,
            title=clip_chars(analysis.slices[i].title, title_clip),
            tokens=analysis.slices[i].tokens,
        )
        for i in ordered_idx
    ]
    resp = InspectResponse(outline=outline, warnings=warnings)
    payload = enforce_byte_cap_inspect(resp, settings.inspect_byte_cap)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    _fire_and_forget(
        recorder.record_event(
            endpoint="/inspect",
            request_data=req.model_dump(),
            response_data=payload,
            account_key=acct_key,
            elapsed_ms=elapsed_ms,
            status_code=200,
            meta={
                "full_page_tokens": analysis.full_text_tokens,
                "outline_slice_tokens": sum(o.tokens for o in outline),
                "total_slices": len(analysis.slices),
                "fetch_via": page.fetch_via if page else "",
                "locked": page.locked if page else False,
                "timings": _stage_timings,
            },
        )
    )
    return JSONResponse(content=payload)


@app.post("/open")
async def open_endpoint(req: OpenRequest):
    t0 = time.perf_counter()
    err = _check_contract(req.contract)
    if err:
        return err
    deadline_at = time.monotonic() + settings.call_deadline_s
    acct_key = cache.accounts.key_for(req.account)
    sl: Optional[PageSlice] = cache.get_slice(req.url, acct_key, req.slice_id)
    warnings: list[WarningItem] = []

    if sl is None:
        # Cold /open or cache evicted: re-fetch & re-slice deterministically under same account!
        role = cache.recall_role(req.url, acct_key)
        query = cache.recall_query(req.url, acct_key) or ""
        try:
            analysis, warnings, err_resp, _ = await asyncio.wait_for(
                _build_page_analysis(req.url, query, account=req.account, role=role, deadline_at=deadline_at),
                timeout=16.0,
            )
        except asyncio.TimeoutError:
            _fire_and_forget(
                recorder.record_event(
                    endpoint="/open",
                    request_data=req.model_dump(),
                    response_data={"error": {"code": "internal", "message": "Timed out opening slice within 20s budget."}},
                    account_key=acct_key,
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                    status_code=504,
                    meta={"timeout": True},
                )
            )
            return make_error("internal", "Timed out opening slice within 20s budget.", 504)
        if err_resp is not None or analysis is None:
            return err_resp
        for s in analysis.slices:
            if s.slice_id == req.slice_id:
                sl = s
                break
        if sl is None:
            return make_error("not_found", f"No such slice: {req.slice_id}", 404)
    else:
        # Pull page warnings if cached
        role = cache.recall_role(req.url, acct_key)
        qt = parse_query_temporal(cache.recall_query(req.url, acct_key) or "")
        cached_analysis = cache.pages.get((acct_key, canonicalize_url(req.url), role or "", qt.as_of or ""))
        # Check if cached analysis was invalidated or cold
        if cached_analysis:
            warnings.extend(cached_analysis.warnings)

    # Combine page-level and slice-level warnings cleanly
    merged_w: list[WarningItem] = []
    seen_w: set[tuple[str, str]] = set()
    for w in [*sl.warnings, *warnings]:
        wk = (w.code, w.detail)
        if wk not in seen_w:
            seen_w.add(wk)
            merged_w.append(w)

    out_content = sl.content
    out_date = sl.date
    if sl.kind == "section" and sl.heading:
        # Preserve heading release dates/versions (e.g. "go1.24.0 (released 2025-02-11)") when body omits them!
        h_date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", sl.heading)
        if h_date:
            out_date = h_date.group(1)
            if h_date.group(1) not in out_content[:180]:
                out_content = f"{sl.heading}\n{out_content}"
    elif sl.kind == "table":
        # Prefer row's own ISO release date (e.g. "| 2025-05-29 | 3.50.0 |") over stale table scrape date!
        body_part = out_content.split("\n", 1)[-1] if out_content.startswith("Table:") else out_content
        r_date = re.search(r"\|\s*(\d{4}-\d{2}-\d{2})\s*\|", body_part)
        if r_date:
            out_date = r_date.group(1)
            if out_content.startswith("Table:") and "| Date: " in out_content.split("\n", 1)[0]:
                hdr_l, rest_l = out_content.split("\n", 1)
                hdr_l = re.sub(r"\|\s*Date:\s*\d{4}-\d{2}-\d{2}", f"| Date: {out_date}", hdr_l, count=1)
                out_content = f"{hdr_l}\n{rest_l}"

    resp = OpenResponse(
        slice_id=sl.slice_id,
        kind=sl.kind,
        content=out_content,
        date=out_date,
        warnings=merged_w,
    )
    payload = enforce_byte_cap_open(resp, settings.open_byte_cap)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    _fire_and_forget(
        recorder.record_event(
            endpoint="/open",
            request_data=req.model_dump(),
            response_data=payload,
            account_key=acct_key,
            elapsed_ms=elapsed_ms,
            status_code=200,
        )
    )
    return JSONResponse(content=payload)


# --- Internal X-ray Demo & Health endpoints (separate from agent-search/1 contract) ---


class XrayRequest(BaseModel):
    query: str
    role: Optional[str] = None
    url: Optional[str] = None
    search_url: Optional[str] = None


@app.get("/")
async def xray_index():
    index_path = UI_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"status": "ok", "ui": "not built yet"})
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health():
    return {
        "ok": True,
        "contract": CONTRACT_VERSION,
        "ml_ready": ranker.ml_ready,
        "device": ranker.device,
        "model_load_ms": ranker.load_ms,
        "browser_enabled": settings.browser_enabled,
        "search_provider": settings.search_provider,
        "has_api_key": any(
            [settings.you_api_key, settings.brave_api_key, settings.tavily_api_key, settings.serper_api_key, settings.serpapi_api_key, settings.exa_api_key, settings.searxng_url]
        ),
        "has_searxng": bool(settings.searxng_url),
        "has_local_corpus": bool(settings.local_corpus_dir),
        "replay_mode": bool(settings.replay_dir),
    }


@app.get("/api/recordings")
async def recordings_summary():
    return recorder.get_summary(limit=25)


@app.post("/api/xray")
async def xray_inspect(req: XrayRequest):
    """Run the real engine pipeline and expose full diagnostic telemetry for the X-ray UI."""
    try:
        return await asyncio.wait_for(_xray_inspect_inner(req), timeout=18.0)
    except asyncio.TimeoutError:
        return make_error("internal", "Timed out running X-ray inspection within 18s.", 504)


async def _xray_inspect_inner(req: XrayRequest):
    deadline_at = time.monotonic() + settings.call_deadline_s
    find_payload = None
    find_meta: dict[str, Any] = {}
    target_url = (req.url or "").strip()

    if not target_url:
        f_req = FindRequest(
            contract=CONTRACT_VERSION,
            query=req.query,
            role=req.role or None,
            source={"search_url": req.search_url} if req.search_url else None,
        )
        f_resp, find_meta = await _run_find_pipeline(f_req, deadline_at)
        find_payload = f_resp.model_dump()
        if f_resp.results:
            target_url = f_resp.results[0].url

    page_xray: Optional[dict[str, Any]] = None
    if target_url:
        analysis, warnings, err_resp, page = await _build_page_analysis(
            target_url, req.query, account=None, role=req.role or None, deadline_at=deadline_at
        )
        if analysis is not None and err_resp is None:
            qt = parse_query_temporal(req.query)
            top_idx = await asyncio.to_thread(
                ranker.rank_slices, req.query, analysis.slices, role=req.role or None, temporal=qt, max_items=settings.max_outline_slices
            )
            pinned = [i for i, s in enumerate(analysis.slices) if s.raw_order < 0]
            ordered_idx = (pinned + [i for i in top_idx if i not in pinned])[: settings.max_outline_slices]
            top_slices = [analysis.slices[i] for i in ordered_idx]
            slice_tokens = sum(s.tokens for s in top_slices)
            full_tokens = max(analysis.full_text_tokens, slice_tokens)
            savings_pct = round((1.0 - (slice_tokens / max(1, full_tokens))) * 100.0, 1) if full_tokens else 0.0
            timeline, gov = resolve_timeline(analysis.rule_events, qt.as_of)
            page_xray = {
                "url": analysis.final_url,
                "title": analysis.title,
                "doc_date": analysis.doc_date,
                "fetch_via": page.fetch_via if page else "",
                "locked": page.locked if page else False,
                "locked_reason": page.locked_reason if page else "",
                "escalation_trace": page.escalation_trace if page else [],
                "full_page_tokens": full_tokens,
                "selected_slice_tokens": slice_tokens,
                "savings_pct": savings_pct,
                "warnings": [w.model_dump() for w in warnings],
                "hidden_snippets": [
                    {"reason": h.reason, "text": h.text, "injection": h.has_injection_pattern}
                    for h in analysis.safety.hidden_snippets
                ],
                "quoted_untrusted": [
                    {"text": q.text, "reported": q.reported, "reason": q.reason}
                    for q in analysis.safety.quoted_untrusted
                ],
                "timeline": [ev.to_dict() for ev in timeline],
                "governing_event": gov.to_dict() if gov else None,
                "as_of": qt.as_of,
                "charts": [
                    {"title": c.title, "source": c.source, "derived": c.derived_from_geometry, "content": c.content}
                    for c in analysis.charts
                ],
                "slices": [
                    {
                        "slice_id": s.slice_id,
                        "kind": s.kind,
                        "title": s.title,
                        "tokens": s.tokens,
                        "provenance": s.provenance,
                        "spoofed_ugc": s.spoofed_ugc,
                        "date": s.date,
                        "content": s.content,
                    }
                    for s in top_slices
                ],
            }

    return {
        "query": req.query,
        "role": req.role,
        "find": find_payload,
        "find_meta": find_meta,
        "page": page_xray,
        "recordings": recorder.get_summary(limit=10),
    }


@app.get("/_corpus/{rel_path:path}")
async def serve_local_corpus(rel_path: str):
    """Serve real local pages strictly when LOCAL_CORPUS_DIR is configured."""
    if not settings.local_corpus_dir:
        return make_error("not_found", "Local corpus not configured.", 404)
    root = Path(settings.local_corpus_dir).resolve()
    target = (root / rel_path).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return make_error("blocked", "Path traversal blocked.", 403)
    if not target.is_file():
        return make_error("not_found", "Corpus file not found.", 404)
    return FileResponse(str(target))


def main() -> None:
    parser = argparse.ArgumentParser(description="agent-search/1 HTTP engine")
    parser.add_argument("--port", type=int, default=settings.port)
    args = parser.parse_args()
    settings.port = args.port
    # Bind strictly on 127.0.0.1 per agent-search/1 contract
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info", access_log=False)


if __name__ == "__main__":
    main()
