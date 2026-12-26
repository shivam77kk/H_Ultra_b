from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup

from engine.browser import warm_browser
from engine.cache import EngineCache, WatchStore, canonicalize_url
from engine.config import settings
from engine.constraints import rewrite_search_query
from engine.models import Account, WarningItem, make_warning
from engine.record import FlightRecorder

logger = logging.getLogger(__name__)
_provider_cooldown_until: dict[str, float] = {}
_tavily_key_cooldown_until: dict[str, float] = {}


def _active_tavily_keys() -> list[str]:
    configured = list(settings.tavily_api_keys) if settings.tavily_api_keys else []
    if settings.tavily_api_key and settings.tavily_api_key not in configured:
        configured.insert(0, settings.tavily_api_key)
    now = time.monotonic()
    return [k for k in configured if now >= _tavily_key_cooldown_until.get(k, 0.0)]

_LOGIN_TEXT_RE = re.compile(
    r"\b(?:sign\s+in\s+to\s+(?:view|read|continue|see)|log\s+in\s+to\s+(?:view|read|continue|see)|"
    r"please\s+log\s+in|members?\s+only|subscribers?\s+only|subscribe\s+to\s+(?:read|continue|unlock)|"
    r"create\s+(?:a\s+free\s+)?account\s+to\s+(?:view|read|continue)|authentication\s+required|"
    r"access\s+denied|you\s+must\s+be\s+logged\s+in)\b",
    re.I,
)
_REPLY_COUNT_RE = re.compile(
    r"\b(\d{1,4})\s+(?:replies|comments|answers|responses|posts)\b",
    re.I,
)
_API_URL_RE = re.compile(
    r"""(?:fetch|axios\.get|XMLHttpRequest[^;]*open\s*\(\s*['"]GET['"]\s*,)\s*\(\s*['"]([^'"]+)['"]""",
    re.I,
)
_NEXT_DATA_RE = re.compile(r'<script[^>]+id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S | re.I)
_WINDOW_STATE_RE = re.compile(
    r"window\.__[A-Z0-9_]+(?:STATE|DATA|PROPS|STORE)__\s*=\s*(\{.*?\})\s*;",
    re.S,
)
_CAPTCHA_RE = re.compile(
    r"\b(?:captcha|verify\s+you\s+are\s+human|unusual\s+traffic|anomaly\.js|cf-challenge|turnstile)\b",
    re.I,
)


@dataclass
class SearchHit:
    url: str
    title: str
    snippet: str = ""
    date: Optional[str] = None
    source: str = "search"


@dataclass
class FetchedPage:
    url: str
    final_url: str
    status_code: int
    content_type: str
    body_text: str
    fetch_via: str  # http | embedded-json | api-pagination | browser | browser-login | replay | local
    elapsed_ms: int
    locked: bool = False
    locked_reason: str = ""
    escalation_trace: list[str] = field(default_factory=list)
    extra_json: list[tuple[str, Any]] = field(default_factory=list)
    warnings: list[WarningItem] = field(default_factory=list)
    error: Optional[str] = None
    headers: dict[str, str] = field(default_factory=dict)
    raw_bytes: bytes = b""
    changed_diff: Optional[str] = None


def validate_url(url: str) -> tuple[bool, str]:
    """Validate URL scheme and block obvious SSRF/metadata targets."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return False, "Malformed URL"
    if parts.scheme.lower() not in {"http", "https"}:
        return False, f"Unsupported URL scheme: {parts.scheme}"
    host = (parts.hostname or "").lower()
    if not host:
        return False, "URL missing hostname"
    if host in {"169.254.169.254", "metadata.google.internal"}:
        return False, "Blocked metadata host"
    if not settings.allow_loopback_fetch and host in {"127.0.0.1", "localhost", "::1"}:
        return False, "Loopback fetch disabled"
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_multicast:
            return False, "Blocked IP range"
    except ValueError:
        pass
    return True, ""


def _visible_text_len(html: str) -> int:
    if not html:
        return 0
    s = re.sub(r"<(?:script|style|noscript)[^>]*>.*?</(?:script|style|noscript)>", " ", html, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return len(" ".join(s.split()))


def detect_locked_or_empty(status_code: int, html: str) -> tuple[bool, str]:
    """Detect HTTP 401/403, login/teaser walls, reply-count mismatches, and empty JS shells."""
    if status_code in {401, 403, 402}:
        return True, f"HTTP {status_code} access restricted"
    if not html or not html.strip():
        return True, "empty response body"
    # Don't apply HTML lock heuristics to pure JSON or XML registries (e.g. IANA http-status-codes.xml)
    head_strip = html.lstrip()
    if (head_strip.startswith(("{", "[")) and "<html" not in head_strip[:400].lower()) or (
        head_strip.startswith("<?xml") and "<html" not in head_strip[:400].lower() and status_code == 200
    ):
        return False, ""

    low = html.lower()
    vis_text = re.sub(r"<(?:script|style|noscript)[^>]*>.*?</(?:script|style|noscript)>", " ", html, flags=re.S | re.I)
    vis_text = " ".join(re.sub(r"<[^>]+>", " ", vis_text).split())
    vis_len = len(vis_text)
    has_pw_form = bool(re.search(r'<input[^>]+type=["\']password["\']', low))
    has_root_shell = bool(re.search(r'<div[^>]+id=["\'](?:root|app|__next|__nuxt)["\']', low))
    script_count = len(re.findall(r"<script\b", low))

    if re.search(r"\b(?:access\s+denied)\b", vis_text[:400], re.I) and vis_len < 600:
        return True, "access denied page"
    if "the request could not be satisfied" in vis_text[:600].lower() and ("403 error" in vis_text[:200].lower() or "cloudfront" in vis_text[:800].lower()):
        return True, "HTTP 403 WAF/CDN error page"
    if re.search(r'"challenge_type"\s*:|"challenge"\s*:\s*\{[^}]{0,120}"input"', low) and vis_len < 1200:
        return True, "anti-bot JS challenge page"
    if "performing security verification" in vis_text[:500].lower() or "just a moment..." in vis_text[:200].lower():
        return True, "anti-bot verification page"
    if "not available in your region" in vis_text[:500].lower() and vis_len < 500:
        return True, "geo-restricted page"
    if "security check" in vis_text[:300].lower() and vis_len < 500:
        return True, "anti-bot verification page"
    if has_pw_form and vis_len < 1200:
        return True, "login form detected"
    if _LOGIN_TEXT_RE.search(vis_text[:50_000]) and vis_len < 2200:
        return True, "login/paywall teaser wall detected"
    if has_root_shell and vis_len < 260 and script_count >= 1:
        return True, "empty JS application shell"
    if vis_len < 140 and script_count >= 2:
        return True, "minimal visible text with scripts"

    # Reply count with missing replies (classic forum HTTP 200 trap — only inspect visible text!)
    m_rc = _REPLY_COUNT_RE.search(vis_text[:80_000])
    if m_rc:
        stated = int(m_rc.group(1))
        # Guard against prose like "in 5 posts we will..." by requiring forum-like wording or low visible length
        if stated >= 3:
            rendered_nodes = len(
                re.findall(
                    r'class=["\'][^"\']*\b(?:reply|comment|post|post-body|thread-item|answer|message|message-body|entry)\b',
                    low,
                )
            )
            if rendered_nodes < max(1, min(3, stated // 2)) and vis_len < 8000:
                return True, f"stated {stated} replies but only {rendered_nodes} rendered"

    return False, ""


def _extract_embedded_json(html: str, url: str) -> list[tuple[str, Any]]:
    """Extract JSON embedded in __NEXT_DATA__, application/ld+json, and window.__STATE__ scripts."""
    found: list[tuple[str, Any]] = []
    for m in _NEXT_DATA_RE.finditer(html):
        try:
            obj = json.loads(m.group(1).strip())
            if obj:
                found.append((f"{url}#__NEXT_DATA__", obj))
        except json.JSONDecodeError:
            pass
    for m in re.finditer(r'<script[^>]+type=["\']application/(?:ld\+)?json["\'][^>]*>(.*?)</script>', html, re.S | re.I):
        raw = m.group(1).strip()
        if raw and len(raw) <= 1_500_000:
            try:
                obj = json.loads(raw)
                if obj:
                    found.append((f"{url}#json-script", obj))
            except json.JSONDecodeError:
                pass
    for m in _WINDOW_STATE_RE.finditer(html):
        try:
            obj = json.loads(m.group(1))
            if obj:
                found.append((f"{url}#window-state", obj))
        except json.JSONDecodeError:
            pass
    return found


def _json_has_substantial_content(payloads: list[tuple[str, Any]]) -> bool:
    for _, p in payloads:
        s = json.dumps(p, ensure_ascii=False)
        low = s.lower()
        has_content_key = any(
            k in low for k in ('"repl', '"comment', '"body"', '"text"', '"content"', '"message"', '"answer', '"articlebody"', '"items"', '"posts"')
        )
        if has_content_key and len(s) >= 80:
            return True
        if len(s) >= 250 and any(k in low for k in ("repl", "comment", "body", "text", "content", "message", "answer", "articlebody")):
            return True
    return False


def _discover_api_endpoints(html: str, base_url: str) -> list[str]:
    """Find same-origin JSON data / reply / pagination endpoints declared in HTML or inline JS."""
    candidates: list[str] = []
    soup = BeautifulSoup(html[:300_000], "lxml")
    base_host = (urlsplit(base_url).hostname or "").lower()

    def _add(u: str) -> None:
        if not u or u.startswith(("#", "javascript:", "data:")):
            return
        abs_u = urljoin(base_url, u.strip())
        if abs_u.startswith(("http://", "https://")) and (urlsplit(abs_u).hostname or "").lower() == base_host:
            if abs_u not in candidates and abs_u != base_url:
                candidates.append(abs_u)

    for link in soup.find_all("link", href=True):
        if "json" in str(link.get("type") or "").lower():
            _add(str(link["href"]))
    for el in soup.find_all(True):
        for attr in ("data-api", "data-endpoint", "data-replies-url", "data-comments-url", "data-src", "data-url", "data-json"):
            val = el.get(attr)
            if isinstance(val, str) and (val.startswith("/") or "api" in val.lower() or "json" in val.lower() or "repl" in val.lower() or "comment" in val.lower()):
                _add(val)
    for m in _API_URL_RE.finditer(html[:200_000]):
        _add(m.group(1))
    # Pagination links
    for a in soup.find_all("a", href=True):
        rel = " ".join(a.get("rel") or []).lower() if isinstance(a.get("rel"), list) else str(a.get("rel") or "").lower()
        txt = a.get_text(" ", strip=True).lower()
        if "next" in rel or txt in {"next", "next page", "more replies", "load more"}:
            _add(str(a["href"]))
    return candidates[:8]


class Fetcher:
    """Async HTTP + JSON + pagination + warm Playwright fetcher with replay support."""

    def __init__(self, cache: EngineCache, recorder: FlightRecorder, watch_store: Optional[WatchStore] = None) -> None:
        self.cache = cache
        self.recorder = recorder
        self.watch_store = watch_store if watch_store is not None else WatchStore(None if settings.replay_dir else settings.watch_state_path)
        self._client: Optional[httpx.AsyncClient] = None
        self._replay_map: dict[tuple[str, str], dict[str, Any]] = {}
        self._replay_url_map: dict[str, dict[str, Any]] = {}
        if settings.replay_dir:
            self.load_replay_dir(Path(settings.replay_dir))

    def load_replay_dir(self, replay_dir: Path) -> int:
        self._replay_map.clear()
        self._replay_url_map.clear()
        pages_dir = replay_dir / "pages"
        if not pages_dir.exists():
            return 0
        count = 0
        for pf in sorted(pages_dir.glob("*.json")):
            try:
                rec = json.loads(pf.read_text(encoding="utf-8"))
                c_url = canonicalize_url(rec.get("canonical_url") or rec.get("url", ""))
                slot = rec.get("account_slot", "anon")
                self._replay_map[(slot, c_url)] = rec
                self._replay_url_map.setdefault(c_url, rec)
                count += 1
            except (OSError, json.JSONDecodeError):
                continue
        return count

    async def start(self) -> None:
        if self._client is None:
            import ssl
            # Use Homebrew OpenSSL CA bundle on macOS when present (full TLS verification, zero verify=False!)
            # so sites with incomplete intermediate chains (e.g. law.cornell.edu) validate cleanly.
            ca_opt = Path("/opt/homebrew/etc/openssl@3/cert.pem")
            verify_ctx: Any = ssl.create_default_context(cafile=str(ca_opt)) if ca_opt.exists() else True
            self._client = httpx.AsyncClient(
                verify=verify_ctx,
                follow_redirects=True,
                max_redirects=settings.max_redirects,
                timeout=httpx.Timeout(settings.fetch_timeout_s, connect=6.0),
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
                headers={"User-Agent": settings.http_user_agent, "Accept-Language": "en-US,en;q=0.9"},
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _http_get(
        self,
        url: str,
        *,
        account: Optional[Account] = None,
        timeout_s: Optional[float] = None,
        accept: str = "text/html,application/xhtml+xml,application/json,application/pdf;q=0.9,*/*;q=0.8",
    ) -> tuple[int, str, str, str, dict[str, str], bytes]:
        if self._client is None:
            await self.start()
        assert self._client is not None
        headers = {"Accept": accept, "User-Agent": settings.http_user_agent}
        if account and account.cookie.strip():
            headers["Cookie"] = account.cookie.strip()

        eff_timeout = min(timeout_s or settings.fetch_timeout_s, settings.call_deadline_s)
        wall_end = time.monotonic() + eff_timeout
        host_low = (urlsplit(url).hostname or "").lower()
        if "sec.gov" in host_low:
            # Serialized per-host pacing so concurrent 10-K requests avoid SEC automated 403 rate limits
            sec_lock = getattr(self, "_sec_lock", None)
            if sec_lock is None:
                sec_lock = asyncio.Lock()
                self._sec_lock = sec_lock
            async with sec_lock:
                last_sec = getattr(self, "_sec_last_req_ts", 0.0)
                wait_sec = max(0.0, 0.45 - (time.monotonic() - last_sec))
                if wait_sec > 0:
                    await asyncio.sleep(wait_sec)
                self._sec_last_req_ts = time.monotonic()
        async with self._client.stream("GET", url, headers=headers, timeout=eff_timeout) as resp:
            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.aiter_bytes(chunk_size=65_536):
                if time.monotonic() >= wall_end:
                    raise httpx.ReadTimeout("Streaming download exceeded wall-clock budget")
                chunks.append(chunk)
                total += len(chunk)
                if total >= settings.max_fetch_bytes:
                    break
            raw = b"".join(chunks)
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            ctype = hdrs.get("content-type", "")
            is_pdf = "application/pdf" in ctype.lower() or raw[:5] == b"%PDF-" or str(resp.url).lower().split("?")[0].endswith(".pdf")
            if is_pdf:
                return resp.status_code, str(resp.url), ctype or "application/pdf", "", hdrs, raw
            enc = resp.encoding or "utf-8"
            try:
                text = raw.decode(enc, errors="replace")
            except LookupError:
                text = raw.decode("utf-8", errors="replace")
            return resp.status_code, str(resp.url), ctype, text, hdrs, b""

    async def _follow_api_pagination(
        self,
        endpoint: str,
        *,
        account: Optional[Account],
        deadline_at: float,
    ) -> list[tuple[str, Any]]:
        collected: list[tuple[str, Any]] = []
        cur_url: Optional[str] = endpoint
        pages = 0
        seen: set[str] = set()
        while cur_url and pages < settings.max_pagination_pages and time.monotonic() < deadline_at - 1.5:
            if cur_url in seen:
                break
            seen.add(cur_url)
            try:
                status, final_u, ctype, text, _, _ = await self._http_get(
                    cur_url, account=account, timeout_s=min(5.0, max(1.0, deadline_at - time.monotonic())), accept="application/json,text/html,*/*"
                )
            except Exception:  # noqa: BLE001
                break
            if status != 200 or not text.strip():
                break
            pages += 1
            if "json" in ctype.lower() or text.lstrip().startswith(("{", "[")):
                try:
                    data = json.loads(text)
                    collected.append((final_u, data))
                    next_u = None
                    if isinstance(data, dict):
                        nxt = data.get("next") or data.get("next_url") or data.get("nextPage")
                        if isinstance(nxt, str) and nxt.strip():
                            next_u = urljoin(final_u, nxt.strip())
                        elif data.get("has_more") is True or (
                            isinstance(data.get("total_pages"), int) and pages < data["total_pages"]
                        ):
                            parts = urlsplit(final_u)
                            q = dict(parse_qsl(parts.query))
                            q["page"] = str(int(q.get("page", "1")) + 1)
                            next_u = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(q), ""))
                    cur_url = next_u
                except json.JSONDecodeError:
                    break
            else:
                # HTML pagination page — keep if it looks like replies/content
                collected.append((final_u, {"html_page_text": re.sub(r"<[^>]+>", " ", text)[:4000]}))
                m_nxt = re.search(r'<a[^>]+rel=["\']next["\'][^>]+href=["\']([^"\']+)', text, re.I)
                cur_url = urljoin(final_u, m_nxt.group(1)) if m_nxt else None
        return collected

    async def fetch(
        self,
        url: str,
        *,
        account: Optional[Account] = None,
        deadline_at: Optional[float] = None,
        force_browser: bool = False,
    ) -> FetchedPage:
        """Fetch URL with caching, singleflight, and locked-page escalation ladder."""
        ok, err = validate_url(url)
        if not ok:
            return FetchedPage(
                url=url, final_url=url, status_code=0, content_type="", body_text="",
                fetch_via="blocked", elapsed_ms=0, error=err,
            )

        acct_key = self.cache.accounts.key_for(account)
        c_url = canonicalize_url(url)
        cache_key = (acct_key, c_url)

        # Offline replay mode (zero network calls!)
        if settings.replay_dir:
            rec = self._replay_map.get((acct_key, c_url)) or self._replay_url_map.get(c_url)
            if rec is not None:
                return FetchedPage(
                    url=url,
                    final_url=rec.get("final_url", url),
                    status_code=int(rec.get("status_code", 200)),
                    content_type=(rec.get("headers") or {}).get("content-type", "text/html"),
                    body_text=rec.get("body_text", ""),
                    fetch_via="replay",
                    elapsed_ms=0,
                    headers=rec.get("headers") or {},
                    escalation_trace=["replay"],
                )

        if not force_browser:
            cached = self.cache.fetches.get(cache_key)
            if cached is not None:
                return cached

        eff_deadline = deadline_at or (time.monotonic() + settings.call_deadline_s)

        async def _do_fetch() -> FetchedPage:
            t0 = time.perf_counter()
            trace: list[str] = []
            warnings: list[WarningItem] = []
            extra_json: list[tuple[str, Any]] = []
            status = 0
            final_url = url
            ctype = ""
            body = ""
            hdrs: dict[str, str] = {}
            via = "http"

            # Step 1: plain async HTTP GET (with caller cookie if supplied)
            # Fast-fail already-known blocked/anti-bot hosts for anonymous requests (saves 6-12s Playwright stall!)
            req_host = (urlsplit(url).hostname or "").lower()
            if (
                not force_browser
                and not (account and account.has_credentials())
                and "sites.hack.produck.dev" not in req_host
                and self.cache.blocked_hosts.get(req_host)
            ):
                pg_blk = FetchedPage(
                    url=url, final_url=url, status_code=403, content_type="text/html", body_text="",
                    fetch_via="blocked-cache", elapsed_ms=0, locked=True,
                    locked_reason="HTTP 403 access restricted (cached host block)",
                    escalation_trace=["blocked-cache"],
                    warnings=[make_warning("login_required", "Origin host previously returned HTTP 403/anti-bot block; skipped slow retry.")],
                )
                return pg_blk

            raw_bytes = b""
            if not force_browser:
                trace.append("http")
                try:
                    rem = max(1.5, eff_deadline - time.monotonic())
                    is_pdf_url = bool(re.search(r"\.pdf(?:\?|$)", url.lower()))
                    is_edgar = "/archives/edgar/data/" in url.lower()
                    http_to = min(10.0 if (is_edgar or is_pdf_url) else 7.0, rem)
                    last_exc: Optional[Exception] = None
                    max_attempts = 2 if is_pdf_url else 1
                    for _att in range(max_attempts):
                        rem_att = max(1.5, eff_deadline - time.monotonic())
                        if _att > 0 and rem_att < 3.5:
                            break
                        try:
                            status, final_url, ctype, body, hdrs, raw_bytes = await self._http_get(
                                url, account=account, timeout_s=min(http_to, rem_att)
                            )
                            last_exc = None
                            break
                        except (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError) as exc_att:
                            last_exc = exc_att
                            continue
                    if last_exc is not None:
                        raise last_exc
                    if account and account.cookie.strip():
                        trace.append("account-cookie")
                except httpx.TimeoutException:
                    return FetchedPage(
                        url=url, final_url=url, status_code=0, content_type="", body_text="",
                        fetch_via="http", elapsed_ms=int((time.perf_counter() - t0) * 1000),
                        error="timeout", escalation_trace=trace,
                        warnings=[make_warning("partial", "Upstream fetch timed out before completing.")],
                    )
                except Exception as exc:  # noqa: BLE001
                    return FetchedPage(
                        url=url, final_url=url, status_code=0, content_type="", body_text="",
                        fetch_via="http", elapsed_ms=int((time.perf_counter() - t0) * 1000),
                        error=f"{type(exc).__name__}", escalation_trace=trace,
                    )

            # Fast return for binary PDF documents (handled by PyMuPDF in engine/slice.py)
            if raw_bytes:
                trace.append("pdf")
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                pg_pdf = FetchedPage(
                    url=url, final_url=final_url, status_code=status,
                    content_type=ctype or "application/pdf", body_text="",
                    fetch_via="http-pdf", elapsed_ms=elapsed_ms,
                    escalation_trace=trace, headers=hdrs, raw_bytes=raw_bytes,
                )
                if status and status < 500:
                    self.cache.fetches.set(cache_key, pg_pdf)
                return pg_pdf

            # Follow HTML meta-refresh or tiny JS location redirects (up to 2 hops, SSRF-checked)
            redirects_followed = 0
            while status == 200 and body and redirects_followed < 2 and time.monotonic() < eff_deadline - 2.0 and not force_browser:
                redir_target: Optional[str] = None
                m_meta = re.search(
                    r'<meta[^>]+http-equiv=["\']?refresh["\']?[^>]+content=["\']?\s*\d*\s*;\s*url=([^"\'\s>]+)',
                    body[:12_000],
                    re.I,
                )
                if m_meta:
                    redir_target = m_meta.group(1).strip()
                elif len(body) < 1500:
                    m_js = re.search(
                        r'(?:window\.)?location(?:\.href)?\s*(?:=|\.replace\()\s*["\']([^"\']+)["\']',
                        body,
                        re.I,
                    )
                    if m_js:
                        redir_target = m_js.group(1).strip()
                if not redir_target:
                    break
                next_u = urljoin(final_url, redir_target)
                ok_r, _ = validate_url(next_u)
                if not ok_r or canonicalize_url(next_u) == canonicalize_url(final_url):
                    break
                try:
                    rem_r = max(1.5, min(6.0, eff_deadline - time.monotonic()))
                    status, final_url, ctype, body, hdrs, raw_bytes = await self._http_get(
                        next_u, account=account, timeout_s=rem_r
                    )
                    redirects_followed += 1
                    trace.append(f"meta-refresh({redirects_followed})")
                    if raw_bytes:
                        trace.append("pdf")
                        pg_pdf = FetchedPage(
                            url=url, final_url=final_url, status_code=status,
                            content_type=ctype or "application/pdf", body_text="",
                            fetch_via="http-pdf", elapsed_ms=int((time.perf_counter() - t0) * 1000),
                            escalation_trace=trace, headers=hdrs, raw_bytes=raw_bytes,
                        )
                        if status and status < 500:
                            self.cache.fetches.set(cache_key, pg_pdf)
                        return pg_pdf
                except Exception:  # noqa: BLE001
                    break

            locked, locked_reason = (True, "force_browser") if force_browser else detect_locked_or_empty(status, body)

            # Step 2: Embedded JSON extraction when locked/shell/missing replies
            if locked and body and not force_browser:
                embedded = _extract_embedded_json(body, final_url)
                if embedded:
                    trace.append(f"embedded-json({len(embedded)})")
                    extra_json.extend(embedded)
                    if _json_has_substantial_content(embedded):
                        via = "embedded-json"
                        locked = False
                        locked_reason = ""

            # Step 3: Linked data endpoints & pagination
            if locked and body and time.monotonic() < eff_deadline - 2.0 and not force_browser:
                endpoints = _discover_api_endpoints(body, final_url)
                if endpoints:
                    trace.append(f"linked-endpoints({len(endpoints)})")
                    for ep in endpoints[:3]:
                        if time.monotonic() >= eff_deadline - 1.5:
                            break
                        got = await self._follow_api_pagination(ep, account=account, deadline_at=eff_deadline)
                        if got:
                            extra_json.extend(got)
                            if _json_has_substantial_content(got):
                                via = "api-pagination"
                                locked = False
                                locked_reason = ""
                                break

            # Step 4: Warm headless Chromium render (+ XHR JSON sniff + optional login_url auth)
            # Skip slow browser wait on obvious static login wall when caller supplied NO credentials!
            static_login_wall = ("login/paywall teaser wall" in locked_reason or "login form" in locked_reason) and not (account and account.has_credentials())
            need_browser = (locked or force_browser) and not static_login_wall and settings.browser_enabled and time.monotonic() < eff_deadline - 2.5
            if need_browser:
                rem_ms = int(max(2000, min(settings.browser_timeout_ms, (eff_deadline - time.monotonic() - 1.0) * 1000)))
                try_login = bool(account and account.login_url.strip() and account.username.strip() and account.password)
                trace.append("browser+login" if try_login else "browser")
                br = await warm_browser.render_page(
                    url, account=account, timeout_ms=rem_ms, try_login=try_login, click_expand=("reply" in locked_reason or "replies" in locked_reason)
                )
                if br.xhr_json:
                    extra_json.extend(br.xhr_json)
                    trace.append(f"xhr-json({len(br.xhr_json)})")
                if br.html and not br.error:
                    b_locked, b_reason = detect_locked_or_empty(br.status_code, br.html)
                    # Accept browser result if it recovered more visible content or unlocked page
                    if not b_locked or _visible_text_len(br.html) > _visible_text_len(body) + 120 or _json_has_substantial_content(br.xhr_json):
                        body = br.html
                        final_url = br.final_url
                        status = br.status_code or status
                        ctype = "text/html"
                        via = "browser-login" if br.used_login else "browser"
                        locked = b_locked and not _json_has_substantial_content(br.xhr_json)
                        locked_reason = b_reason if locked else ""

            # Step 5: Honest locked warning (never say "no answer exists"!)
            if locked:
                trace.append("still-locked")
                if not (account and account.has_credentials()) and (
                    status in {402, 403} or "performing security verification" in body[:5000].lower() or _CAPTCHA_RE.search(body[:5000])
                ):
                    b_host = (urlsplit(final_url or url).hostname or "").lower()
                    if b_host:
                        self.cache.blocked_hosts.set(b_host, True)
                warnings.append(
                    make_warning(
                        "login_required",
                        f"Page is locked ({locked_reason}); content could not be fully read. Do not assume no answer exists.",
                    )
                )

            # Blocker #8: report if this previously watched URL changed
            changed_diff: Optional[str] = None
            if status == 200 and body and not locked and not settings.replay_dir:
                changed_diff = self.watch_store.check_and_update(
                    final_url,
                    acct_key,
                    etag=hdrs.get("etag", ""),
                    last_modified=hdrs.get("last-modified", ""),
                    body_text=body,
                )
                if changed_diff:
                    warnings.append(make_warning("other", changed_diff))

            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            page = FetchedPage(
                url=url,
                final_url=final_url,
                status_code=status,
                content_type=ctype,
                body_text=body,
                fetch_via=via,
                elapsed_ms=elapsed_ms,
                locked=locked,
                locked_reason=locked_reason,
                escalation_trace=trace,
                extra_json=extra_json,
                warnings=warnings,
                headers=hdrs,
                raw_bytes=raw_bytes,
                changed_diff=changed_diff,
            )
            if status and status < 500:
                self.cache.fetches.set(cache_key, page)
            await self.recorder.record_page(
                url=url,
                final_url=final_url,
                account_key=acct_key,
                status_code=status,
                method="GET",
                headers=hdrs,
                body_text=body,
                fetch_via=via,
                elapsed_ms=elapsed_ms,
                extra={"locked": locked, "locked_reason": locked_reason, "trace": trace, "xhr_count": len(extra_json)},
            )
            return page

        return await self.cache.singleflight(("fetch", cache_key, force_browser), _do_fetch)

    async def search_source_url(
        self,
        search_url: str,
        query: str,
        *,
        account: Optional[Account] = None,
        deadline_at: Optional[float] = None,
    ) -> tuple[list[SearchHit], list[WarningItem]]:
        """Query a benchmark-supplied source.search_url generally (HTML or JSON, GET ?q= or form discovery)."""
        ok, err = validate_url(search_url)
        if not ok:
            return [], [make_warning("other", f"Invalid source.search_url: {err}")]

        parts = urlsplit(search_url)
        base_q = dict(parse_qsl(parts.query))
        if "q" not in base_q and "query" not in base_q and "search" not in base_q:
            # Default standard ?q= parameter
            q_params = {**base_q, "q": query}
        elif "q" in base_q:
            q_params = {**base_q, "q": query}
        elif "query" in base_q:
            q_params = {**base_q, "query": query}
        else:
            q_params = {**base_q, "search": query}

        target = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(q_params), ""))
        # Offline replay mode for source.search_url: return recorded candidates without network
        if settings.replay_dir:
            c_target = canonicalize_url(target)
            rec = self._replay_url_map.get(c_target) or self._replay_url_map.get(canonicalize_url(search_url))
            if rec is not None and rec.get("body_text"):
                parsed = _parse_generic_search_response(rec["body_text"], rec.get("final_url", search_url), (rec.get("headers") or {}).get("content-type", ""))
                if parsed:
                    return parsed, []
            hits = [
                SearchHit(url=r.get("final_url") or r.get("url", ""), title=r.get("url", ""), source="replay")
                for r in self._replay_url_map.values()
                if (r.get("final_url") or r.get("url", "")).startswith(("http://", "https://"))
            ]
            return hits, []

        page = await self.fetch(target, account=account, deadline_at=deadline_at)
        warnings = list(page.warnings)
        if page.error:
            return [], warnings + [make_warning("not_found", f"source.search_url failed: {page.error}")]

        hits = _parse_generic_search_response(page.body_text, page.final_url, page.content_type)

        # If GET ?q= returned a bare search form or no hits, inspect <form> input name and retry once
        if not hits and "<form" in page.body_text.lower() and (not deadline_at or time.monotonic() < deadline_at - 2.0):
            soup = BeautifulSoup(page.body_text[:100_000], "lxml")
            for form in soup.find_all("form"):
                inp = form.find("input", attrs={"type": lambda t: not t or str(t).lower() in {"search", "text"}})
                if inp and inp.get("name"):
                    fname = str(inp["name"])
                    if fname not in q_params:
                        action = urljoin(page.final_url, str(form.get("action") or ""))
                        ap = urlsplit(action)
                        retry_url = urlunsplit((ap.scheme, ap.netloc, ap.path, urlencode({fname: query}), ""))
                        p2 = await self.fetch(retry_url, account=account, deadline_at=deadline_at)
                        hits = _parse_generic_search_response(p2.body_text, p2.final_url, p2.content_type)
                        if hits:
                            break

        # If still empty and page looks like an index of links (e.g., seeded site homepage), include same-origin content links
        if not hits and page.body_text:
            hits = _parse_index_links(page.body_text, page.final_url, query)

        return hits, warnings

    async def extract_public_url(self, url: str, deadline_at: float) -> Optional[str]:
        """Sanctioned Tavily /extract fallback for anonymous public 400/403 URLs (never auth/benchmark sites)."""
        if "sites.hack.produck.dev" in url.lower():
            return None
        t_keys = _active_tavily_keys()
        if not t_keys:
            return None
        cached = self.cache.public_extracts.get(canonicalize_url(url))
        if cached:
            return cached
        for idx, t_key in enumerate(t_keys):
            rem = max(0.0, min(6.5, deadline_at - time.monotonic() - 1.5))
            if rem <= 1.5:
                return None
            try:
                r = await self._client.post(
                    "https://api.tavily.com/extract",
                    json={"api_key": t_key, "urls": [url]},
                    timeout=rem,
                )
                if r.status_code in {402, 429, 432}:
                    _tavily_key_cooldown_until[t_key] = time.monotonic() + (3600.0 if r.status_code == 432 else 600.0)
                    logger.warning("Tavily /extract key[%d] HTTP %s; rotating", idx, r.status_code)
                    continue
                if r.status_code != 200:
                    return None
                data = r.json()
                for item in data.get("results") or []:
                    rc = item.get("raw_content") or ""
                    if isinstance(rc, str) and len(rc.strip()) >= 80:
                        rc = rc[:600_000]
                        self.cache.public_extracts.set(canonicalize_url(url), rc)
                        return rc
                return None
            except Exception:  # noqa: BLE001
                if idx + 1 >= len(t_keys):
                    return None
        return None

    async def search_open_web(
        self,
        query: str,
        *,
        max_results: int = 8,
        deadline_at: Optional[float] = None,
    ) -> tuple[list[SearchHit], list[WarningItem], str]:
        """Search open web using configured backend in .env (zero fake results). Returns (hits, warnings, backend_name)."""
        if settings.replay_dir:
            # Strictly offline: build candidate pool from recorded pages in replay session
            hits = [
                SearchHit(
                    url=rec.get("final_url") or rec.get("url", ""),
                    title=rec.get("url", ""),
                    snippet="",
                    source="replay",
                )
                for rec in self._replay_url_map.values()
                if (rec.get("final_url") or rec.get("url", "")).startswith(("http://", "https://"))
            ]
            return hits[:max_results], [], "replay"

        provider = settings.search_provider
        rem = max(2.0, (deadline_at - time.monotonic()) if deadline_at else 10.0)
        warnings: list[WarningItem] = []

        # Local corpus folder (real local HTML/MD/TXT files configured by user)
        if provider in {"local"} or (provider == "auto" and settings.local_corpus_dir and not any([settings.you_api_key, settings.brave_api_key, settings.tavily_api_key, settings.serper_api_key, settings.serpapi_api_key, settings.exa_api_key])):
            hits = _search_local_corpus(Path(settings.local_corpus_dir), query, max_results)
            return hits, warnings, "local_corpus"

        if self._client is None:
            await self.start()
        assert self._client is not None

        # Rewrite verbose prompt instructions into crisp keywords for external search APIs
        api_query = rewrite_search_query(query)
        search_ck = (provider, api_query.lower(), max_results)
        cached_s = self.cache.searches.get(search_ck)
        if cached_s is not None:
            return cached_s

        tried_in_fusion: set[str] = set()
        # Parallel fusion: query Serper (Google) + SerpAPI + You.com + Tavily concurrently when 2+ configured
        if provider == "auto" and settings.search_fusion and sum(bool(k) for k in (settings.serper_api_key, settings.serpapi_api_key, settings.you_api_key, settings.tavily_api_key)) >= 2:
            coros: list[tuple[str, Any]] = []

            async def _call_serper() -> list[SearchHit]:
                r = await self._client.post(
                    "https://google.serper.dev/search",
                    json={"q": api_query, "num": max_results},
                    headers={"X-API-KEY": settings.serper_api_key, "Content-Type": "application/json"},
                    timeout=min(5.5, rem),
                )
                r.raise_for_status()
                data = r.json()
                return [
                    SearchHit(
                        url=h["link"],
                        title=h.get("title") or h["link"],
                        snippet=h.get("snippet", ""),
                        date=h.get("date", "")[:10] if isinstance(h.get("date"), str) and re.match(r"^\d{4}-\d{2}-\d{2}", h["date"]) else None,
                        source="serper",
                    )
                    for h in (data.get("organic") or [])[:max_results]
                    if h.get("link")
                ]

            async def _call_serpapi() -> list[SearchHit]:
                r = await self._client.get(
                    "https://serpapi.com/search.json",
                    params={"q": api_query, "api_key": settings.serpapi_api_key, "num": max_results},
                    timeout=min(5.5, rem),
                )
                r.raise_for_status()
                data = r.json()
                return [
                    SearchHit(
                        url=h["link"],
                        title=h.get("title") or h["link"],
                        snippet=h.get("snippet", ""),
                        date=h.get("date", "")[:10] if isinstance(h.get("date"), str) and re.match(r"^\d{4}-\d{2}-\d{2}", h["date"]) else None,
                        source="serpapi",
                    )
                    for h in (data.get("organic_results") or [])[:max_results]
                    if h.get("link")
                ]

            async def _call_you() -> list[SearchHit]:
                r = await self._client.get(
                    "https://api.ydc-index.io/search",
                    params={"query": api_query},
                    headers={"X-API-Key": settings.you_api_key},
                    timeout=min(5.5, rem),
                )
                r.raise_for_status()
                data = r.json()
                return [
                    SearchHit(
                        url=h["url"],
                        title=h.get("title") or h["url"],
                        snippet=" ".join(h.get("snippets") or []) or h.get("description", ""),
                        date=h.get("page_age", "")[:10] if h.get("page_age") else None,
                        source="you",
                    )
                    for h in (data.get("hits") or [])[:max_results]
                    if h.get("url")
                ]

            async def _call_tavily() -> list[SearchHit]:
                t_keys = _active_tavily_keys()
                if not t_keys:
                    return []
                last_err: Optional[Exception] = None
                for idx, t_key in enumerate(t_keys):
                    try:
                        r = await self._client.post(
                            "https://api.tavily.com/search",
                            json={
                                "api_key": t_key,
                                "query": api_query,
                                "max_results": max_results,
                                "include_raw_content": True,
                            },
                            timeout=min(5.5, rem),
                        )
                        if r.status_code in {402, 429, 432}:
                            _tavily_key_cooldown_until[t_key] = time.monotonic() + (3600.0 if r.status_code == 432 else 600.0)
                            logger.warning("Search backend 'tavily' key[%d] HTTP %s; rotating", idx, r.status_code)
                            last_err = httpx.HTTPStatusError("rate limited", request=r.request, response=r)
                            continue
                        r.raise_for_status()
                        data = r.json()
                        hits_out: list[SearchHit] = []
                        for h in (data.get("results") or [])[:max_results]:
                            u = h.get("url")
                            if not u:
                                continue
                            rc = h.get("raw_content") or ""
                            if isinstance(rc, str) and len(rc.strip()) >= 80 and "sites.hack.produck.dev" not in u.lower():
                                self.cache.public_extracts.set(canonicalize_url(u), rc[:30_000])
                            hits_out.append(
                                SearchHit(
                                    url=u,
                                    title=h.get("title") or u,
                                    snippet=h.get("content", ""),
                                    date=h.get("published_date", "")[:10] if h.get("published_date") else None,
                                    source="tavily",
                                )
                            )
                        return hits_out
                    except Exception as exc:  # noqa: BLE001
                        last_err = exc
                        if idx + 1 >= len(t_keys):
                            raise
                if last_err is not None:
                    raise last_err
                return []

            if settings.serper_api_key and time.monotonic() >= _provider_cooldown_until.get("serper", 0.0):
                coros.append(("serper", _call_serper()))
                tried_in_fusion.add("serper")
            if settings.serpapi_api_key and time.monotonic() >= _provider_cooldown_until.get("serpapi", 0.0):
                coros.append(("serpapi", _call_serpapi()))
                tried_in_fusion.add("serpapi")
            if settings.you_api_key and time.monotonic() >= _provider_cooldown_until.get("you", 0.0):
                coros.append(("you", _call_you()))
                tried_in_fusion.add("you")
            if _active_tavily_keys():
                coros.append(("tavily", _call_tavily()))
                tried_in_fusion.add("tavily")

            results_all = await asyncio.gather(*(c for _, c in coros), return_exceptions=True)
            pools: list[tuple[str, list[SearchHit]]] = []
            for (name, _), res in zip(coros, results_all):
                if isinstance(res, list) and res:
                    pools.append((name, res))
                elif isinstance(res, Exception):
                    if isinstance(res, httpx.HTTPStatusError) and res.response.status_code in {400, 402, 429, 432}:
                        _provider_cooldown_until[name] = time.monotonic() + (3600.0 if res.response.status_code in {400, 402, 432} else 600.0)
                        logger.warning("Search backend '%s' HTTP %s; cooling down", name, res.response.status_code)
                    warnings.append(make_warning("other", f"Search backend '{name}' unavailable: {type(res).__name__}"))

            if pools:
                merged: list[SearchHit] = []
                seen_u: set[str] = set()
                cap = max(max_results, 16)
                max_len = max(len(p) for _, p in pools)
                for idx in range(max_len):
                    for _, pool in pools:
                        if idx < len(pool):
                            cu = canonicalize_url(pool[idx].url)
                            if cu and cu not in seen_u:
                                seen_u.add(cu)
                                merged.append(pool[idx])
                                if len(merged) >= cap:
                                    break
                    if len(merged) >= cap:
                        break
                backend = "+".join(n for n, _ in pools)
                self.cache.searches.set(search_ck, (merged, warnings, backend), ttl_s=120.0)
                return merged, warnings, backend

        # Track HTTP 402/429/432 cooldown on ALL providers inside fallback loop too (so serpapi stops stalling!)
        order = [provider] if provider != "auto" else ["you", "brave", "tavily", "serper", "serpapi", "exa", "searxng", "ddg"]
        for p in order:
            if p in tried_in_fusion or time.monotonic() < _provider_cooldown_until.get(p, 0.0):
                continue
            try:
                if p == "you" and settings.you_api_key:
                    r = await self._client.get(
                        "https://api.ydc-index.io/search",
                        params={"query": api_query},
                        headers={"X-API-Key": settings.you_api_key},
                        timeout=min(8.0, rem),
                    )
                    r.raise_for_status()
                    data = r.json()
                    hits = [
                        SearchHit(
                            url=h["url"],
                            title=h.get("title") or h["url"],
                            snippet=" ".join(h.get("snippets") or []) or h.get("description", ""),
                            date=h.get("page_age", "")[:10] if h.get("page_age") else None,
                            source="you",
                        )
                        for h in (data.get("hits") or [])[:max_results]
                        if h.get("url")
                    ]
                    if hits:
                        return hits, warnings, "you"
                elif p == "brave" and settings.brave_api_key:
                    r = await self._client.get(
                        "https://api.search.brave.com/res/v1/web/search",
                        params={"q": api_query, "count": min(20, max_results)},
                        headers={"X-Subscription-Token": settings.brave_api_key, "Accept": "application/json"},
                        timeout=min(8.0, rem),
                    )
                    r.raise_for_status()
                    data = r.json()
                    hits = [
                        SearchHit(
                            url=h["url"],
                            title=h.get("title") or h["url"],
                            snippet=h.get("description", ""),
                            date=h.get("age")[:10] if isinstance(h.get("age"), str) and re.match(r"^\d{4}-\d{2}-\d{2}", h["age"]) else None,
                            source="brave",
                        )
                        for h in ((data.get("web") or {}).get("results") or [])[:max_results]
                        if h.get("url")
                    ]
                    if hits:
                        return hits, warnings, "brave"
                elif p == "tavily" and settings.tavily_api_key:
                    r = await self._client.post(
                        "https://api.tavily.com/search",
                        json={"api_key": settings.tavily_api_key, "query": api_query, "max_results": max_results},
                        timeout=min(8.0, rem),
                    )
                    r.raise_for_status()
                    data = r.json()
                    hits = [
                        SearchHit(
                            url=h["url"],
                            title=h.get("title") or h["url"],
                            snippet=h.get("content", ""),
                            date=h.get("published_date", "")[:10] if h.get("published_date") else None,
                            source="tavily",
                        )
                        for h in (data.get("results") or [])[:max_results]
                        if h.get("url")
                    ]
                    if hits:
                        return hits, warnings, "tavily"
                elif p == "serper" and settings.serper_api_key:
                    r = await self._client.post(
                        "https://google.serper.dev/search",
                        json={"q": api_query, "num": max_results},
                        headers={"X-API-KEY": settings.serper_api_key},
                        timeout=min(8.0, rem),
                    )
                    r.raise_for_status()
                    data = r.json()
                    hits = [
                        SearchHit(
                            url=h["link"],
                            title=h.get("title") or h["link"],
                            snippet=h.get("snippet", ""),
                            date=h.get("date", "")[:10] if isinstance(h.get("date"), str) and re.match(r"^\d{4}-\d{2}-\d{2}", h["date"]) else None,
                            source="serper",
                        )
                        for h in (data.get("organic") or [])[:max_results]
                        if h.get("link")
                    ]
                    if hits:
                        return hits, warnings, "serper"
                elif p == "serpapi" and settings.serpapi_api_key:
                    r = await self._client.get(
                        "https://serpapi.com/search.json",
                        params={"q": api_query, "api_key": settings.serpapi_api_key, "num": max_results},
                        timeout=min(8.0, rem),
                    )
                    r.raise_for_status()
                    data = r.json()
                    hits = [
                        SearchHit(
                            url=h["link"],
                            title=h.get("title") or h["link"],
                            snippet=h.get("snippet", ""),
                            date=h.get("date", "")[:10] if isinstance(h.get("date"), str) and re.match(r"^\d{4}-\d{2}-\d{2}", h["date"]) else None,
                            source="serpapi",
                        )
                        for h in (data.get("organic_results") or [])[:max_results]
                        if h.get("link")
                    ]
                    if hits:
                        return hits, warnings, "serpapi"
                elif p == "exa" and settings.exa_api_key:
                    r = await self._client.post(
                        "https://api.exa.ai/search",
                        json={"query": api_query, "numResults": max_results},
                        headers={"x-api-key": settings.exa_api_key},
                        timeout=min(8.0, rem),
                    )
                    r.raise_for_status()
                    data = r.json()
                    hits = [
                        SearchHit(
                            url=h["url"],
                            title=h.get("title") or h["url"],
                            snippet=h.get("text", "")[:300],
                            date=h.get("publishedDate", "")[:10] if h.get("publishedDate") else None,
                            source="exa",
                        )
                        for h in (data.get("results") or [])[:max_results]
                        if h.get("url")
                    ]
                    if hits:
                        return hits, warnings, "exa"
                elif p == "searxng" and settings.searxng_url:
                    sx = settings.searxng_url.rstrip("/") + "/search"
                    r = await self._client.get(
                        sx,
                        params={"q": api_query, "format": "json"},
                        timeout=min(8.0, rem),
                    )
                    r.raise_for_status()
                    data = r.json()
                    hits = [
                        SearchHit(
                            url=h["url"],
                            title=h.get("title") or h["url"],
                            snippet=h.get("content", "")[:400],
                            date=str(h.get("publishedDate") or "")[:10] if h.get("publishedDate") else None,
                            source="searxng",
                        )
                        for h in (data.get("results") or [])[:max_results]
                        if h.get("url")
                    ]
                    if hits:
                        return hits, warnings, "searxng"
                elif p == "ddg":
                    hits, blocked = await self._search_ddg_html(query, max_results=max_results, timeout_s=min(7.0, rem))
                    if blocked:
                        warnings.append(
                            make_warning("other", "Public web search fallback returned anti-bot challenge; configure a search API key in .env.")
                        )
                    elif hits:
                        return hits, warnings, "ddg"
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in {402, 429, 432}:
                    _provider_cooldown_until[p] = time.monotonic() + 600.0
                    logger.warning("Search backend '%s' HTTP %s; cooling down 600s", p, exc.response.status_code)
                warnings.append(make_warning("other", f"Search backend '{p}' unavailable: {type(exc).__name__}"))

        return [], warnings, "none"

    async def _search_ddg_html(self, query: str, *, max_results: int = 8, timeout_s: float = 7.0) -> tuple[list[SearchHit], bool]:
        """Try public DuckDuckGo HTML endpoint strictly once; never bypass CAPTCHA/challenges."""
        assert self._client is not None
        resp = await self._client.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={
                "User-Agent": settings.http_user_agent,
                "Content-Type": "application/x-www-form-urlencoded",
            },
            timeout=timeout_s,
        )
        body = resp.text
        if resp.status_code != 200 or _CAPTCHA_RE.search(body[:10_000]):
            return [], True
        soup = BeautifulSoup(body, "lxml")
        hits: list[SearchHit] = []
        for res in soup.select(".result, .web-result"):
            a = res.select_one("a.result__a, h2 a")
            if not a or not a.get("href"):
                continue
            href = str(a["href"])
            # Unwrap DDG redirect parameter if present
            if "uddg=" in href:
                q_map = dict(parse_qsl(urlsplit(href).query))
                if q_map.get("uddg"):
                    href = q_map["uddg"]
            if not href.startswith(("http://", "https://")):
                continue
            snip_el = res.select_one(".result__snippet")
            hits.append(
                SearchHit(
                    url=href,
                    title=" ".join(a.get_text(" ", strip=True).split()),
                    snippet=" ".join(snip_el.get_text(" ", strip=True).split()) if snip_el else "",
                    source="ddg",
                )
            )
            if len(hits) >= max_results:
                break
        return hits, False


def _parse_generic_search_response(body: str, base_url: str, content_type: str) -> list[SearchHit]:
    """Parse search results from arbitrary JSON or HTML search endpoint."""
    hits: list[SearchHit] = []
    if not body:
        return hits

    # 1. JSON search API format
    if "json" in content_type.lower() or body.lstrip().startswith(("{", "[")):
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            data = None
        if data is not None:
            items: list[dict[str, Any]] = []
            if isinstance(data, list):
                items = [x for x in data if isinstance(x, dict)]
            elif isinstance(data, dict):
                for key in ("results", "hits", "items", "documents", "pages", "data", "matches", "entries"):
                    val = data.get(key)
                    if isinstance(val, list) and val and isinstance(val[0], dict):
                        items = val
                        break
            for item in items[:20]:
                u = item.get("url") or item.get("href") or item.get("link") or item.get("path")
                if not isinstance(u, str) or not u.strip():
                    continue
                abs_u = urljoin(base_url, u.strip())
                if not abs_u.startswith(("http://", "https://")):
                    continue
                title = str(item.get("title") or item.get("name") or item.get("heading") or abs_u).strip()
                snippet = str(item.get("snippet") or item.get("summary") or item.get("excerpt") or item.get("description") or item.get("text") or "").strip()
                d_raw = item.get("date") or item.get("published_at") or item.get("updated_at")
                d = str(d_raw)[:10] if isinstance(d_raw, str) and re.match(r"^\d{4}-\d{2}-\d{2}", d_raw) else None
                hits.append(SearchHit(url=abs_u, title=title[:180], snippet=snippet[:400], date=d, source="source_url_json"))
            if hits:
                return hits

    # 2. HTML search result list
    soup = BeautifulSoup(body[:600_000], "lxml")
    seen: set[str] = set()
    # Prefer structured result items inside main/article/ol/ul/result divs
    containers = soup.select("main article, main .result, .search-result, .result-item, article, main li, ol li, ul li, .card")
    if not containers:
        containers = soup.select("main a[href], body a[href]")
    for node in containers:
        a = node if node.name == "a" else node.find("a", href=True)
        if not a or not a.get("href"):
            continue
        href = str(a["href"]).strip()
        if href.startswith(("#", "javascript:", "mailto:")):
            continue
        abs_u = urljoin(base_url, href)
        if not abs_u.startswith(("http://", "https://")) or abs_u in seen:
            continue
        # Skip pure search/nav self-links
        if abs_u == base_url:
            continue
        title = " ".join(a.get_text(" ", strip=True).split())
        if len(title) < 2:
            continue
        ctx = " ".join(node.get_text(" ", strip=True).split()) if node.name != "a" else ""
        if ctx.startswith(title):
            ctx = ctx[len(title) :].strip(" -–:|")
        d_m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", ctx)
        seen.add(abs_u)
        hits.append(SearchHit(url=abs_u, title=title[:180], snippet=ctx[:400], date=d_m.group(1) if d_m else None, source="source_url_html"))
        if len(hits) >= 20:
            break
    return hits


def _parse_index_links(body: str, base_url: str, query: str) -> list[SearchHit]:
    """Fallback when search_url returns a generic HTML page listing links."""
    soup = BeautifulSoup(body[:400_000], "lxml")
    base_host = (urlsplit(base_url).hostname or "").lower()
    seen: set[str] = set()
    hits: list[SearchHit] = []
    q_words = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
    for a in soup.find_all("a", href=True):
        abs_u = urljoin(base_url, str(a["href"]).strip())
        if not abs_u.startswith(("http://", "https://")) or abs_u in seen:
            continue
        if (urlsplit(abs_u).hostname or "").lower() != base_host:
            continue
        title = " ".join(a.get_text(" ", strip=True).split())
        if len(title) < 3:
            continue
        parent = a.parent
        snip = " ".join(parent.get_text(" ", strip=True).split())[:300] if parent else ""
        if q_words and not (q_words & set(re.findall(r"[a-z0-9]{3,}", f"{title} {snip}".lower()))):
            continue
        seen.add(abs_u)
        hits.append(SearchHit(url=abs_u, title=title[:180], snippet=snip, source="index_link"))
        if len(hits) >= 15:
            break
    return hits


def _search_local_corpus(corpus_dir: Path, query: str, max_results: int) -> list[SearchHit]:
    """Index real local HTML/MD/TXT files served by our own 127.0.0.1 /_corpus route."""
    if not corpus_dir or not corpus_dir.exists():
        return []
    q_terms = re.findall(r"[a-z0-9]+", query.lower())
    scored: list[tuple[int, Path, str, str]] = []
    for f in sorted(corpus_dir.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in {".html", ".htm", ".md", ".txt"}:
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="replace")[:200_000]
        except OSError:
            continue
        plain = re.sub(r"<[^>]+>", " ", text).lower()
        score = sum(plain.count(t) for t in q_terms) if q_terms else 1
        if score <= 0:
            continue
        m_t = re.search(r"<title[^>]*>(.*?)</title>", text, re.S | re.I)
        title = " ".join(m_t.group(1).split()) if m_t else f.stem
        rel = f.relative_to(corpus_dir).as_posix()
        scored.append((score, f, title, f"http://127.0.0.1:{settings.port}/_corpus/{rel}"))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [SearchHit(url=u, title=t, snippet="", source="local_corpus") for _, _, t, u in scored[:max_results]]
