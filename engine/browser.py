from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlsplit

from engine.config import settings
from engine.models import Account

logger = logging.getLogger(__name__)


@dataclass
class BrowserFetchResult:
    final_url: str
    status_code: int
    html: str
    xhr_json: list[tuple[str, object]] = field(default_factory=list)
    used_login: bool = False
    error: Optional[str] = None


class WarmBrowser:
    """One warm async Playwright Chromium instance with account-isolated contexts."""

    def __init__(self) -> None:
        self._playwright = None
        self._browser = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._start_lock: Optional[asyncio.Lock] = None
        self._sem: Optional[asyncio.Semaphore] = None

    def _sync_loop_primitives(self) -> asyncio.AbstractEventLoop:
        cur = asyncio.get_running_loop()
        if self._loop is not cur:
            # Event loop changed (e.g. across test runs): discard stale handles cleanly
            self._browser = None
            self._playwright = None
            self._loop = cur
            self._start_lock = asyncio.Lock()
            self._sem = asyncio.Semaphore(settings.browser_max_concurrent)
        return cur

    async def _ensure_browser(self) -> None:
        self._sync_loop_primitives()
        if self._browser is not None and self._browser.is_connected():
            return
        assert self._start_lock is not None
        async with self._start_lock:
            if self._browser is not None and self._browser.is_connected():
                return
            from playwright.async_api import async_playwright

            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(
                headless=True,
                args=[
                    "--disable-dev-shm-usage",
                    "--no-sandbox",
                    "--disable-gpu-sandbox",
                    "--disable-background-networking",
                ],
            )

    async def warmup(self) -> None:
        if not settings.browser_enabled:
            return
        try:
            await self._ensure_browser()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Playwright warmup skipped: %s", type(exc).__name__)

    async def close(self) -> None:
        if self._loop is not None and self._loop is not asyncio.get_running_loop():
            self._browser = None
            self._playwright = None
            return
        if self._start_lock is None:
            return
        async with self._start_lock:
            if self._browser is not None:
                try:
                    await self._browser.close()
                except Exception:  # noqa: BLE001
                    pass
                self._browser = None
            if self._playwright is not None:
                try:
                    await self._playwright.stop()
                except Exception:  # noqa: BLE001
                    pass
                self._playwright = None

    async def render_page(
        self,
        url: str,
        *,
        account: Optional[Account] = None,
        timeout_ms: Optional[int] = None,
        try_login: bool = False,
        click_expand: bool = True,
    ) -> BrowserFetchResult:
        if not settings.browser_enabled:
            return BrowserFetchResult(final_url=url, status_code=0, html="", error="browser_disabled")

        self._sync_loop_primitives()
        assert self._sem is not None
        eff_timeout = min(timeout_ms or settings.browser_timeout_ms, 10_000)
        async with self._sem:
            try:
                await self._ensure_browser()
            except Exception as exc:  # noqa: BLE001
                return BrowserFetchResult(final_url=url, status_code=0, html="", error=f"browser_launch:{type(exc).__name__}")

            assert self._browser is not None
            extra_headers: dict[str, str] = {"User-Agent": settings.http_user_agent}
            context = await self._browser.new_context(
                user_agent=settings.http_user_agent,
                java_script_enabled=True,
                ignore_https_errors=False,
                viewport={"width": 1280, "height": 900},
            )
            page = None
            xhr_json: list[tuple[str, object]] = []
            used_login = False

            try:
                # Attach caller cookie scoped strictly to target URL origin
                if account and account.cookie.strip():
                    parts = urlsplit(url)
                    cookies = []
                    for chunk in account.cookie.split(";"):
                        if "=" in chunk:
                            name, val = chunk.split("=", 1)
                            name = name.strip()
                            if name:
                                cookies.append(
                                    {
                                        "name": name,
                                        "value": val.strip(),
                                        "domain": parts.hostname or "",
                                        "path": "/",
                                    }
                                )
                    if cookies:
                        await context.add_cookies(cookies)

                page = await context.new_page()
                page.set_default_timeout(eff_timeout)

                # Block heavy non-essential binary assets and trackers while keeping CSS/JS/XHR intact
                async def _route(route):  # type: ignore[no-untyped-def]
                    req_u = route.request.url.lower()
                    if route.request.resource_type in {"image", "media", "font"} or any(
                        t in req_u for t in ("google-analytics.com", "googletagmanager.com", "doubleclick.net", "hotjar.com", "segment.io", "mixpanel.com")
                    ):
                        await route.abort()
                    else:
                        await route.continue_()

                await page.route("**/*", _route)

                async def _on_response(resp):  # type: ignore[no-untyped-def]
                    try:
                        ctype = (resp.headers.get("content-type") or "").lower()
                        if resp.status == 200 and ("json" in ctype) and len(xhr_json) < 12:
                            body = await resp.body()
                            if 2 < len(body) <= 1_500_000:
                                parsed = json.loads(body.decode("utf-8", errors="ignore"))
                                xhr_json.append((resp.url, parsed))
                    except Exception:  # noqa: BLE001
                        pass

                page.on("response", _on_response)

                # Optional form login strictly on same origin / supplied login_url
                if try_login and account and account.login_url.strip() and account.username.strip() and account.password:
                    target_host = (urlsplit(url).hostname or "").lower()
                    login_host = (urlsplit(account.login_url).hostname or "").lower()
                    if login_host and login_host == target_host:
                        await page.goto(account.login_url, wait_until="domcontentloaded", timeout=eff_timeout)
                        user_sel = 'input[type="email"], input[name*="user" i], input[name*="email" i], input[type="text"]'
                        pwd_sel = 'input[type="password"]'
                        if await page.locator(pwd_sel).count() > 0:
                            if await page.locator(user_sel).count() > 0:
                                await page.locator(user_sel).first.fill(account.username)
                            await page.locator(pwd_sel).first.fill(account.password)
                            submit = page.locator('button[type="submit"], input[type="submit"]')
                            if await submit.count() > 0:
                                await submit.first.click()
                            else:
                                await page.locator(pwd_sel).first.press("Enter")
                            await page.wait_for_load_state("networkidle", timeout=min(4000, eff_timeout))
                            used_login = True

                response = await page.goto(url, wait_until="domcontentloaded", timeout=eff_timeout)
                status = response.status if response else 200
                # Fast DOM settle (450ms) replaces slow 4s networkidle stalls!
                await page.wait_for_timeout(450)

                # Optionally click "load more" / "show replies" buttons once to expose collapsed threads
                if click_expand:
                    try:
                        btns = page.locator(
                            'button:has-text("Load more"), button:has-text("Show replies"), '
                            'button:has-text("View all replies"), button:has-text("More replies"), '
                            'button:has-text("Show more")'
                        )
                        if await btns.count() > 0 and await btns.first.is_visible():
                            await btns.first.click(timeout=1500)
                            await page.wait_for_timeout(500)
                    except Exception:  # noqa: BLE001
                        pass

                html = await page.content()
                # Also extract read-only Chart.js / Highcharts / ECharts window instances if present
                try:
                    chart_data = await page.evaluate(
                        """() => {
                            const out = [];
                            if (window.Chart && window.Chart.instances) {
                                for (const inst of Object.values(window.Chart.instances)) {
                                    if (inst && inst.data) out.push({lib: 'chartjs', data: inst.data, title: inst.options?.plugins?.title?.text || ''});
                                }
                            }
                            if (window.Highcharts && Array.isArray(window.Highcharts.charts)) {
                                for (const c of window.Highcharts.charts) {
                                    if (c && c.series) out.push({
                                        lib: 'highcharts',
                                        title: c.title?.textStr || '',
                                        categories: c.xAxis?.[0]?.categories || [],
                                        series: c.series.map(s => ({name: s.name, data: (s.data || []).map(p => ({x: p.category ?? p.x, y: p.y}))}))
                                    });
                                }
                            }
                            return out.slice(0, 8);
                        }"""
                    )
                    if chart_data:
                        xhr_json.append((f"{page.url}#__chart_instances__", chart_data))
                except Exception:  # noqa: BLE001
                    pass

                return BrowserFetchResult(
                    final_url=page.url,
                    status_code=status,
                    html=html,
                    xhr_json=xhr_json,
                    used_login=used_login,
                )
            except Exception as exc:  # noqa: BLE001
                return BrowserFetchResult(final_url=url, status_code=0, html="", xhr_json=xhr_json, error=type(exc).__name__)
            finally:
                if page is not None:
                    try:
                        await page.close()
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    await context.close()
                except Exception:  # noqa: BLE001
                    pass


warm_browser = WarmBrowser()
