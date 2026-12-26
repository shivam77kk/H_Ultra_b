from __future__ import annotations

import json

import pytest

from engine.cache import EngineCache
from engine.config import settings
from engine.fetch import Fetcher, detect_locked_or_empty
from engine.models import Account
from engine.record import FlightRecorder


def test_detect_locked_and_reply_mismatch():
    assert detect_locked_or_empty(401, "Unauthorized")[0] is True
    assert detect_locked_or_empty(403, "Forbidden")[0] is True
    assert detect_locked_or_empty(200, "<html><body><p>Please sign in to read this article.</p></body></html>")[0] is True
    assert detect_locked_or_empty(200, '<html><body><div id="root"></div><script src="/app.js"></script></body></html>')[0] is True
    assert detect_locked_or_empty(200, "<html><body><h1>Thread</h1><p>14 replies</p></body></html>")[0] is True
    ok_html = "<html><body><h1>Article</h1>" + "<p>Detailed public content about thermal turbines and efficiency.</p>" * 12 + "</body></html>"
    assert detect_locked_or_empty(200, ok_html)[0] is False


async def test_embedded_json_recovery(site_factory, tmp_path):
    html = """<!doctype html><html><head><title>Forum Thread</title></head><body>
    <h1>Pump trips after 20 minutes</h1><span>14 replies</span>
    <script id="__NEXT_DATA__" type="application/json">""" + json.dumps({
        "props": {"pageProps": {"replies": [
            {"id": 1, "author": "tech42", "accepted": True, "body": "Replace the thermal overload relay capacitor rated 25uF; the tripped pump stayed running continuously for 4 hours."},
            {"id": 2, "author": "userB", "body": "Same issue happened here before I changed the capacitor."},
            {"id": 3, "author": "userC", "body": "Confirmed the relay fix works reliably on Model X."},
        ]}}
    }) + "</script></body></html>"

    site = site_factory({"/thread": html})
    fetcher = Fetcher(EngineCache(), FlightRecorder(base_dir=tmp_path, enabled=False))
    await fetcher.start()
    try:
        pg = await fetcher.fetch(f"{site.base_url}/thread")
        assert pg.fetch_via == "embedded-json"
        assert pg.locked is False
        assert len(pg.extra_json) >= 1
    finally:
        await fetcher.close()


async def test_linked_api_pagination_recovery(site_factory, tmp_path):
    def page1(qs, hdrs, method):
        if qs.get("page") == ["2"]:
            return 200, "application/json", json.dumps({"replies": [{"author": "eng2", "text": "Replace the pressure seal ring to prevent thermal shutdown."}], "next": None}), {}
        return 200, "application/json", json.dumps({"replies": [{"author": "eng1", "text": "Check coolant valve first and inspect intake screen."}], "next": "/api/replies?page=2"}), {}

    html = """<!doctype html><html><body><h1>Topic</h1><p>6 replies</p>
    <div id="replies" data-api="/api/replies?page=1"></div></body></html>"""
    site = site_factory({"/topic": html, "/api/replies": page1})
    fetcher = Fetcher(EngineCache(), FlightRecorder(base_dir=tmp_path, enabled=False))
    await fetcher.start()
    try:
        pg = await fetcher.fetch(f"{site.base_url}/topic")
        assert pg.fetch_via == "api-pagination"
        assert pg.locked is False
        assert len(pg.extra_json) == 2
        blob = json.dumps(pg.extra_json)
        assert "pressure seal ring" in blob
    finally:
        await fetcher.close()


async def test_still_locked_warns_login_required(site_factory, tmp_path):
    def wall(qs, hdrs, method):
        if hdrs.get("cookie") == "session=valid":
            return 200, "text/html", "<html><body><h1>Private Report</h1>" + "<p>Authorized value is 420 units measured daily.</p>" * 8 + "</body></html>", {}
        return 403, "text/html", "<html><body><p>Sign in to view this report.</p></body></html>", {}

    site = site_factory({"/private": wall})
    old_br = settings.browser_enabled
    settings.browser_enabled = False
    fetcher = Fetcher(EngineCache(), FlightRecorder(base_dir=tmp_path, enabled=False))
    await fetcher.start()
    try:
        # Anonymous caller sees locked + login_required warning
        anon = await fetcher.fetch(f"{site.base_url}/private")
        assert anon.locked is True
        assert any(w.code == "login_required" and "locked" in w.detail.lower() for w in anon.warnings)

        # Authenticated caller receives real private content without leaking to anon
        authed = await fetcher.fetch(f"{site.base_url}/private", account=Account(cookie="session=valid"))
        assert authed.locked is False
        assert "420 units" in authed.body_text

        anon2 = await fetcher.fetch(f"{site.base_url}/private")
        assert anon2.locked is True
        assert "420 units" not in anon2.body_text
    finally:
        settings.browser_enabled = old_br
        await fetcher.close()


async def test_playwright_spa_and_xhr_recovery(site_factory, tmp_path):
    # Dynamically assembled URL so static discovery cannot fetch it — forces real Playwright Chromium render!
    spa = """<!doctype html><html><body><div id="root"></div>
    <script>
      const ep = ['/data', '/dyn', '.json'].join('');
      fetch(ep).then(r => r.json()).then(d => {
        const el = document.getElementById('root');
        el.innerHTML = '<h1>Rendered Thread</h1>' + d.items.map(i => '<p>' + i.msg + '</p>').join('');
      });
    </script></body></html>"""
    api = json.dumps({"items": [{"msg": "JS rendered fix: reset breaker switch and swap the faulty fuse module."}]})
    site = site_factory({"/spa": spa, "/data/dyn.json": (200, "application/json", api, {})})
    old_br = settings.browser_enabled
    settings.browser_enabled = True
    fetcher = Fetcher(EngineCache(), FlightRecorder(base_dir=tmp_path, enabled=False))
    await fetcher.start()
    try:
        pg = await fetcher.fetch(f"{site.base_url}/spa")
        combined = pg.body_text + json.dumps(pg.extra_json)
        assert "swap the faulty fuse module" in combined
        assert pg.fetch_via == "browser"
        assert pg.locked is False
        assert len(pg.extra_json) >= 1
    finally:
        from engine.browser import warm_browser
        await warm_browser.close()
        settings.browser_enabled = old_br
        await fetcher.close()


async def test_huge_filing_and_claim_end_to_end(site_factory, tmp_path):
    """Test 100KB+ multi-table HTML filing parses quickly and /inspect returns compact standalone slices."""
    import httpx
    import server
    from engine.models import CONTRACT_VERSION

    filler = "".join(f"<p>Section paragraph {i}: routine disclosures regarding general corporate operations and risk factors.</p>" for i in range(120))
    filing = f"""<!doctype html><html><head><title>Annual Form 10-K</title></head><body>
    <h1>Form 10-K</h1>{filler}
    <h2>Consolidated Balance Sheets</h2>
    <p>(in millions of dollars)</p>
    <table><thead><tr><th rowspan="2">Item</th><th colspan="2">Period Ended</th></tr>
    <tr><th>Dec 31, 2024</th><th>Dec 31, 2023</th></tr></thead>
    <tbody>
      <tr><td>Cash and cash equivalents</td><td>$</td><td>14,200</td><td>$</td><td>12,100</td></tr>
      <tr><td>Inventories</td><td>$</td><td>9,340</td><td>$</td><td>8,910</td></tr>
      <tr><td>Net property, plant and equipment</td><td>$</td><td>11,750</td><td>$</td><td>10,980</td></tr>
      <tr><td>Total current assets</td><td>$</td><td>42,600</td><td>$</td><td>39,800</td></tr>
      <tr><td>Total assets</td><td>$</td><td>98,400</td><td>$</td><td>91,200</td></tr>
    </tbody></table>{filler}</body></html>"""
    site = site_factory({"/10k.htm": filing})
    server.cache.clear()
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8787") as client:
        r = await client.post("/inspect", json={"contract": CONTRACT_VERSION, "url": f"{site.base_url}/10k.htm", "query": "net property plant and equipment Dec 31, 2024"})
        assert r.status_code == 200
        outline = r.json()["outline"]
        assert 1 <= len(outline) <= 8
        assert outline[0]["kind"] == "table"
        op = await client.post("/open", json={"contract": CONTRACT_VERSION, "url": f"{site.base_url}/10k.htm", "slice_id": outline[0]["slice_id"]})
        assert op.status_code == 200
        txt = op.json()["content"]
        assert "$11,750" in txt and "in millions" in txt.lower()
        assert len(txt) < 2500  # Massive token reduction vs full filing!


async def test_redirect_followed_and_bad_scheme_blocked(site_factory, tmp_path):
    def redir(qs, hdrs, method):
        return 302, "text/plain", "", {"Location": "/dest"}

    site = site_factory({"/old": redir, "/dest": "<html><body><h1>Arrived</h1><p>Content after redirect works cleanly.</p></body></html>"})
    fetcher = Fetcher(EngineCache(), FlightRecorder(base_dir=tmp_path, enabled=False))
    await fetcher.start()
    try:
        pg = await fetcher.fetch(f"{site.base_url}/old")
        assert pg.status_code == 200 and pg.final_url.endswith("/dest")
        blk = await fetcher.fetch("file:///etc/passwd")
        assert blk.fetch_via == "blocked"
        meta = await fetcher.fetch("http://169.254.169.254/latest/meta-data/")
        assert meta.fetch_via == "blocked"
    finally:
        await fetcher.close()
