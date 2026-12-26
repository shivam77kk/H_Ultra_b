from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from engine.cache import canonicalize_url
from engine.config import settings
from engine.tokens import estimate_json_tokens

_SENSITIVE_KEYS = frozenset(
    {
        "account",
        "password",
        "passwd",
        "cookie",
        "cookies",
        "set-cookie",
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api_key",
        "apikey",
        "token",
        "access_token",
        "refresh_token",
        "secret",
        "login_url",
        "resume",
        "email",
        "pass_private_key",
    }
)
_SECRET_ENV_RE = re.compile(r"(API_KEY|TOKEN|SECRET|PASS_PRIVATE_KEY|RESUME|^EMAIL$)", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{8,}", re.IGNORECASE)
_COOKIE_HDR_KEYS = frozenset({"cookie", "set-cookie", "authorization", "proxy-authorization", "x-api-key"})


def _collect_env_secrets() -> list[str]:
    vals: list[str] = []
    for k, v in os.environ.items():
        if v and len(v) >= 8 and _SECRET_ENV_RE.search(k):
            vals.append(v)
    return vals


def redact_value(obj: Any, secrets: Optional[list[str]] = None) -> Any:
    """Recursively strip credentials, account fields, API keys, and bearer tokens."""
    if secrets is None:
        secrets = _collect_env_secrets()
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl == "account":
                out["account_present"] = v is not None
                continue
            if kl in _SENSITIVE_KEYS:
                out[k] = "[REDACTED]"
            else:
                out[k] = redact_value(v, secrets)
        return out
    if isinstance(obj, list):
        return [redact_value(x, secrets) for x in obj]
    if isinstance(obj, str):
        text = _BEARER_RE.sub(r"\1[REDACTED]", obj)
        for s in secrets:
            if s in text:
                text = text.replace(s, "[REDACTED]")
        return text
    return obj


def redact_headers(headers: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() in _COOKIE_HDR_KEYS:
            continue
        out[k] = v
    return out


class FlightRecorder:
    """Writes redacted request/reply telemetry and fetched pages for offline replay."""

    def __init__(self, base_dir: Optional[Path] = None, enabled: Optional[bool] = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else settings.record_dir
        self.enabled = settings.record_enabled if enabled is None else enabled
        self._session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._session_dir = self.base_dir / self._session_id
        self._lock = asyncio.Lock()
        self._initialized = False

    @property
    def session_dir(self) -> Path:
        return self._session_dir

    def _ensure_dir(self) -> None:
        if self._initialized or not self.enabled:
            return
        (self._session_dir / "pages").mkdir(parents=True, exist_ok=True)
        latest = self.base_dir / "latest.txt"
        try:
            latest.write_text(self._session_id, encoding="utf-8")
        except OSError:
            pass
        self._initialized = True

    def _page_filename(self, url: str, account_key: str) -> str:
        c_url = canonicalize_url(url)
        digest = hashlib.sha256(f"{account_key}|{c_url}".encode("utf-8")).hexdigest()[:20]
        return f"{digest}.json"

    async def record_page(
        self,
        *,
        url: str,
        final_url: str,
        account_key: str,
        status_code: int,
        method: str,
        headers: dict[str, str],
        body_text: str,
        fetch_via: str,
        elapsed_ms: int,
        extra: Optional[dict[str, Any]] = None,
    ) -> None:
        if not self.enabled:
            return
        # Cap stored raw HTML/JSON per page at 4 MB to avoid blowing disk
        capped_body = body_text if len(body_text) <= 4_000_000 else body_text[:4_000_000]
        # Never persist authenticated private page bodies to shared replay unmasked? Keep slot isolated!
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "url": url,
            "canonical_url": canonicalize_url(url),
            "final_url": final_url,
            "account_slot": account_key,
            "status_code": status_code,
            "method": method,
            "headers": redact_headers(headers),
            "fetch_via": fetch_via,
            "elapsed_ms": elapsed_ms,
            "body_truncated": len(body_text) > 4_000_000,
            "body_text": capped_body,
            "extra": redact_value(extra or {}),
        }
        async with self._lock:
            self._ensure_dir()
            path = self._session_dir / "pages" / self._page_filename(url, account_key)
            await asyncio.to_thread(path.write_text, json.dumps(payload, ensure_ascii=False), "utf-8")

    async def record_event(
        self,
        *,
        endpoint: str,
        request_data: dict[str, Any],
        response_data: dict[str, Any],
        account_key: str,
        elapsed_ms: int,
        status_code: int = 200,
        meta: Optional[dict[str, Any]] = None,
    ) -> None:
        if not self.enabled:
            return
        tokens_out = estimate_json_tokens(response_data)
        bytes_out = len(json.dumps(response_data, ensure_ascii=False).encode("utf-8"))
        event = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "epoch_ms": int(time.time() * 1000),
            "endpoint": endpoint,
            "status_code": status_code,
            "account_slot": account_key,
            "elapsed_ms": elapsed_ms,
            "tokens_out": tokens_out,
            "bytes_out": bytes_out,
            "request": redact_value(request_data),
            "response": redact_value(response_data),
            "meta": redact_value(meta or {}),
        }
        line = json.dumps(event, ensure_ascii=False) + "\n"
        async with self._lock:
            self._ensure_dir()
            ev_path = self._session_dir / "events.jsonl"
            await asyncio.to_thread(_append_line, ev_path, line)

    def get_summary(self, limit: int = 20) -> dict[str, Any]:
        """Read real telemetry summary from recorded events (used by X-ray UI)."""
        if not self.base_dir.exists():
            return {"sessions": 0, "events": 0, "recent": [], "by_endpoint": {}}
        event_files = sorted(self.base_dir.glob("*/events.jsonl"))
        all_events: list[dict[str, Any]] = []
        by_ep: dict[str, dict[str, Any]] = {}
        for ef in event_files:
            try:
                for line in ef.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    ev = json.loads(line)
                    all_events.append(ev)
                    ep = ev.get("endpoint", "unknown")
                    bucket = by_ep.setdefault(ep, {"count": 0, "tokens": [], "ms": []})
                    bucket["count"] += 1
                    bucket["tokens"].append(int(ev.get("tokens_out", 0)))
                    bucket["ms"].append(int(ev.get("elapsed_ms", 0)))
            except (OSError, json.JSONDecodeError):
                continue
        summary_ep: dict[str, Any] = {}
        for ep, b in by_ep.items():
            toks = sorted(b["tokens"])
            ms = sorted(b["ms"])
            summary_ep[ep] = {
                "count": b["count"],
                "median_tokens": toks[len(toks) // 2] if toks else 0,
                "median_ms": ms[len(ms) // 2] if ms else 0,
                "max_tokens": max(toks) if toks else 0,
            }
        recent = [
            {
                "ts": e.get("ts"),
                "endpoint": e.get("endpoint"),
                "status_code": e.get("status_code"),
                "elapsed_ms": e.get("elapsed_ms"),
                "tokens_out": e.get("tokens_out"),
                "bytes_out": e.get("bytes_out"),
                "query": (e.get("request") or {}).get("query", ""),
                "url": (e.get("request") or {}).get("url", ""),
            }
            for e in all_events[-limit:]
        ]
        recent.reverse()
        return {
            "sessions": len(event_files),
            "events": len(all_events),
            "by_endpoint": summary_ep,
            "recent": recent,
        }


def _append_line(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
