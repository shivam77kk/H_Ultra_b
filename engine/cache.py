from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional, TypeVar
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from engine.models import Account

T = TypeVar("T")

_TRACKING_PARAMS = frozenset(
    {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid", "mc_cid", "mc_eid", "shortfooter", "ref"}
)


def canonicalize_url(url: str) -> str:
    raw = url.strip()
    if not raw:
        return raw
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    if (scheme == "http" and netloc.endswith(":80")) or (scheme == "https" and netloc.endswith(":443")):
        netloc = netloc.rsplit(":", 1)[0]
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parts.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    query_items = [
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k.lower() not in _TRACKING_PARAMS
    ]
    query_items.sort()
    query = urlencode(query_items, doseq=True)
    return urlunsplit((scheme, netloc, path, query, ""))


@dataclass
class _Entry:
    value: Any
    expires_at: float


class LRUTTLCache:
    def __init__(self, max_entries: int = 512, default_ttl_s: float = 300.0) -> None:
        self._max = max_entries
        self._ttl = default_ttl_s
        self._items: OrderedDict[Any, _Entry] = OrderedDict()

    def get(self, key: Any) -> Optional[Any]:
        entry = self._items.get(key)
        if entry is None:
            return None
        if time.monotonic() > entry.expires_at:
            self._items.pop(key, None)
            return None
        self._items.move_to_end(key)
        return entry.value

    def set(self, key: Any, value: Any, ttl_s: Optional[float] = None) -> None:
        ttl = self._ttl if ttl_s is None else ttl_s
        self._items[key] = _Entry(value=value, expires_at=time.monotonic() + ttl)
        self._items.move_to_end(key)
        while len(self._items) > self._max:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)


class AccountKeyStore:
    """Assigns opaque in-memory cache keys per distinct account without logging credentials."""

    def __init__(self) -> None:
        self._digest_to_slot: dict[str, str] = {}
        self._counter = 0

    def key_for(self, account: Optional[Account]) -> str:
        if account is None or not account.has_credentials():
            return "anon"
        # In-memory SHA-256 only for collision-free isolation; opaque slot returned everywhere.
        raw = "\x00".join(
            [account.username.strip(), account.password, account.login_url.strip(), account.cookie.strip()]
        ).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        slot = self._digest_to_slot.get(digest)
        if slot is None:
            self._counter += 1
            slot = f"acct_{self._counter}"
            self._digest_to_slot[digest] = slot
        return slot

    def clear(self) -> None:
        self._digest_to_slot.clear()
        self._counter = 0


class EngineCache:
    """Role- and account-isolated cache with per-key singleflight deduplication."""

    def __init__(self, max_entries: int = 512, ttl_s: float = 300.0) -> None:
        self.accounts = AccountKeyStore()
        self.fetches = LRUTTLCache(max_entries=max_entries, default_ttl_s=ttl_s)
        self.pages = LRUTTLCache(max_entries=max_entries, default_ttl_s=ttl_s)
        self.searches = LRUTTLCache(max_entries=max_entries // 2, default_ttl_s=min(ttl_s, 180.0))
        self.blocked_hosts = LRUTTLCache(max_entries=256, default_ttl_s=600.0)
        self.public_extracts = LRUTTLCache(max_entries=256, default_ttl_s=600.0)
        self.role_by_url = LRUTTLCache(max_entries=max_entries * 2, default_ttl_s=ttl_s * 4)
        self.query_by_url = LRUTTLCache(max_entries=max_entries * 2, default_ttl_s=ttl_s * 4)
        self.slice_index = LRUTTLCache(max_entries=max_entries * 4, default_ttl_s=ttl_s * 2)
        self._inflight: dict[Any, asyncio.Task[Any]] = {}
        self._inflight_lock = asyncio.Lock()

    def remember_role(self, url: str, account_key: str, role: Optional[str], rank_idx: int = 0) -> None:
        c_url = canonicalize_url(url)
        key = (c_url, account_key)
        existing = self.role_by_url.get(key)
        if isinstance(existing, tuple) and len(existing) == 2:
            _, prev_rank = existing
            if rank_idx > prev_rank and existing[0] is not None:
                return
        self.role_by_url.set(key, (role, rank_idx))

    def recall_role(self, url: str, account_key: str) -> Optional[str]:
        c_url = canonicalize_url(url)
        val = self.role_by_url.get((c_url, account_key))
        if isinstance(val, tuple) and len(val) == 2:
            return val[0]
        return val

    def remember_query(self, url: str, account_key: str, query: str) -> None:
        c_url = canonicalize_url(url)
        self.query_by_url.set((c_url, account_key), query)

    def recall_query(self, url: str, account_key: str) -> Optional[str]:
        c_url = canonicalize_url(url)
        return self.query_by_url.get((c_url, account_key))

    def store_slice(self, url: str, account_key: str, slice_obj: Any) -> None:
        c_url = canonicalize_url(url)
        self.slice_index.set((c_url, account_key, slice_obj.slice_id), slice_obj)

    def get_slice(self, url: str, account_key: str, slice_id: str) -> Optional[Any]:
        c_url = canonicalize_url(url)
        return self.slice_index.get((c_url, account_key, slice_id))

    async def singleflight(self, key: Any, factory: Callable[[], Awaitable[T]]) -> T:
        async with self._inflight_lock:
            existing = self._inflight.get(key)
            if existing is None or existing.done():
                task: asyncio.Task[T] = asyncio.create_task(factory())  # type: ignore[arg-type]
                self._inflight[key] = task

                def _cleanup(t: asyncio.Task[Any]) -> None:
                    # Retrieve exception to silence "Task exception was never retrieved"
                    if not t.cancelled():
                        try:
                            t.exception()
                        except Exception:  # noqa: BLE001
                            pass
                    if self._inflight.get(key) is t:
                        self._inflight.pop(key, None)

                task.add_done_callback(_cleanup)
            else:
                task = existing  # type: ignore[assignment]
        return await asyncio.shield(task)

    def clear(self) -> None:
        self.accounts.clear()
        self.fetches.clear()
        self.pages.clear()
        self.searches.clear()
        self.blocked_hosts.clear()
        self.public_extracts.clear()
        self.role_by_url.clear()
        self.query_by_url.clear()
        self.slice_index.clear()


class WatchStore:
    """Blocker #8: tracks ETag, Last-Modified, and content hashes to report changes on revisited URLs."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self._path = path
        self._state: dict[str, dict[str, Any]] = {}
        self._loaded = False
        self._last_saved: float = 0.0
        self._dirty = False

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self._path or not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._state = data
        except (OSError, json.JSONDecodeError):
            self._state = {}

    def _save(self, *, force: bool = False) -> None:
        if not self._path:
            return
        self._dirty = True
        now = time.monotonic()
        if not force and (now - self._last_saved) < 3.0:
            return
        self._last_saved = now
        self._dirty = False
        if len(self._state) > 500:
            self._state = dict(list(self._state.items())[-500:])
        snapshot = json.dumps(self._state, ensure_ascii=False)
        path = self._path

        def _write() -> None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(snapshot, encoding="utf-8")
            except OSError:
                pass

        import threading
        threading.Thread(target=_write, daemon=True).start()

    def check_and_update(
        self,
        url: str,
        account_key: str,
        *,
        etag: str = "",
        last_modified: str = "",
        body_text: str = "",
    ) -> Optional[str]:
        """Return a concise change summary if this (url, account) was seen before and changed."""
        self._load()
        key = f"{account_key}|{canonicalize_url(url)}"
        # Strip script/style/noscript/template + nav/aside/footer chrome before visible-text hashing to avoid sidebar churn
        cleaned = re.sub(
            r"<(?:script|style|noscript|template|nav|aside|footer)[^>]*>.*?</(?:script|style|noscript|template|nav|aside|footer)>",
            " ",
            body_text[:150_000],
            flags=re.S | re.I,
        )
        norm = " ".join(re.sub(r"<[^>]+>", " ", cleaned).split())
        digest = hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()[:16]
        lines = [ln.strip() for ln in re.split(r"(?<=[.!?])\s+|\n+", norm) if len(ln.strip()) >= 12][:60]

        prev = self._state.get(key)
        diff_msg: Optional[str] = None
        if prev and prev.get("sha256") != digest:
            old_lines = list(prev.get("sample_lines") or [])
            old_set = set(old_lines)
            new_set = set(lines)
            added = [ln for ln in lines if ln not in old_set]
            removed = [ln for ln in old_lines if ln not in new_set]
            rem_snip = removed[0][:70] if removed else ""
            add_snip = added[0][:70] if added else ""
            # Ignore identical truncated prefix churn (timestamps/trailing ids)
            if (rem_snip or add_snip) and rem_snip != add_snip:
                parts: list[str] = []
                if rem_snip:
                    parts.append(f"removed '{rem_snip}'")
                if add_snip:
                    parts.append(f"added '{add_snip}'")
                diff_msg = f"Page changed since previous check: {'; '.join(parts)}"[:290]

        self._state[key] = {
            "etag": etag,
            "last_modified": last_modified,
            "sha256": digest,
            "sample_lines": lines[:25],
            "checked_at": int(time.time()),
        }
        self._save()
        return diff_msg
