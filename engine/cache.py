from __future__ import annotations

import asyncio
import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional, TypeVar
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from engine.models import Account

T = TypeVar("T")

_TRACKING_PARAMS = frozenset(
    {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid", "mc_cid", "mc_eid"}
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
        self.role_by_url = LRUTTLCache(max_entries=max_entries * 2, default_ttl_s=ttl_s * 4)
        self.query_by_url = LRUTTLCache(max_entries=max_entries * 2, default_ttl_s=ttl_s * 4)
        self.slice_index = LRUTTLCache(max_entries=max_entries * 4, default_ttl_s=ttl_s * 2)
        self._inflight: dict[Any, asyncio.Task[Any]] = {}
        self._inflight_lock = asyncio.Lock()

    def remember_role(self, url: str, account_key: str, role: Optional[str]) -> None:
        c_url = canonicalize_url(url)
        self.role_by_url.set((c_url, account_key), role)

    def recall_role(self, url: str, account_key: str) -> Optional[str]:
        c_url = canonicalize_url(url)
        return self.role_by_url.get((c_url, account_key))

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
            if existing is None:
                task: asyncio.Task[T] = asyncio.create_task(factory())  # type: ignore[arg-type]
                self._inflight[key] = task
                owner = True
            else:
                task = existing  # type: ignore[assignment]
                owner = False
        try:
            return await asyncio.shield(task) if not owner else await task
        finally:
            if owner:
                async with self._inflight_lock:
                    if self._inflight.get(key) is task:
                        self._inflight.pop(key, None)

    def clear(self) -> None:
        self.accounts.clear()
        self.fetches.clear()
        self.pages.clear()
        self.searches.clear()
        self.role_by_url.clear()
        self.query_by_url.clear()
        self.slice_index.clear()
