from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = field(default_factory=lambda: _env_int("PORT", 8787))

    # Official agent-search/1 contract limits
    contract_version: str = "agent-search/1"
    find_byte_cap: int = 65_536
    inspect_byte_cap: int = 65_536
    open_byte_cap: int = 262_144
    max_find_results: int = 10
    default_find_results: int = field(default_factory=lambda: min(10, max(1, _env_int("DEFAULT_FIND_RESULTS", 4))))
    max_outline_slices: int = field(default_factory=lambda: min(200, max(1, _env_int("MAX_OUTLINE_SLICES", 6))))
    max_why_chars: int = field(default_factory=lambda: min(300, max(20, _env_int("MAX_WHY_CHARS", 99))))
    max_warning_detail_chars: int = 300
    max_slice_id_chars: int = 200

    # Time and network budgets
    call_deadline_s: float = field(default_factory=lambda: _env_float("CALL_DEADLINE_S", 17.5))
    fetch_timeout_s: float = field(default_factory=lambda: _env_float("FETCH_TIMEOUT_S", 12.0))
    max_fetch_bytes: int = field(default_factory=lambda: _env_int("MAX_FETCH_BYTES", 25_000_000))
    max_redirects: int = 5
    max_pagination_pages: int = field(default_factory=lambda: _env_int("MAX_PAGINATION_PAGES", 5))
    max_hops: int = field(default_factory=lambda: _env_int("MAX_HOPS", 2))
    allow_loopback_fetch: bool = field(default_factory=lambda: _env_bool("ALLOW_LOOPBACK_FETCH", True))
    http_user_agent: str = field(
        default_factory=lambda: os.getenv(
            "HTTP_USER_AGENT",
            "AgentSearchEngine/1.0 (https://github.com/shivam77kk/H_Ultra_b; research@h-ultra-b.local)",
        )
    )

    # Search providers (when source.search_url is omitted)
    search_provider: str = field(default_factory=lambda: os.getenv("SEARCH_PROVIDER", "auto").strip().lower())
    search_fusion: bool = field(default_factory=lambda: _env_bool("SEARCH_FUSION", True))
    you_api_key: str = field(default_factory=lambda: os.getenv("YOU_API_KEY", "").strip())
    brave_api_key: str = field(default_factory=lambda: os.getenv("BRAVE_API_KEY", "").strip())
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", "").strip())
    tavily_api_keys: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            dict.fromkeys(
                k.strip()
                for k in (os.getenv("TAVILY_API_KEYS", "") + "," + os.getenv("TAVILY_API_KEY", "")).split(",")
                if k.strip()
            )
        )
    )
    serper_api_key: str = field(default_factory=lambda: os.getenv("SERPER_API_KEY", "").strip())
    serpapi_api_key: str = field(default_factory=lambda: os.getenv("SERPAPI_API_KEY", "").strip())
    exa_api_key: str = field(default_factory=lambda: os.getenv("EXA_API_KEY", "").strip())
    searxng_url: str = field(default_factory=lambda: os.getenv("SEARXNG_URL", "").strip())
    local_corpus_dir: str = field(default_factory=lambda: os.getenv("LOCAL_CORPUS_DIR", "").strip())

    # Local ML ranking models
    enable_ml: bool = field(default_factory=lambda: _env_bool("ENABLE_ML", True))
    ml_device: str = field(default_factory=lambda: os.getenv("ML_DEVICE", "cpu").strip().lower())
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5").strip())
    rerank_model: str = field(
        default_factory=lambda: os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip()
    )
    ml_local_only: bool = field(default_factory=lambda: _env_bool("ML_LOCAL_ONLY", True))

    # Optional external LLM hook
    enable_llm: bool = field(default_factory=lambda: _env_bool("ENABLE_LLM", False))
    llm_api_url: str = field(default_factory=lambda: os.getenv("LLM_API_URL", "").strip())
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", "").strip())
    llm_api_keys: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            dict.fromkeys(
                k.strip()
                for k in (os.getenv("LLM_API_KEYS", "") + "," + os.getenv("LLM_API_KEY", "")).split(",")
                if k.strip()
            )
        )
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "").strip())
    llm_timeout_s: float = field(default_factory=lambda: min(4.0, _env_float("LLM_TIMEOUT_S", 4.0)))

    # Warm headless browser
    browser_enabled: bool = field(default_factory=lambda: _env_bool("BROWSER_ENABLED", True))
    browser_max_concurrent: int = field(default_factory=lambda: max(1, _env_int("BROWSER_MAX_CONCURRENT", 2)))
    browser_timeout_ms: int = field(default_factory=lambda: max(1000, _env_int("BROWSER_TIMEOUT_MS", 8000)))

    # Flight recorder & cache
    record_enabled: bool = field(default_factory=lambda: _env_bool("RECORD_ENABLED", True))
    record_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RECORD_DIR", str(PROJECT_ROOT / "data" / "recordings")))
    )
    cache_ttl_s: float = field(default_factory=lambda: _env_float("CACHE_TTL_S", 300.0))
    cache_max_entries: int = field(default_factory=lambda: max(32, _env_int("CACHE_MAX_ENTRIES", 512)))
    watch_state_path: Path = field(
        default_factory=lambda: Path(os.getenv("WATCH_STATE_PATH", str(PROJECT_ROOT / "data" / "watch_state.json")))
    )
    replay_dir: str = field(default_factory=lambda: os.getenv("REPLAY_DIR", "").strip())

    # Target standalone slice token budget
    slice_min_tokens: int = 40
    slice_target_tokens: int = 240
    slice_max_tokens: int = 380


settings = Settings()
