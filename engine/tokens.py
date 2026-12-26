from __future__ import annotations

import json
import math
import re
from typing import Any

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def estimate_tokens(text: str) -> int:
    """Fast, offline, deterministic token estimator calibrated close to cl100k_base."""
    if not text:
        return 0
    # Word/symbol pieces average ~1.18 tokens (URLs/numbers/punctuation split slightly higher)
    pieces = len(_TOKEN_RE.findall(text))
    char_est = math.ceil(len(text) / 4.0)
    return max(1, int(round(max(char_est, pieces * 1.05))))


def estimate_json_tokens(obj: Any) -> int:
    return estimate_tokens(json.dumps(obj, ensure_ascii=False))


def truncate_to_tokens(text: str, max_tokens: int, ellipsis: str = " ...") -> str:
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    # Approximate char boundary then binary tighten
    approx_chars = max(20, int(max_tokens * 3.8))
    candidate = text[:approx_chars].rstrip()
    # Prefer snapping to sentence or whitespace boundary
    last_sent = max(candidate.rfind(". "), candidate.rfind("\n"))
    if last_sent > len(candidate) * 0.6:
        candidate = candidate[: last_sent + 1].rstrip()
    else:
        last_space = candidate.rfind(" ")
        if last_space > len(candidate) * 0.6:
            candidate = candidate[:last_space].rstrip()
    while candidate and estimate_tokens(candidate + ellipsis) > max_tokens:
        cut = candidate.rfind(" ")
        if cut <= 0:
            candidate = candidate[: max(0, len(candidate) - 8)]
        else:
            candidate = candidate[:cut].rstrip()
    return (candidate + ellipsis).strip()


def clip_chars(text: str, limit: int) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    cut = collapsed[: max(0, limit - 1)].rstrip()
    sp = cut.rfind(" ")
    if sp > limit * 0.6:
        cut = cut[:sp].rstrip()
    return cut + "…"
