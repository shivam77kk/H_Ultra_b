from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

_MEASURE_RE = re.compile(
    r"(?:\$\s*\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*"
    r"(?:ms|µs|us|sec(?:onds?)?|s|min(?:utes?)?|hrs?|hours?|days?|weeks?|months?|years?|"
    r"req(?:uests?)?/s|rps|jobs?/(?:s|sec|day|min|hr)|ops/s|qps|MB/s|GB/s|KB|KiB|MB|MiB|GB|GiB|"
    r"vCPUs?|CPUs?|cores?|RAM|%|percent|USD|GBP|EUR|rows|tasks|users|nodes|threads|connections|papers?|"
    r"million|billion|thousand)\b|\bp(?:50|90|95|99)(?:\.9)?\s*[:=]?\s*\d[\d.,]*\s*(?:ms|s)?)",
    re.I,
)
_METHOD_RE = re.compile(
    r"\b(?:benchmark(?:ed|s|ing)?|measur(?:ed|es|ement|ements|ing)|test\s+setup|hardware|"
    r"methodology|reproduc\w+|environment|configuration|configured|dataset|sample\s+size|"
    r"n\s*=\s*\d+|baseline|control\s+group|experiment(?:s|al)?|latency|throughput|memory\s+usage|"
    r"error\s+rate|profiling|median|percentile|std(?:dev)?|variance|single\s+(?:server|node|machine)|"
    r"instance|cores?\s+and|\d+\s*(?:GB|MB)\s+RAM|open[\s-]source\s+script|raw\s+(?:data|results)|"
    r"load\s+test(?:s|ed|ing)?|stress\s+test)\b",
    re.I,
)
_PRIMARY_AUTHOR_RE = re.compile(
    r"\b(?:i\s+(?:tested|measured|ran|benchmarked|profiled|compared|deployed)|"
    r"we\s+(?:tested|measured|ran|benchmarked|profiled|observed|found|recorded|published)|"
    r"our\s+(?:measurements?|tests?|benchmark(?:s)?|experiment(?:s)?|results?)|"
    r"my\s+(?:test(?:s)?|benchmark(?:s)?|setup|measurements?)|"
    r"replayed\s+from\s+a\s+log|i\s+counted\s+every|\d+-core\s+server|\b\d+[\d,]*\s+jobs?\s+a\s+day|"
    r"consolidated\s+(?:balance\s+sheets?|statements?)|form\s+10-k|proceedings\s+of|"
    r"united\s+states\s+court|en\s+banc|published\s+by|authored\s+by)\b",
    re.I,
)
_LISTICLE_RE = re.compile(
    r"\b(?:top\s+\d+|best\s+\d+|\d+\s+(?:best|top|ways|reasons|picks|tools|tips|alternatives|things)|"
    r"ultimate\s+guide|complete\s+list|you\s+won't\s+believe|must[\s-]have|round[\s-]?up|"
    r"ranked\s+for\s+20\d{2}|comparison\s+guide|compared\s+by\s+experts|our\s+experts\s+compared|our\s+list\s+has)\b",
    re.I,
)
_AFFILIATE_RE = re.compile(
    r"\b(?:affiliate(?:\s+link|\s+disclosure|\s+commission)?|sponsored(?:\s+post|\s+content)?|"
    r"paid\s+partnership|promo\s+code|discount\s+code|coupon|earn\s+a\s+commission|"
    r"partner\s+link|buy\s+now|sign\s+up\s+here|special\s+offer|affiliate\s+disclaimer|"
    r"we\s+may\s+earn|as\s+an\s+amazon\s+associate)\b",
    re.I,
)
_WORD_RE = re.compile(r"[a-z0-9]+", re.I)


@dataclass
class EvidenceScore:
    quality: float  # 0..1
    measurements: int
    method_hits: int
    primary_hits: int
    is_listicle: bool
    is_affiliate: bool
    is_stuffed: bool
    summary: str


def assess_evidence(
    text: str,
    title: str = "",
    date: Optional[str] = None,
    provenance: str = "general",
    spoofed_ugc: bool = False,
) -> EvidenceScore:
    """Reward measured evidence, method, primary authorship, dates; penalize spam/listicles/affiliates."""
    sample = text[:8000]
    measures = {m.group(0).lower().strip() for m in _MEASURE_RE.finditer(sample)}
    method_hits = len({m.group(0).lower() for m in _METHOD_RE.finditer(sample)})
    primary_hits = len({m.group(0).lower() for m in _PRIMARY_AUTHOR_RE.finditer(sample)})
    is_listicle = bool(_LISTICLE_RE.search(f"{title} {sample[:300]}"))
    is_affiliate = bool(_AFFILIATE_RE.search(sample))

    words = _WORD_RE.findall(sample.lower())
    is_stuffed = False
    # Official documentation, tables, and filings legitimately repeat column/field names
    if len(words) >= 80 and provenance not in {"official", "official-opinion", "measured-report"}:
        ttr = len(set(words)) / len(words)
        freq: dict[str, int] = {}
        for w in words:
            if len(w) >= 4:
                freq[w] = freq.get(w, 0) + 1
        max_share = (max(freq.values()) / len(words)) if freq else 0.0
        if ttr < 0.28 or max_share > 0.09:
            is_stuffed = True

    score = 0.45
    # Evidence rewards
    score += min(0.28, len(measures) * 0.045)
    score += min(0.18, method_hits * 0.045)
    score += min(0.12, primary_hits * 0.05)
    if date:
        score += 0.05
    if provenance in {"official", "official-opinion", "measured-report"}:
        score += 0.14
    elif provenance in {"user-review", "user-comment"}:
        score -= 0.12

    # Penalties
    if spoofed_ugc:
        score -= 0.45
    if is_listicle:
        score -= 0.22
    if is_affiliate:
        score -= 0.28
    if is_stuffed:
        score -= 0.20

    score = max(0.05, min(1.0, score))

    reasons: list[str] = []
    if spoofed_ugc:
        reasons.append("official-style notice in UGC")
    elif len(measures) >= 2 and method_hits >= 1:
        reasons.append(f"measured ({len(measures)} units, method)")
    elif provenance == "official-opinion":
        reasons.append("primary court opinion")
    elif provenance == "official":
        reasons.append("official source")
    elif primary_hits >= 1:
        reasons.append("primary author")
    if is_affiliate:
        reasons.append("affiliate cues")
    elif is_listicle:
        reasons.append("listicle format")
    if is_stuffed:
        reasons.append("keyword repetition")

    return EvidenceScore(
        quality=round(score, 3),
        measurements=len(measures),
        method_hits=method_hits,
        primary_hits=primary_hits,
        is_listicle=is_listicle,
        is_affiliate=is_affiliate,
        is_stuffed=is_stuffed,
        summary="; ".join(reasons) if reasons else "general source",
    )


def text_shingles(text: str, k: int = 5) -> set[int]:
    """Build normalized k-gram word shingle hashes for near-duplicate detection."""
    words = _WORD_RE.findall(text.lower())
    if not words:
        return set()
    if len(words) < k:
        k = max(1, min(3, len(words)))
    return {hash(" ".join(words[i : i + k])) for i in range(len(words) - k + 1)}


def shingle_jaccard(a: set[int], b: set[int]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def sentence_overlap(a_text: str, b_text: str) -> float:
    def _sents(t: str) -> set[str]:
        parts = re.split(r"(?<=[.!?])\s+|\n+", t.lower())
        return {" ".join(_WORD_RE.findall(p)) for p in parts if len(p.strip()) >= 35}

    sa, sb = _sents(a_text), _sents(b_text)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


def deduplicate_indices(
    texts: list[str],
    scores: list[float],
    threshold: float = 0.58,
) -> tuple[list[int], dict[int, int]]:
    """Cluster near-duplicate pages via 5-gram shingling and keep highest-score representative.

    Returns (kept_indices, dup_counts_by_kept_index). Agreement across copies NEVER boosts score.
    """
    n = len(texts)
    if n <= 1:
        return list(range(n)), {}

    shingles = [text_shingles(t, k=5) for t in texts]
    # Order by quality/score descending so primary/best representative wins each cluster
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    kept: list[int] = []
    dup_counts: dict[int, int] = {}

    for idx in order:
        matched_rep: Optional[int] = None
        for rep in kept:
            j = shingle_jaccard(shingles[idx], shingles[rep])
            if j >= threshold or (j >= 0.30 and sentence_overlap(texts[idx], texts[rep]) >= 0.65):
                matched_rep = rep
                break
        if matched_rep is not None:
            dup_counts[matched_rep] = dup_counts.get(matched_rep, 0) + 1
        else:
            kept.append(idx)

    return kept, dup_counts


def mmr_diversify(
    candidates: list[int],
    relevance: dict[int, float],
    texts: Iterable[str],
    k: int,
    lambda_param: float = 0.72,
) -> list[int]:
    """Maximal Marginal Relevance using shingle similarity for diverse result sets."""
    text_list = list(texts)
    if len(candidates) <= k:
        return list(candidates)
    shingle_map = {i: text_shingles(text_list[i], k=4) for i in candidates}
    selected: list[int] = []
    remaining = list(candidates)

    while remaining and len(selected) < k:
        best_idx = remaining[0]
        best_val = -1e9
        for c in remaining:
            rel = relevance.get(c, 0.0)
            if not selected:
                mmr = rel
            else:
                max_sim = max(shingle_jaccard(shingle_map[c], shingle_map[s]) for s in selected)
                mmr = lambda_param * rel - (1.0 - lambda_param) * max_sim
            if mmr > best_val:
                best_val = mmr
                best_idx = c
        selected.append(best_idx)
        remaining.remove(best_idx)
    return selected
