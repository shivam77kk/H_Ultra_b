from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

_CLAIM_QUERY_RE = re.compile(
    r"\b(?:back(?:s|ed|ing)?\s+the\s+claim|support(?:s|ed)?\s+or\s+contradict(?:s|ed)?|"
    r"contradict(?:s|ed)?\s+the\s+claim|verify\s+(?:the\s+|this\s+)?claim|"
    r"exact\s+sentence.{0,30}decide(?:s|d)?|does\s+.{3,60}\s+hold\s+that|"
    r"true\s+or\s+false|supports?\s+the\s+proposition|cited\s+for\s+(?:the|this)\s+claim)\b",
    re.I,
)
_QUOTED_RE = re.compile(r'["“]([^"”]{20,400})["”]')

_HOLDING_RE = re.compile(
    r"\b(?:we\s+(?:now\s+)?(?:hold|conclude|therefore\s+(?:hold|conclude)|decline\s+to|"
    r"reject|affirm|reverse|remand|vacate|agree\s+that|disagree\s+that|reiterate|reaffirm|"
    r"adhere\s+to|confirm)|the\s+court\s+holds?|it\s+is\s+(?:well\s+)?(?:settled|established)|"
    r"accordingly,\s+we|for\s+(?:the\s+foregoing|these)\s+reasons|we\s+must\s+determine|"
    r"must\s+be\s+read\s+in\s+light\s+of|does\s+not\s+(?:give|create|confer|provide|guarantee|establish)|"
    r"there\s+is\s+no\s+(?:constitutional|statutory|such|general)\s+right|"
    r"have\s+repeatedly\s+held|has\s+no\s+constitutional\s+right|"
    r"we\s+find\s+that|our\s+(?:measurements?|results?)\s+show|in\s+conclusion)\b",
    re.I,
)
_ARGUMENT_RE = re.compile(
    r"\b(?:argues?\s+that|contends?\s+that|asserts?\s+that|maintains?\s+that|submits?\s+that|"
    r"urges?\s+(?:us\s+)?that|claims?\s+that|insists?\s+that|position\s+is\s+that|"
    r"(?:petitioner|appellant|plaintiff|defendant|respondent|movant|counsel|brief|filing)\s+"
    r"(?:argues?|contends?|asserts?|claims?|alleges?|maintains?|submits?|relies?))\b",
    re.I,
)
_DISSENT_RE = re.compile(
    r"\b(?:dissent(?:ing|s)?(?:\s+opinion)?|concurr(?:ing|ence)(?:\s+in\s+(?:part|the\s+judgment))?|"
    r"would\s+have\s+held|i\s+(?:respectfully\s+)?dissent|majority\s+err(?:s|ed))\b",
    re.I,
)
_BACKGROUND_RE = re.compile(
    r"\b(?:procedural\s+history|factual\s+background|previously,\s+the|below,\s+the|"
    r"the\s+district\s+court\s+(?:granted|denied|dismissed|found|held)|the\s+ij\s+(?:denied|found)|"
    r"the\s+bia\s+(?:affirmed|dismissed)|in\s+\d{4},\s+petitioner)\b",
    re.I,
)
_QUOTE_CITE_RE = re.compile(r"\b(?:quoting|citing|quoted\s+in|as\s+stated\s+in)\b", re.I)

_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|neither|nor|none|cannot|can't|doesn't|does\s+not|do\s+not|did\s+not|"
    r"will\s+not|would\s+not|is\s+not|are\s+not|was\s+not|were\s+not|has\s+no|have\s+no|"
    r"without|decline(?:d|s)?\s+to|reject(?:ed|s)?|refus(?:ed|es)?\s+to|fail(?:ed|s)?\s+to|"
    r"unconstitutional|insufficient|lack(?:s|ed)?|absent|disclaim(?:ed|s)?)\b",
    re.I,
)
_CONTRAST_NOT_JUST_RE = re.compile(r"\bnot\s+(?:just|merely|only|solely)\b", re.I)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "has", "have",
        "had", "its", "their", "they", "them", "will", "would", "could", "should", "may", "can",
        "must", "been", "being", "also", "such", "than", "then", "into", "over", "under", "about",
        "which", "when", "where", "who", "whom", "what", "how", "more", "most", "some", "any",
        "all", "each", "both", "one", "two", "per", "inc", "corp",
    }
)
_WORD_RE = re.compile(r"[a-z0-9]+", re.I)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“'(\[])|\n+")


@dataclass
class SentenceRole:
    text: str
    role: str  # holding | body | quotation | background | argument | dissent
    priority: float


@dataclass
class ClaimVerdict:
    is_claim_check: bool
    claim: Optional[str] = None
    stance: str = "unclear"  # supported | contradicted | unclear
    deciding_sentence: str = ""
    deciding_role: str = "body"
    confidence: float = 0.0

    def format_banner(self) -> str:
        if not self.is_claim_check or not self.deciding_sentence:
            return ""
        role_label = self.deciding_role.capitalize()
        return f"[Claim check: {self.stance.upper()} | {role_label}] {self.deciding_sentence}"


def is_claim_check_query(query: str) -> bool:
    return bool(_CLAIM_QUERY_RE.search(query))


def extract_claim(query: str) -> Optional[str]:
    matches = _QUOTED_RE.findall(query)
    if matches:
        # Pick the longest quoted span (typically the asserted claim)
        return max(matches, key=len).strip()
    m = re.search(r"\bclaim\s*[:\-]\s*(.+)", query, re.I)
    if m:
        return m.group(1).strip().strip('"“”')
    return None


def classify_sentence_role(sentence: str, heading: str = "") -> SentenceRole:
    h_low = heading.lower()
    if any(k in h_low for k in ("dissent", "concurr")):
        return SentenceRole(text=sentence, role="dissent", priority=0.20)
    if _DISSENT_RE.search(sentence):
        return SentenceRole(text=sentence, role="dissent", priority=0.22)
    if _ARGUMENT_RE.search(sentence):
        return SentenceRole(text=sentence, role="argument", priority=0.35)
    if any(k in h_low for k in ("background", "facts", "procedural")):
        if not _HOLDING_RE.search(sentence):
            return SentenceRole(text=sentence, role="background", priority=0.45)
    if _BACKGROUND_RE.search(sentence) and not _HOLDING_RE.search(sentence):
        return SentenceRole(text=sentence, role="background", priority=0.45)
    if _QUOTE_CITE_RE.search(sentence) and sentence.count('"') >= 2 and not re.search(r"\bwe\s+(?:hold|conclude|reject|decline|affirm|reverse)\b", sentence, re.I):
        return SentenceRole(text=sentence, role="quotation", priority=0.58)
    if _HOLDING_RE.search(sentence):
        return SentenceRole(text=sentence, role="holding", priority=1.00)
    if any(k in h_low for k in ("holding", "decision", "conclusion", "analysis", "discussion", "finding", "result")):
        return SentenceRole(text=sentence, role="holding", priority=0.82)
    return SentenceRole(text=sentence, role="body", priority=0.68)


def _content_tokens(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) >= 3 and w not in _STOPWORDS}


def _effective_negation_count(text: str) -> int:
    # Remove harmless "not just / not merely / not only" contrast modifiers before polarity check
    stripped = _CONTRAST_NOT_JUST_RE.sub(" ", text)
    return len(_NEGATION_RE.findall(stripped))


def _polarity_relation(claim: str, sentence: str) -> tuple[str, float]:
    """Compare claim assertion vs deciding sentence polarity."""
    c_neg = _effective_negation_count(claim)
    s_neg = _effective_negation_count(sentence)
    s_low = sentence.lower()

    # Strong judicial contradiction patterns when claim itself is affirmative
    if c_neg % 2 == 0:
        if re.search(
            r"\b(?:there\s+is\s+no\s+constitutional\s+right|"
            r"does\s+not\s+(?:give|confer|create|guarantee|provide|establish)\b|"
            r"no\s+constitutional\s+right\s+to|"
            r"not\s+(?:protected|guaranteed|recognized|required)\s+(?:by|under)\b|"
            r"we\s+(?:reject|decline\s+to\s+recognize|refuse\s+to)|"
            r"cannot\s+(?:be\s+construed|establish|support))\b",
            s_low,
        ):
            return "contradicted", 0.90
        if s_neg % 2 == 1:
            return "contradicted", 0.72
        return "supported", 0.75
    else:
        if s_neg % 2 == 1:
            return "supported", 0.72
        return "contradicted", 0.65


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for chunk in _SENT_SPLIT_RE.split(text):
        c = " ".join(chunk.split()).strip()
        if len(c) >= 24:
            out.append(c)
    return out


def analyze_claim_support(
    query: str,
    passages: list[tuple[str, str]],  # list of (heading, text)
    rerank_fn: Optional[Callable[[str, list[str]], list[float]]] = None,
) -> ClaimVerdict:
    """Identify the deciding sentence for a claim query and label supported vs contradicted."""
    if not is_claim_check_query(query):
        return ClaimVerdict(is_claim_check=False)
    claim = extract_claim(query) or query
    claim_toks = _content_tokens(claim)
    if not claim_toks:
        return ClaimVerdict(is_claim_check=True, claim=claim)

    candidates: list[tuple[float, SentenceRole, float]] = []
    for heading, text in passages:
        for sent in split_sentences(text):
            if len(sent) > 650:
                continue
            sr = classify_sentence_role(sent, heading)
            stoks = _content_tokens(sent)
            if not stoks:
                continue
            overlap = len(claim_toks & stoks) / max(1, len(claim_toks))
            if overlap < 0.22:
                continue
            # Prefer holdings/decisions heavily over arguments/dissents/background!
            base_score = overlap * 0.65 + sr.priority * 0.45
            if sr.role == "holding":
                base_score += 0.25
            elif sr.role in {"argument", "dissent"}:
                base_score -= 0.25
            candidates.append((base_score, sr, overlap))

    if not candidates:
        return ClaimVerdict(is_claim_check=True, claim=claim, stance="unclear")

    candidates.sort(key=lambda x: x[0], reverse=True)
    top = candidates[:16]

    if rerank_fn is not None and len(top) > 1:
        try:
            ce_scores = rerank_fn(claim, [c[1].text for c in top])
            reranked = []
            for (_, sr, overlap), ce in zip(top, ce_scores):
                # Normalize sigmoid-ish boost while keeping strong rhetorical priority separation
                role_adj = 2.0 if sr.role == "holding" else (-2.0 if sr.role in {"argument", "dissent"} else 0.0)
                reranked.append((float(ce) + role_adj + overlap * 2.0, sr, overlap))
            reranked.sort(key=lambda x: x[0], reverse=True)
            top = reranked
        except Exception:  # noqa: BLE001
            pass

    best_score, best_sr, best_overlap = top[0]
    stance, pol_conf = _polarity_relation(claim, best_sr.text)
    conf = min(0.99, round(pol_conf * (0.55 + 0.45 * min(1.0, best_overlap)), 2))
    if best_overlap < 0.28:
        stance = "unclear"

    return ClaimVerdict(
        is_claim_check=True,
        claim=claim,
        stance=stance,
        deciding_sentence=best_sr.text,
        deciding_role=best_sr.role,
        confidence=conf,
    )
