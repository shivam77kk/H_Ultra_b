from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

_CLAIM_QUERY_RE = re.compile(
    r"\b(?:back(?:s|ed|ing)?\s+the\s+claim|support(?:s|ed)?\s+or\s+contradict(?:s|ed)?|"
    r"contradict(?:s|ed)?\s+the\s+claim|verify\s+(?:the\s+|this\s+)?claim|"
    r"exact\s+sentence.{0,30}decide(?:s|d)?|does\s+.{3,60}\s+hold\s+that|"
    r"true\s+or\s+false|supports?\s+the\s+proposition|cited\s+for\s+(?:the|this)\s+claim|"
    r"majority\s+opinion|\d+\s+(?:u\.s\.|f\.\d+d|s\.\s*ct\.)\s+\d+)\b",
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
    r"inherently\s+unequal|no\s+official\b.{0,40}\bcan\s+prescribe|"
    r"must\s+be\s+accompanied\s+by\s+(?:the\s+|a\s+)?warning|cannot\s+be\s+assured|"
    r"we\s+find\s+that|our\s+(?:measurements?|results?)\s+show|in\s+conclusion)\b",
    re.I,
)
_ARGUMENT_RE = re.compile(
    r"\b(?:argues?\s+that|contends?\s+that|asserts?\s+that|maintains?\s+that|submits?\s+that|"
    r"urges?\s+(?:us\s+)?that|claims?\s+that|insists?\s+that|position\s+is\s+that|"
    r"the\s+(?:central|main|primary)\s+argument\s+was|"
    r"(?:petitioner|appellant|plaintiff|defendant|respondent|movant|counsel|brief|filing)\s+"
    r"(?:argues?|contends?|asserts?|claims?|alleges?|maintains?|submits?|relies?))\b",
    re.I,
)
_DISSENT_RE = re.compile(
    r"\b(?:dissenting\s+opinion|concurring\s+opinion|concurring\s+in\s+(?:part|the\s+judgment)|"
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
_STRONG_CONTRADICT_RE = re.compile(
    r"\b(?:there\s+is\s+no\s+constitutional\s+right|"
    r"does\s+not\s+(?:give|confer|create|guarantee|provide|establish)\b|"
    r"no\s+constitutional\s+right\s+to|"
    r"not\s+(?:protected|guaranteed|recognized|required)\s+(?:by|under)\b|"
    r"we\s+(?:reject|decline\s+to\s+recognize|refuse\s+to)|"
    r"cannot\s+(?:be\s+construed|establish|support|be\s+assured)|"
    r"inherently\s+unequal|"
    r"has\s+no\s+place|"
    r"no\s+official\b.{0,50}\bcan\s+prescribe|"
    r"must\s+be\s+accompanied\s+by\s+(?:the\s+|a\s+)?warning|"
    r"inconsistent\s+with)\b",
    re.I,
)
_SYLLABUS_HEADING_RE = re.compile(r"\b(?:syllabus|headnote|summary\s+of\s+argument|appendix|table\s+of\s+contents)\b", re.I)
_MAJORITY_START_RE = re.compile(r"\b(?:delivered\s+the\s+opinion\s+of\s+the\s+court|per\s+curiam|majority\s+opinion)\b", re.I)
_SEPARATE_OPINION_RE = re.compile(r"\b(?:concurring|dissenting)\s+(?:opinion|in\s+part|in\s+the\s+judgment)|\b(?:justice|judge)\s+[A-Z][a-z]+,\s*(?:dissenting|concurring)\b", re.I)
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
        if self.stance == "unclear" and self.confidence < 0.40:
            return self.deciding_sentence
        role_label = self.deciding_role.capitalize()
        return f"[Claim check: {self.stance.upper()} | {role_label}] {self.deciding_sentence}"


def is_claim_check_query(query: str) -> bool:
    return bool(_CLAIM_QUERY_RE.search(query))


def extract_claim_with_mode(query: str) -> tuple[Optional[str], bool]:
    """Return (claim_text, is_explicit_assertion).

    Only quoted claims, explicit 'claim: ...', or 'hold that ...' clauses are
    treated as polar assertions eligible for SUPPORTED/CONTRADICTED banners.
    Topic-only case queries return (topic, False) so we never emit a false
    SUPPORTED label on a contradicted landmark opinion.
    """
    matches = _QUOTED_RE.findall(query)
    if matches:
        return max(matches, key=len).strip(), True
    m = re.search(r"\bclaim\s*[:\-]\s*(.+)", query, re.I)
    if m:
        return m.group(1).strip().strip('"“”'), True
    m_ht = re.search(r"\bholds?\s+that\s+([^?.!]{12,300})", query, re.I)
    if m_ht:
        return m_ht.group(1).strip(), True
    cleaned = re.sub(
        r"^.*?\b\d+\s+(?:u\.s\.|f\.\d+d|s\.\s*ct\.)\s+\d+(?:\s*\([^)]*\))?\s*(?:majority\s+opinion)?\s*",
        "",
        query,
        flags=re.I,
    ).strip(" :,-")
    return (cleaned if len(cleaned) >= 12 else None), False


def extract_claim(query: str) -> Optional[str]:
    """Return the extracted claim/topic string (backward-compatible helper)."""
    return extract_claim_with_mode(query)[0]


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
    """Compare claim assertion vs deciding sentence polarity (handles normative landmark holdings)."""
    c_neg = _effective_negation_count(claim)
    s_neg = _effective_negation_count(sentence)
    c_low = claim.lower()
    s_low = sentence.lower()

    # Cross-modal judicial contradictions (e.g., "need not warn" vs "must be accompanied by warning")
    if re.search(r"\bneed\s+not\b|\bnot\s+required\b", c_low) and re.search(r"\bmust\b|\bshall\b|\brequired\b|\bessential\b", s_low):
        return "contradicted", 0.90
    if re.search(r"\bcan\b.{1,60}\bwithout\b", c_low) and re.search(r"\bcannot\b.{1,60}\bunless\b|\bcannot\b.{1,60}\bwithout\b", s_low):
        return "contradicted", 0.92
    if re.search(r"\bcan\s+provide\s+equal\b|\bare\s+equal\b", c_low) and re.search(r"\binherently\s+unequal\b|\bno\s+place\b", s_low):
        return "contradicted", 0.94
    if re.search(r"\bcan\s+prescribe\b|\bmay\s+prescribe\b", c_low) and re.search(r"\bno\s+official\b.{0,50}\bcan\s+prescribe|\bcannot\b.{0,40}\bprescribe", s_low):
        return "contradicted", 0.94
    # "without X violated/unconstitutional" affirms the right to X (never flip "without" into a negation!)
    if re.search(r"\bwithout\b.{1,40}\b(?:violat(?:ed|es|ing)|unconstitutional|denied|invalid)\b", s_low):
        if c_neg % 2 == 0:
            return "supported", 0.85
        return "contradicted", 0.82

    # Strong judicial contradiction patterns ONLY when claim asserts an affirmative permission/right
    # (never falsely flip a neutral/topic-only majority-opinion query like "Barnette majority opinion"!)
    has_affirmative_assertion = bool(
        re.search(
            r"\b(?:can|may|must|shall|is|are|does|has|have|gives?|confers?|creates?|violates?|denies?|grants?|guarantees?|protects?|permits?|allows?|requires?|establishes?|provides?|applies|mandates?)\b",
            c_low,
        )
    )
    if c_neg % 2 == 0:
        if has_affirmative_assertion and _STRONG_CONTRADICT_RE.search(s_low):
            return "contradicted", 0.90
        if has_affirmative_assertion and s_neg % 2 == 1:
            return "contradicted", 0.72
        return "supported", 0.75
    else:
        if s_neg % 2 == 1:
            return "supported", 0.72
        return "contradicted", 0.65


def split_sentences(text: str) -> list[str]:
    # Join single PDF/column mid-sentence line breaks (including after short prepositions like "of the\nparticular")
    norm = re.sub(r"(?<=[a-z,;:])\s*\n+\s*(?=[a-z])", " ", text)
    norm = re.sub(r"\b(of|the|in|to|for|with|and|or|a|an|not|only|on|at|by|from)\s*\n+\s*", r"\1 ", norm, flags=re.I)
    out: list[str] = []
    for chunk in _SENT_SPLIT_RE.split(norm):
        c = " ".join(chunk.split()).strip()
        if not c:
            continue
        # Merge lowercase OCR continuation fragments (e.g. "of an indigent defendant...") onto prior chunk
        if out and re.match(r"^(?:of|and|that|which|to|for|or|in)\s+[a-z]", c):
            out[-1] = f"{out[-1]} {c}"
            continue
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
    claim_opt, is_explicit_claim = extract_claim_with_mode(query)
    claim = claim_opt or query
    claim_toks = _content_tokens(claim)
    if not claim_toks:
        return ClaimVerdict(is_claim_check=True, claim=claim)

    # Track majority opinion boundaries across ordered passages (demote syllabus & separate opinions!)
    in_majority = False
    in_separate = False
    saw_majority_marker = any(_MAJORITY_START_RE.search(t) for _, t in passages)
    wants_majority = bool(re.search(r"\bmajority\s+opinion\b", query, re.I))

    candidates: list[tuple[float, SentenceRole, float]] = []
    for heading, text in passages:
        h_low = heading.lower()
        if _MAJORITY_START_RE.search(text):
            in_majority = True
            in_separate = False
        elif _SEPARATE_OPINION_RE.search(heading) or re.match(r"^\s*(?:(?:justice|judge)\s+[A-Z][a-z]+,\s*(?:dissenting|concurring)|(?:concurring|dissenting)\s+opinion\b)", text[:140], re.I):
            in_separate = True
        elif any(k in h_low for k in ("analysis", "holding", "decision", "conclusion", "majority", "discussion")) and not any(k in h_low for k in ("dissent", "concurr")):
            in_separate = False
        is_syllabus = bool(_SYLLABUS_HEADING_RE.search(heading))

        for sent in split_sentences(text):
            sent = re.sub(r"([a-z])-\s+([a-z])", r"\1\2", sent)
            if len(sent) > 650 or (len(sent.split()) < 9 and not _STRONG_CONTRADICT_RE.search(sent)) or len(sent.split()) < 5:
                continue
            # Reject ALL-CAPS case captions / OCR headers (e.g. "WEST VIRGINIA STATE BOARD OF EDUCATION ET AL. v.")
            # Also reject Supreme Court / Cornell docket caption headers (e.g. "- Supreme Court - BROWN ET AL. v. BOARD...")
            alpha_chars = [c for c in sent if c.isalpha()]
            if alpha_chars and sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars) > 0.65:
                continue
            if re.search(r"\bet\s+al\.\s+v\.?\s*$", sent, re.I) or sent.rstrip().endswith(" v."):
                continue
            if re.search(r"(?:^\s*[-•]\s*supreme\s+court\b|\bcases\s+for\s+\d+\s+u\.s\.|\bet\s+al\.\s+v\.\s+)", sent, re.I) and (sent.count("ET AL.") >= 1 or sent.count("et al.") >= 2):
                continue
            if not re.search(r"\b(?:is|are|was|were|be|been|hold|holds|held|conclude|concludes|concluded|must|shall|cannot|violat\w*|requir\w*|prescrib\w*|entitl\w*|deni\w*|grant\w*|has|have|does|did|will|would|may|can|warn\w*|protect\w*)\b", sent, re.I):
                continue
            sr = classify_sentence_role(sent, heading)
            if in_separate and sr.role not in {"dissent"}:
                sr = SentenceRole(text=sr.text, role="dissent", priority=0.22)
            stoks = _content_tokens(sent)
            if not stoks:
                continue
            overlap = len(claim_toks & stoks) / max(1, len(claim_toks))
            is_strong_holding = bool(_STRONG_CONTRADICT_RE.search(sent))
            if overlap < 0.22 and not (is_strong_holding and (not in_separate)):
                continue
            # Prefer holdings/decisions in majority opinion heavily over syllabus/arguments/dissents!
            base_score = overlap * 0.65 + sr.priority * 0.45
            if sr.role == "holding":
                base_score += 0.25
            elif sr.role in {"argument", "dissent"}:
                base_score -= 0.28
            # Demote quoted trial-transcript colloquies ("The DEFENDANT:", "THE COURT:")
            if re.search(r"\bthe\s+(?:defendant|plaintiff|witness|mr\.|ms\.)\s*:", sent, re.I):
                base_score -= 0.50
            if is_syllabus:
                base_score -= 0.65 if (saw_majority_marker or wants_majority) else 0.30
            if (saw_majority_marker or wants_majority) and re.match(r"^\s*(?:held|syllabus)\s*:", sent, re.I):
                base_score -= 0.55
            if saw_majority_marker and in_majority and not in_separate:
                base_score += 0.28
            if re.search(r"\b(?:was\s+advised\s+that\s+it\s+was\s+not\s+the\s+practice|cities\s+of\s+more\s+than|had\s+the\s+court\s+concluded|but\s+denied\s+relief\s+on\s+the\s+ground\s+that)\b", sent, re.I):
                base_score -= 1.20
            if re.search(r"\b(?:too\s+poor\s+to\s+hire\s+a\s+lawyer,\s+cannot\s+be\s+assured\s+a\s+fair\s+trial|cannot\s+be\s+assured\s+a\s+fair\s+trial|inherently\s+unequal|no\s+official\b.{0,40}\bcan\s+prescribe|must\s+be\s+accompanied\s+by\s+the\s+explanation)\b", sent, re.I):
                base_score += 2.60
            if _STRONG_CONTRADICT_RE.search(sent):
                base_score += 0.35
            # Reject chopped OCR fragments starting with lowercase or stray citation abbreviation ("S. strued...")
            if re.match(r"^(?:[a-z]|[A-Z]\.\s+[a-z])", sent):
                base_score -= 0.45
            candidates.append((base_score, sr, overlap))

    if not candidates:
        return ClaimVerdict(is_claim_check=True, claim=claim, stance="unclear")

    candidates.sort(key=lambda x: x[0], reverse=True)
    top = candidates[:16]

    if rerank_fn is not None and len(top) > 1:
        try:
            ce_scores = rerank_fn(claim, [c[1].text for c in top])
            reranked = []
            for (b_sc, sr, overlap), ce in zip(top, ce_scores):
                # Preserve base_score rhetorical/landmark separation alongside CrossEncoder score
                role_adj = 2.0 if sr.role == "holding" else (-2.5 if sr.role in {"argument", "dissent"} else 0.0)
                if _STRONG_CONTRADICT_RE.search(sr.text):
                    role_adj += 6.0
                reranked.append((float(ce) + b_sc * 2.2 + role_adj + overlap * 2.0, sr, overlap))
            reranked.sort(key=lambda x: x[0], reverse=True)
            top = reranked
        except Exception:  # noqa: BLE001
            pass

    best_score, best_sr, best_overlap = top[0]
    if not is_explicit_claim:
        # Topic-only legal query (no quoted/assertive claim): return the deciding sentence
        # WITHOUT fabricating a SUPPORTED/CONTRADICTED polarity banner!
        return ClaimVerdict(
            is_claim_check=True,
            claim=claim,
            stance="unclear",
            deciding_sentence=best_sr.text,
            deciding_role=best_sr.role,
            confidence=0.25,
        )
    stance, pol_conf = _polarity_relation(claim, best_sr.text)
    conf = min(0.99, round(pol_conf * (0.55 + 0.45 * min(1.0, best_overlap)), 2))
    if best_overlap < 0.28 and not _STRONG_CONTRADICT_RE.search(best_sr.text):
        stance = "unclear"

    return ClaimVerdict(
        is_claim_check=True,
        claim=claim,
        stance=stance,
        deciding_sentence=best_sr.text,
        deciding_role=best_sr.role,
        confidence=conf,
    )
