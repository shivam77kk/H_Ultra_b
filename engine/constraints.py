from __future__ import annotations

import re
from dataclasses import dataclass, field

_WORD_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", re.I)

_STOP = frozenset(
    {
        "the", "a", "an", "of", "for", "to", "in", "on", "at", "by", "from", "with", "that",
        "this", "these", "those", "it", "its", "or", "and", "only", "either", "both", "any",
        "some", "later", "single", "separate", "lines", "use", "give", "answer", "report",
        "cite", "not", "rather", "than", "substitute", "distinct", "does", "dont", "don't",
        "than", "was", "were", "are", "is", "as", "into", "over", "under", "about", "each",
    }
)

_NEG_CLAUSE_RE = re.compile(
    r"(?:\bnot\s+(?:only\s+)?(?:the|a|an)?\s*|\brather\s+than\s+(?:the|a|an)?\s*|"
    r"\bdon['’]t\s+(?:substitute|use|include|cite)\s+(?:the|a|an)?\s*|"
    r"\bdo\s+not\s+(?:substitute|use|include|cite)\s+(?:the|a|an)?\s*|"
    r"\bexcluding\s+(?:the|a|an)?\s*|\binstead\s+of\s+(?:the|a|an)?\s*|"
    r"\bas\s+distinct\s+from\s+(?:the|a|an)?\s*)"
    r"([a-z0-9][a-z0-9\s\-_./()]{2,52}?)(?=[,.;:?!)]|\s+(?:and|or|but|with|for|in|at|on|answer|use|give|cite)\b|$)",
    re.I,
)

_PRERELEASE_WORDS = ("release candidate", "prerelease", "pre-release", "preview", "alpha", "beta", "rc1", "rc2", "nightly", "dev build")
_PATCH_WORDS = ("patch release", "maintenance patch", "update release", "bugfix release", "later patch", "later maintenance")


@dataclass
class QueryConstraints:
    excluded_phrases: list[str] = field(default_factory=list)
    excluded_terms: set[str] = field(default_factory=set)
    wants_face_table: bool = False
    wants_overall: bool = False
    wants_front_matter: bool = False
    wants_initial_release: bool = False
    exclude_prerelease: bool = False
    exclude_patch: bool = False
    paired_targets: list[str] = field(default_factory=list)


def _terms(text: str) -> set[str]:
    return {t.lower() for t in _WORD_RE.findall(text) if len(t) >= 3 and t.lower() not in _STOP}


def extract_paired_targets(query: str) -> list[str]:
    """Detect two-target table extraction queries like 'give X and Y as of ...' or 'for A and for B'."""
    # Pattern 1: "give <target1> and <target2> (as of|in|at|as two|for)"
    m = re.search(
        r"\b(?:give|list|report|show|compare|return)\s+(?:the\s+)?(.{3,45}?)\s+and\s+(?:for\s+)?(?:the\s+)?(.{3,45}?)(?=\s+(?:as\s+of|at|in|from|as\s+two|on|using|for\s+each|label|report|answer|don['’]t)\b|[.,;?!]|$)",
        query,
        re.I,
    )
    if m:
        p1, p2 = m.group(1).strip(" ,"), m.group(2).strip(" ,")
        # Ignore generic sentence boilerplate like "both dates" or "the difference"
        if not re.search(r"\b(?:difference|both|newest|oldest|year|date|sentence|citation|answer)\b", f"{p1} {p2}", re.I):
            if len(_terms(p1)) >= 1 and len(_terms(p2)) >= 1:
                return [p1, p2]
    # Pattern 2: "counts? for X and for Y"
    m2 = re.search(r"\bfor\s+([A-Z][A-Za-z\s]{1,28})\s+and\s+(?:for\s+)?([A-Z][A-Za-z\s]{1,28})\b", query)
    if m2:
        return [m2.group(1).strip(), m2.group(2).strip()]
    return []


def parse_query_constraints(query: str) -> QueryConstraints:
    """Extract general positive anchors and negative exclusions from a query."""
    qc = QueryConstraints()
    q_low = query.lower()

    for m in _NEG_CLAUSE_RE.finditer(query):
        phrase = " ".join(m.group(1).split()).strip(" .;,()")
        if len(phrase) >= 3 and phrase.lower() not in {"only", "just", "merely"}:
            qc.excluded_phrases.append(phrase.lower())
            qc.excluded_terms.update(_terms(phrase))

    # Positive structural cues
    qc.wants_face_table = bool(re.search(r"\b(?:face\s+of\s+the\s+balance\s+sheet|balance\s+sheet\s+line|statements?\s+of\s+financial\s+position|balance\s+sheets?)\b", q_low))
    qc.wants_overall = bool(re.search(r"\b(?:overall|full\s+tournament|final\s+standings|country\s+row|state\s+rankings)\b", q_low))
    qc.wants_front_matter = bool(re.search(r"\bfront\s+matter\b", q_low))
    qc.wants_initial_release = bool(
        re.search(r"\b(?:first\s+released?|first\s+become\s+stable|first\s+ship(?:ped)?|initial\s+releases?|original\s+releases?|x\.y\.0|lts\s+series|feature\s+series|minor\s+series)\b", q_low)
    )
    qc.exclude_prerelease = bool(re.search(r"\bnot\s+[^.;,]{0,40}(?:prerelease|pre-release|release\s+candidate|preview|beta|alpha|rc)\b", q_low)) or (
        qc.wants_initial_release and "stable" in q_low
    )
    qc.exclude_patch = bool(re.search(r"\b(?:not|rather\s+than)\s+[^.;,]{0,40}(?:patch|maintenance|update\s+release)\b", q_low)) or (
        "x.y.0" in q_low
    )
    qc.paired_targets = extract_paired_targets(query)
    return qc


def constraint_score_adjustment(
    title: str,
    heading: str,
    content: str,
    constraints: QueryConstraints,
) -> float:
    """Adjust slice/doc score from parsed positive anchors & negative exclusions (general rules only)."""
    delta = 0.0
    th_low = f"{title} {heading}".lower()
    c_low = content[:1800].lower()
    both = f"{th_low}\n{c_low}"

    # 1. Explicit negative phrase / heading exclusions (strong penalty when heading/title matches!)
    for phrase in constraints.excluded_phrases:
        p_terms = _terms(phrase)
        if not p_terms:
            continue
        if phrase in th_low:
            delta -= 0.42
        elif p_terms.issubset(_terms(th_low)) and len(p_terms) >= 1:
            delta -= 0.30
        elif phrase in c_low and len(phrase) >= 6:
            # Lighter penalty when prose briefly mentions the excluded concept
            delta -= 0.14

    # 2. Face of balance sheet vs explanatory Note X
    if constraints.wants_face_table:
        if re.search(r"\b(?:consolidated\s+)?(?:balance\s+sheets?|statements?\s+of\s+financial\s+position)\b", th_low):
            delta += 0.24
        if re.search(r"\bnote\s+\d+\b|\bnotes?\s+to\s+(?:consolidated\s+)?financial\s+statements\b", th_low):
            delta -= 0.40

    # 3. Overall / final standings vs subgroup / sport-specific / reallocation
    if constraints.wants_overall:
        if re.search(r"\b(?:overall|final\s+standings|medal\s+table|ranking)\b", th_low):
            delta += 0.16
        if re.search(r"\b(?:group\s+[a-h]|group\s+stage|reallocation|qualifying|round\s+of)\b", th_low):
            delta -= 0.35

    # 4. Proceedings front matter
    if constraints.wants_front_matter:
        if "front matter" in both or re.search(r"\.0(?:/|\.pdf|$)", both):
            delta += 0.28

    # 5. Version/release series filtering (excludes RC/beta/alpha/preview & maintenance patches)
    if constraints.exclude_prerelease:
        if any(w in th_low for w in _PRERELEASE_WORDS) or re.search(r"\b\d+\.\d+(?:\.\d+)?(?:a|b|rc|alpha|beta|pre|dev)\d*\b", th_low):
            delta -= 0.48
        elif any(w in c_low[:300] for w in _PRERELEASE_WORDS):
            delta -= 0.25

    if constraints.exclude_patch:
        if any(w in th_low for w in _PATCH_WORDS):
            delta -= 0.35
        # Boost initial X.Y.0 / penalize patch X.Y.Z (Z > 0) in title/heading
        if re.search(r"\bv?\d+\.\d+\.0\b", th_low):
            delta += 0.25
        elif re.search(r"\bv?\d+\.\d+\.[1-9]\d*\b", th_low):
            delta -= 0.32

    return max(-0.85, min(0.65, delta))


_INSTRUCTION_TAIL_RE = re.compile(
    r"(?:\banswer\s+(?:in\s+\w+|supported\s+or\s+contradicted|yes\s+or\s+no)[^.?!]*|"
    r"\buse\s+the\s+[^.?!]+|"
    r"\bgive\s+(?:both\s+|the\s+|each\s+|that\s+)[^.?!]+|"
    r"\bquote\s+the\s+exact\s+sentence[^.?!]*|"
    r"\blabel\s+each\s+[^.?!]+|"
    r"\bcite\s+both\s+[^.?!]+|"
    r"\bdon['’]t\s+substitute[^.?!]*|"
    r"\bnot\s+(?:only\s+)?(?:a|an|the)\s+[^.?!,;]{2,45})",
    re.I,
)


def rewrite_search_query(query: str) -> str:
    """Strip verbose prompt instructions into crisp keywords for external search APIs (keeps original for ranking/verify)."""
    q = query.strip()
    # Keep quoted claim out of long search query so search engines find the cited document itself
    if re.search(r"\b(?:back(?:s|ed)?\s+the\s+claim|support(?:s)?\s+or\s+contradict|cites?\s+)", q, re.I):
        q = re.sub(r'["“][^"”]{20,}["”]', " ", q)
        q = re.sub(r"\b(?:a\s+(?:brief|filing)\s+cites?|for\s+this\s+claim\s*:?)\b", " ", q, flags=re.I)
    # Strip trailing formatting sentence after '?'
    q = re.sub(r"\?\s*(?:answer|give|use|quote|cite|label|report|list|state|explain|return|include|don['’]t)\b.*$", "", q, flags=re.I | re.S)
    q = _INSTRUCTION_TAIL_RE.sub(" ", q)
    # Remove filler lead-in words
    q = re.sub(r"^\s*(?:per|from|in|on|using|as\s+of)\s+", "", q, flags=re.I)
    q = re.sub(r"\b(?:what\s+(?:was|were|is|are|number\s+is\s+in|amount\s+is\s+on)|how\s+many|when\s+(?:were|did)|the\s+one\s+before\s+it)\b", " ", q, flags=re.I)
    q = re.sub(r"[?!]+", " ", q)
    q = re.sub(r"\s+", " ", q).strip(" ,;:-.")
    words = q.split()
    if len(words) > 14:
        words = words[:14]
    return " ".join(words) or query.strip()
