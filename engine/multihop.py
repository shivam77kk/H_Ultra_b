from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlsplit

from engine.clean import extract_links_with_context
from engine.llm import optional_llm_json
from engine.rank import tokenize_bm25
from engine.tokens import clip_chars
from engine.trust import mmr_diversify

_MULTIHOP_CUE_RE = re.compile(
    r"(?:\band\s+(?:how|what|when|who|where|which|the\s+year|the\s+difference)\b|"
    r"\bhow\s+old\s+was\s+.+?\s+when\b|"
    r"\bwhen\s+the\s+(?:person|founder|author|explorer|creator|namesake|architect|designer)\b|"
    r"\bnamed\s+(?:after|for)\b|\bnamesake\b|\bdesigned\s+(?:the|by)\b|\barchitect\b|"
    r"\bcompare\b|\bminus\b|\bdifference\s+between\b|\bseparate\b.{0,40}\byear)",
    re.I,
)
_TRAILING_INSTR_RE = re.compile(
    r"\?\s*(?:answer|give|use|quote|cite|label|report|list|state|explain|return|include|don['’]t)\b.*$",
    re.I | re.S,
)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "was", "were", "what", "when", "who",
        "whom", "which", "where", "how", "old", "give", "find", "both", "tell", "does", "did",
        "have", "has", "been", "into", "about", "located", "entirely", "within", "before", "after",
    }
)


@dataclass
class SubQuestion:
    label: str
    query: str
    key_terms: set[str] = field(default_factory=set)


@dataclass
class HopLink:
    url: str
    anchor: str
    from_url: str
    hop: int
    subq_idx: int
    score: float


def is_multihop_query(query: str) -> bool:
    # Strip trailing formatting instructions after '?' (e.g. "? Answer in millions.") before multi-question check!
    core = _TRAILING_INSTR_RE.sub("?", query).strip()
    if core.count("?") >= 2:
        return True
    # Two real questions separated by '?' (where the second clause is NOT a formatting command)
    if re.search(r"\?\s+\S", core):
        return True
    return bool(_MULTIHOP_CUE_RE.search(core))


def _key_terms(text: str) -> set[str]:
    return {t for t in tokenize_bm25(text) if len(t) >= 3 and t not in _STOPWORDS}


async def decompose_query(query: str) -> list[SubQuestion]:
    """Split a composite / multi-hop query into 2–4 crisp sub-questions (full non-LLM path)."""
    if not is_multihop_query(query):
        return [SubQuestion(label="main", query=query, key_terms=_key_terms(query))]

    # Optional LLM enhancement (behind ENABLE_LLM=1, fast Gemini Flash-Lite + 429 cooldown fallback)
    llm_res = await optional_llm_json(
        "Split the search query into 2 to 4 short, web-search-ready keyword sub-queries needed to retrieve every distinct entity, date, birth year, award year, founding year, or rule fact. Resolve obvious entity relationships ONLY when unambiguous in the question text; otherwise describe the entity cleanly for web search.",
        query,
        schema_hint='{"sub_questions": [{"label": "2-4 word label", "query": "concise search keywords"}]}',
    )
    if llm_res and isinstance(llm_res.get("sub_questions"), list):
        subs = []
        for item in llm_res["sub_questions"][:4]:
            if isinstance(item, dict) and item.get("query"):
                q = str(item["query"]).strip()
                subs.append(SubQuestion(label=str(item.get("label") or q[:24]), query=q, key_terms=_key_terms(q)))
        if len(subs) >= 2:
            return subs

    subs: list[SubQuestion] = []

    # Pattern A: "How old was X when <entity clause Y> was born/founded/died?"
    m_age = re.search(
        r"how\s+old\s+was\s+(?P<entity>[^?.,]+?)\s+when\s+(?P<clause>[^?.]+?)(?:\s+was\s+(?P<event>born|founded|created|built|established|elected|died))?(?:[?.]|$)",
        query,
        re.I,
    )
    if m_age:
        ent = m_age.group("entity").strip()
        clause = m_age.group("clause").strip()
        ev = (m_age.group("event") or "born").strip()
        subs.append(SubQuestion(label=f"{ent[:20]} founding", query=f"{ent} founded year", key_terms=_key_terms(ent) | {"founded", "founding", "established"}))
        # Split nested "person whom <description> is named after"
        m_named = re.search(r"whom\s+(?:the\s+)?(.+?)\s+(?:is|was)\s+named\s+after", clause, re.I)
        if m_named:
            desc = m_named.group(1).strip()
            subs.append(SubQuestion(label=clip_chars(desc, 22), query=f"{desc} named after", key_terms=_key_terms(desc) | {"river", "named", "explorer", "namesake"}))
            subs.append(SubQuestion(label=f"namesake {ev}", query=f"{desc} namesake {ev} year", key_terms=_key_terms(f"{desc} {ev} year")))
        else:
            subs.append(SubQuestion(label=clip_chars(clause, 22), query=f"{clause} {ev} year", key_terms=_key_terms(f"{clause} {ev}")))
        return subs

    # Pattern A2: "Who was X named for/after ... <second entity> dedication/launch/opening year"
    m_rel = re.search(
        r"^(?:who\s+was|which\s+[^?]+?\s+is|who\s+designed)\s+(?P<subj>[^?,]+?)"
        r"(?:\s+named\s+(?:for|after)|,\s+as\s+distinct\s+from|\?)",
        query,
        re.I,
    )
    if m_rel:
        subj = m_rel.group("subj").strip()
        subs.append(SubQuestion(label=clip_chars(subj, 22), query=subj, key_terms=_key_terms(subj)))
        # Capture any secondary landmark/entity event mentioned in a later clause/sentence
        m_ev2 = re.search(
            r"(?:separate\s+that\s+birth\s+year\s+from\s+(?:the\s+)?|give\s+[^?.]+?,\s+(?:the\s+)?(?:year\s+(?:the\s+)?)?)"
            r"([A-Z][^?.]+?(?:launch|opening|opened|dedication|founded|built|completed|year))",
            query,
        )
        if m_ev2:
            ev2 = m_ev2.group(1).strip(" ,.")
            subs.append(SubQuestion(label=clip_chars(ev2, 22), query=ev2, key_terms=_key_terms(ev2)))
        # Also pull explicit namesake/architect/designer biography hop marker
        if re.search(r"\b(?:birth\s+year|born)\b", query, re.I):
            role_word = "architect" if "architect" in query.lower() else ("designer" if "designed" in query.lower() else "namesake")
            subs.append(SubQuestion(label=f"{role_word} birth year", query=f"{subj} {role_word} born year", key_terms=_key_terms(f"{subj} {role_word} born year")))
        if len(subs) >= 2:
            return subs[:4]

    # Pattern B: "A ... edition before ..." / newest + prior edition
    if re.search(r"\b(?:edition\s+before|previous\s+edition|prior\s+edition)\b", query, re.I):
        core = re.sub(r"\band\s+how\s+many.+", "", query, flags=re.I).strip(" ?.,")
        core = re.sub(r"\b(?:at\s+the\s+most\s+recent|newest|latest)\b", "", core, flags=re.I).strip()
        subs.append(SubQuestion(label="latest edition", query=f"{core} latest proceedings front matter", key_terms=_key_terms(core) | {"accepted", "papers", "front", "matter"}))
        subs.append(SubQuestion(label="prior edition", query=f"{core} previous year proceedings front matter", key_terms=_key_terms(core) | {"accepted", "papers", "previous", "proceedings"}))
        return subs

    # Pattern C: Multiple sentences / questions separated by "?" or " and <wh-word>"
    parts = [p.strip(" .") for p in re.split(r"\?\s+|\s+and\s+(?=(?:how|what|when|who|where|which)\b)", query, flags=re.I) if len(p.strip()) >= 8]
    # Drop trailing pure formatting instructions ("Give the explorer's name...")
    cleaned_parts = [p for p in parts if not re.match(r"^(?:give|list|cite|include|answer|state|explain)\s+(?:the|both|each|his|her)\b", p, re.I)]
    if len(cleaned_parts) >= 2:
        for idx, p in enumerate(cleaned_parts[:4]):
            subs.append(SubQuestion(label=f"part {idx+1}", query=p, key_terms=_key_terms(p)))
        return subs

    # Pattern D: comma/semicolon clauses with "and"
    clauses = [c.strip() for c in re.split(r";|\s+and\s+", query) if len(c.strip()) >= 12]
    if len(clauses) >= 2:
        for idx, c in enumerate(clauses[:3]):
            subs.append(SubQuestion(label=f"clause {idx+1}", query=c, key_terms=_key_terms(c)))
        return subs

    return [SubQuestion(label="main", query=query, key_terms=_key_terms(query))]


def pick_hop_links(
    html: str,
    from_url: str,
    sub_questions: list[SubQuestion],
    already_seen: set[str],
    *,
    hop: int,
    max_links: int = 3,
    allow_cross_host: bool = True,
) -> list[HopLink]:
    """Score outbound links by anchor + context match against sub-questions."""
    links = extract_links_with_context(html, from_url, max_links=80)
    base_host = (urlsplit(from_url).hostname or "").lower()
    scored: list[HopLink] = []
    for lnk in links:
        u = lnk["url"]
        if u in already_seen:
            continue
        if not allow_cross_host and (urlsplit(u).hostname or "").lower() != base_host:
            continue
        blob_terms = _key_terms(f"{lnk['anchor']} {lnk['context']} {u.replace('/', ' ').replace('_', ' ')}")
        if not blob_terms:
            continue
        best_s = 0.0
        best_idx = 0
        for idx, sq in enumerate(sub_questions):
            if not sq.key_terms:
                continue
            ov = len(sq.key_terms & blob_terms) / max(1, len(sq.key_terms))
            if ov > best_s:
                best_s = ov
                best_idx = idx
        # Also boost explicit namesake / biography / founding / proceedings / amendment anchors
        if re.search(r"\b(?:born|founded|explorer|namesake|amendment|proceedings|front\s*matter|updated)\b", f"{lnk['anchor']} {lnk['context']}", re.I):
            best_s += 0.20
        if best_s >= 0.28:
            scored.append(
                HopLink(url=u, anchor=lnk["anchor"], from_url=from_url, hop=hop, subq_idx=best_idx, score=best_s)
            )
    scored.sort(key=lambda x: x.score, reverse=True)
    return scored[:max_links]


def select_covering_set(
    docs: list[dict],
    base_scores: list[float],
    sub_questions: list[SubQuestion],
    max_results: int = 5,
) -> tuple[list[int], dict[int, str], list[dict]]:
    """Select a diverse MMR set covering every sub-question, keeping each fact tied to its URL/date."""
    n = len(docs)
    if n == 0:
        return [], {}, []
    if len(sub_questions) <= 1:
        order = list(range(n))
        rel = {i: base_scores[i] for i in order}
        chosen = mmr_diversify(order, rel, [d.get("text", "") for d in docs], k=min(max_results, n), lambda_param=0.78)
        return chosen, {}, []

    # Score coverage matrix docs x sub_questions
    coverage: list[list[float]] = []
    for d in docs:
        toks = _key_terms(f"{d.get('title', '')} {d.get('text', '')}")
        row = []
        for sq in sub_questions:
            if not sq.key_terms:
                row.append(0.0)
            else:
                row.append(len(sq.key_terms & toks) / len(sq.key_terms))
        coverage.append(row)

    selected: list[int] = []
    labels: dict[int, str] = {}
    coverage_report: list[dict] = []

    # Step 1: guarantee best distinct backing page for each sub-question
    for s_idx, sq in enumerate(sub_questions):
        best_i: Optional[int] = None
        best_val = -1e9
        for i in range(n):
            cov = coverage[i][s_idx]
            val = cov * 1.4 + base_scores[i] * 0.45 + (0.05 if i not in selected else -0.35)
            if cov >= 0.15 and val > best_val:
                best_val = val
                best_i = i
        if best_i is not None:
            if best_i not in selected:
                selected.append(best_i)
                labels[best_i] = f"covers: {sq.label}"
            else:
                prev = labels.get(best_i, "")
                labels[best_i] = f"{prev}; {sq.label}" if prev else f"covers: {sq.label}"
            coverage_report.append(
                {
                    "sub_question": sq.query,
                    "label": sq.label,
                    "url": docs[best_i].get("url", ""),
                    "title": docs[best_i].get("title", ""),
                    "date": docs[best_i].get("date"),
                    "score": round(coverage[best_i][s_idx], 3),
                }
            )
        else:
            coverage_report.append(
                {"sub_question": sq.query, "label": sq.label, "url": None, "title": "", "date": None, "score": 0.0}
            )

    # Step 2: fill remaining slots with MMR diversity (stop padding after full sub-question coverage)
    all_covered = bool(coverage_report) and all(c["score"] >= 0.15 for c in coverage_report)
    if all_covered:
        cap = min(len(selected) + 1, max(max_results, len(selected)), 10, n)
    else:
        cap = min(max(max_results, len(selected)), 10, n)
    remaining = [i for i in range(n) if i not in selected]
    if remaining and len(selected) < cap:
        rel = {i: base_scores[i] for i in remaining}
        extras = mmr_diversify(remaining, rel, [d.get("text", "") for d in docs], k=cap - len(selected), lambda_param=0.72)
        selected.extend(extras)

    return selected, labels, coverage_report
