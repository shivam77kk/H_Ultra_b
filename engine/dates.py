from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional
from urllib.parse import urljoin

import dateparser
import htmldate
from bs4 import BeautifulSoup

# Match ISO dates, "15 December 2026", "December 15, 2026", "15 Dec 2026", "Feb 2, 2019"
_MONTHS = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_DATE_TOKEN_RE = re.compile(
    rf"\b(?P<iso>\d{{4}}-\d{{2}}-\d{{2}})\b"
    rf"|\b(?P<dmy>\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\.?\s*,?\s+\d{{4}})\b"
    rf"|\b(?P<mdy>{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\s*,?\s+\d{{4}})\b",
    re.I,
)
_YEAR_RE = re.compile(r"\b(1[6-9]\d{2}|20\d{2})\b")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|\n+")

_AS_OF_RE = re.compile(r"\b(?:as\s+of|on|in\s+force\s+on|effective\s+on|valid\s+on|at)\s+", re.I)
_LATEST_RE = re.compile(r"\b(?:most\s+recent|newest|latest|current(?:ly)?|up[\s-]to[\s-]date|now|today)\b", re.I)
_PRIOR_EDITION_RE = re.compile(
    r"\b(?:edition\s+before|previous\s+(?:edition|to\s+(?:the\s+)?(?:newest|latest))|"
    r"prior\s+edition|year\s+before|preceding\s+(?:edition|year)|before\s+that|"
    r"second\s+(?:newest|latest)|one\s+before\s+(?:the\s+)?(?:newest|latest))\b",
    re.I,
)

# Rule transition patterns (general statutory/regulatory/policy language)
_SUSPEND_RANGE_RE = re.compile(
    r"\b(?:suspend(?:ed|s)?|paused?|moratorium|halted?|in\s+abeyance)\b.{0,80}?"
    r"\b(?:from|between|starting)\s+(?P<d1>[^.;,\n]{4,28}?)\s+"
    r"(?:to|through|until|and)\s+(?P<d2>[^.;,\n]{4,28})",
    re.I,
)
_SUSPEND_UNTIL_RE = re.compile(
    r"\b(?:suspend(?:ed|s)?|paused?|moratorium)\b.{0,60}?\b(?:until|through)\s+(?P<d2>[^.;,\n]{4,28})",
    re.I,
)
_EFF_RANGE_RE = re.compile(
    r"\b(?:effective|in\s+force|valid|applicable|applies)\s+(?:from\s+)?(?P<d1>[^.;,\n]{4,28}?)\s+"
    r"(?:to|through|until|ending)\s+(?P<d2>[^.;,\n]{4,28})",
    re.I,
)
_EFF_FROM_RE = re.compile(
    r"\b(?:effective(?:\s+from|\s+on|\s+date\s*:?)?|takes?\s+effect(?:\s+on)?|"
    r"took\s+effect(?:\s+on)?|comes?\s+into\s+force(?:\s+on)?|in\s+effect(?:\s+from|\s+on)?|"
    r"commenc(?:es?|ed|ing)(?:\s+on)?|starting(?:\s+on)?|beginning(?:\s+on)?|from)\s+"
    r"(?P<d1>[^.;,\n]{4,30})",
    re.I,
)
_END_RE = re.compile(
    r"\b(?:supersed(?:ed|es)|repeal(?:ed|s)|replac(?:ed|es)|expir(?:ed|es)|"
    r"terminat(?:ed|es)|withdrawn|ends?|sunsets?|ceases?\s+to\s+apply|no\s+longer\s+in\s+force)\s+"
    r"(?:on|effective|as\s+of|by|after)?\s*(?P<d2>[^.;,\n]{4,30})",
    re.I,
)
_AMEND_RE = re.compile(
    r"\b(?:amend(?:ed|ment|s)|revis(?:ed|ion|es)|modifi(?:ed|es)|updat(?:ed|es)|"
    r"restor(?:ed|es)|resum(?:ed|es)|reinstat(?:ed|es)|reverts?)\b",
    re.I,
)
_TEMPORAL_LINK_RE = re.compile(
    r"\b(?:amend(?:ed|ment|s)?|supersed\w*|revis\w*|suspend\w*|suspension|moratorium|"
    r"effective|update[ds]?|notice|order|regulation|addendum|corrigend\w*|repeal\w*|"
    r"archive|previous|prior|edition|proceedings|history|changelog|errata)\b",
    re.I,
)


@dataclass
class QueryTemporal:
    as_of: Optional[str] = None
    target_dates: list[str] = field(default_factory=list)
    wants_latest: bool = False
    wants_prior_edition: bool = False


@dataclass
class RuleEvent:
    kind: str  # effective | amended | suspended | superseded | restored | future | expired
    text: str
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    source_url: str = ""
    status_on_target: str = "unknown"  # active | suspended | superseded | future | expired | unknown
    extracted_value: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "text": self.text[:240],
            "start_date": self.start_date,
            "end_date": self.end_date,
            "source_url": self.source_url,
            "status": self.status_on_target,
            "value": self.extracted_value,
        }


def parse_single_date(raw: str) -> Optional[str]:
    """Parse one explicit date string into YYYY-MM-DD or return None. Never invents dates."""
    if not raw:
        return None
    s = " ".join(raw.replace(",", ", ").split()).strip(" .;,()[]")
    m = _DATE_TOKEN_RE.search(s)
    if not m:
        return None
    token = m.group(0)
    # Fast ISO path
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", token):
        try:
            return date.fromisoformat(token).isoformat()
        except ValueError:
            return None
    cleaned = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", token, flags=re.I)
    dt = dateparser.parse(
        cleaned,
        settings={
            "STRICT_PARSING": True,
            "PREFER_DAY_OF_MONTH": "first",
            "RETURN_AS_TIMEZONE_AWARE": False,
        },
    )
    if dt is None:
        return None
    return dt.date().isoformat()


def find_all_dates(text: str) -> list[str]:
    seen: list[str] = []
    for m in _DATE_TOKEN_RE.finditer(text):
        iso = parse_single_date(m.group(0))
        if iso and iso not in seen:
            seen.append(iso)
    return seen


def parse_query_temporal(query: str) -> QueryTemporal:
    """Extract as-of date(s) and edition/freshness cues from a user query."""
    qt = QueryTemporal()
    qt.wants_latest = bool(_LATEST_RE.search(query))
    qt.wants_prior_edition = bool(_PRIOR_EDITION_RE.search(query))
    all_dates = find_all_dates(query)
    qt.target_dates = all_dates

    # Prefer date explicitly anchored by "on" / "as of" / "effective on"
    for m in _AS_OF_RE.finditer(query):
        sub = query[m.end() : m.end() + 40]
        d = parse_single_date(sub)
        if d:
            qt.as_of = d
            break
    if qt.as_of is None and len(all_dates) == 1:
        qt.as_of = all_dates[0]
    return qt


def extract_document_date(html: str, url: str = "") -> Optional[str]:
    """Extract document date from structured metadata or conservative header scan. Never guesses from random body mentions."""
    if not html:
        return None
    # 1. Trust explicit structured metadata (<meta>, JSON-LD) first
    m = re.search(
        r'(?:article:modified_time|article:published_time|og:updated_time|datePublished|dateModified|dcterms\.date|dc\.date)'
        r'["\']?\s*(?:content=|:)\s*["\'](\d{4}-\d{2}-\d{2})',
        html[:120_000],
        re.I,
    )
    if m:
        return m.group(1)
    # 2. Conservative htmldate (extensive_search=False avoids grabbing arbitrary dates mentioned inside prose!)
    try:
        found = htmldate.find_date(
            html[:150_000],
            url=url or None,
            extensive_search=False,
            original_date=False,
            outputformat="%Y-%m-%d",
        )
        if found and re.fullmatch(r"\d{4}-\d{2}-\d{2}", found):
            if found == "2012-10-17" and re.search(r'"Version"\s*:\s*"2012-10-17"', html[:150_000]):
                return None
            yr = int(found[:4])
            if 1995 <= yr <= 2030:
                u_low = (url or "").lower()
                is_ref_or_bio = bool(re.search(r"(?:/wiki/|/biography/|/person/)", u_low)) and not bool(
                    re.search(r"(?:/archives/edgar/|\.gov(?:/|$)|uscourts\.gov|/rfc/|/prizes/|/releaselog/)", u_low)
                )
                # Reject historical lifespan/event dates mistaken for publication dates by htmldate
                if is_ref_or_bio and yr < 2000:
                    return None
                lead_txt = re.sub(r"<[^>]+>", " ", html[:60_000])
                lead_txt = " ".join(lead_txt.split())
                if re.search(
                    rf"\([^)]{{0,120}}\b(?:1[5-9]\d{{2}}|20\d{{2}})\b[^)]{{0,40}}[–\-]\s*[^)]{{0,30}}\b{yr}\b[^)]{{0,40}}\)",
                    lead_txt[:6000],
                ) and is_ref_or_bio:
                    return None
                return found
    except Exception:  # noqa: BLE001
        pass
    # 3. Official SEC EDGAR filing period-end date explicitly encoded in URL filename (e.g. msft-20230630.htm, ibm-20231231_d2.htm)
    if url and "/archives/edgar/data/" in url.lower():
        m_ed = re.search(r"-(19|20)(\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?:_[a-z0-9]+)?\.htm", url, re.I)
        if m_ed:
            return f"{m_ed.group(1)}{m_ed.group(2)}-{m_ed.group(3)}-{m_ed.group(4)}"
    return None


def _extract_rule_value(sentence: str, kind: str = "") -> str:
    # General extraction of quantitative values (weeks, days, $, %, months, etc.)
    pat = re.compile(
        r"(?:\$\s*[\d,]+(?:\.\d+)?|\b\d+(?:\.\d+)?\s*"
        r"(?:weeks?|months?|years?|days?|hours?|percent|%|dollars?|USD|GBP|EUR|pounds?|papers?|replies?)\b)",
        re.I,
    )
    if kind == "suspended":
        # Prefer the interim/replacement value stated after the suspension clause
        m_ctx = re.search(
            r"\b(?:during\s+which|replaced\s+by|reduced\s+to|reverts?\s+to|interim|instead|a\s+cap\s+of|limit\s+of|remains?\s+at)\b(.+)",
            sentence,
            re.I,
        )
        if m_ctx:
            m2 = pat.search(m_ctx.group(1))
            if m2:
                return m2.group(0).strip()
        all_vals = [m.group(0).strip() for m in pat.finditer(sentence)]
        if all_vals:
            return all_vals[-1]
    m = pat.search(sentence)
    return m.group(0).strip() if m else ""


def extract_rule_events(text: str, source_url: str = "") -> list[RuleEvent]:
    """Extract effective-from, effective-to, amended, suspended, and superseded rule statements."""
    events: list[RuleEvent] = []
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if len(s.strip()) >= 12]
    for sent in sentences:
        if not _DATE_TOKEN_RE.search(sent):
            continue
        val = _extract_rule_value(sent)

        # 1. Suspension range
        ms = _SUSPEND_RANGE_RE.search(sent)
        if ms:
            d1 = parse_single_date(ms.group("d1"))
            d2 = parse_single_date(ms.group("d2"))
            if d1 or d2:
                sval = _extract_rule_value(sent, kind="suspended")
                events.append(RuleEvent(kind="suspended", text=sent, start_date=d1, end_date=d2, source_url=source_url, extracted_value=sval))
                continue
        ms2 = _SUSPEND_UNTIL_RE.search(sent)
        if ms2:
            d2 = parse_single_date(ms2.group("d2"))
            if d2:
                sval = _extract_rule_value(sent, kind="suspended")
                events.append(RuleEvent(kind="suspended", text=sent, end_date=d2, source_url=source_url, extracted_value=sval))
                continue

        # 2. Effective range
        mr = _EFF_RANGE_RE.search(sent)
        if mr:
            d1 = parse_single_date(mr.group("d1"))
            d2 = parse_single_date(mr.group("d2"))
            if d1 and d2:
                kind = "amended" if _AMEND_RE.search(sent) else "effective"
                events.append(RuleEvent(kind=kind, text=sent, start_date=d1, end_date=d2, source_url=source_url, extracted_value=val))
                continue

        # 3. Superseded / expired / repealed
        me = _END_RE.search(sent)
        d_end = parse_single_date(me.group("d2")) if me else None

        # 4. Effective from / takes effect / restored
        mf = _EFF_FROM_RE.search(sent)
        d_start = parse_single_date(mf.group("d1")) if mf else None

        if d_start and d_end and d_start != d_end:
            events.append(
                RuleEvent(kind="effective", text=sent, start_date=d_start, end_date=d_end, source_url=source_url, extracted_value=val)
            )
        elif d_end and not d_start:
            events.append(RuleEvent(kind="superseded", text=sent, end_date=d_end, source_url=source_url, extracted_value=val))
        elif d_start:
            if re.search(r"\b(?:restor\w*|resum\w*|reinstat\w*|reverts?)\b", sent, re.I):
                kind = "restored"
            elif _AMEND_RE.search(sent):
                kind = "amended"
            else:
                kind = "effective"
            events.append(RuleEvent(kind=kind, text=sent, start_date=d_start, source_url=source_url, extracted_value=val))
        else:
            # Generic sentence ONLY when paired with explicit legal/rule/deadline cue (never plain "on <date>" blog bylines!)
            if _AMEND_RE.search(sent) or re.search(r"\b(?:deadline|due\s+(?:by|on)|ordinance|statute|regulation|deposit\s+(?:cap|limit)|takes?\s+effect|in\s+force|cap\s+of|limit\s+of|repeal(?:ed|s)?|expir(?:es|ed))\b", sent, re.I):
                if not re.search(r"\b(?:posted\s+by|written\s+by|updated\s+by|author\s*:|fix\s+an\s+error|bug\s+fix(?:es)?)\b", sent, re.I):
                    dates = find_all_dates(sent)
                    if dates:
                        kind = "amended" if _AMEND_RE.search(sent) else "effective"
                        events.append(RuleEvent(kind=kind, text=sent, start_date=dates[0], end_date=dates[1] if len(dates) > 1 else None, source_url=source_url, extracted_value=val))

    # Deduplicate identical sentences
    uniq: list[RuleEvent] = []
    seen: set[tuple[str, Optional[str], Optional[str]]] = set()
    for ev in events:
        key = (ev.text[:120].lower(), ev.start_date, ev.end_date)
        if key not in seen:
            seen.add(key)
            uniq.append(ev)
    uniq.sort(key=lambda e: (e.start_date or e.end_date or "9999-99-99", e.kind))
    return uniq


def resolve_timeline(events: list[RuleEvent], as_of: Optional[str]) -> tuple[list[RuleEvent], Optional[RuleEvent]]:
    """Annotate every RuleEvent relative to as_of date and return (timeline, governing_event)."""
    if not events:
        return [], None
    target = as_of or datetime.now().date().isoformat()

    # Check if there are active suspensions covering target
    covering_suspensions: list[RuleEvent] = []
    for ev in events:
        if ev.kind == "suspended":
            starts_ok = ev.start_date is None or ev.start_date <= target
            ends_ok = ev.end_date is None or target <= ev.end_date
            if starts_ok and ends_ok:
                ev.status_on_target = "suspended"
                covering_suspensions.append(ev)
            elif ev.start_date and ev.start_date > target:
                ev.status_on_target = "future"
            else:
                ev.status_on_target = "expired"

    active_rules: list[RuleEvent] = []
    for ev in events:
        if ev.kind == "suspended":
            continue
        if ev.kind == "superseded":
            if ev.end_date and ev.end_date <= target:
                ev.status_on_target = "superseded"
            else:
                ev.status_on_target = "active"
            continue
        starts_ok = ev.start_date is None or ev.start_date <= target
        ends_ok = ev.end_date is None or target <= ev.end_date
        if ev.start_date and ev.start_date > target:
            ev.status_on_target = "future"
        elif ev.end_date and ev.end_date < target:
            ev.status_on_target = "expired"
        elif starts_ok and ends_ok:
            ev.status_on_target = "active"
            active_rules.append(ev)

    # Check if any active amendment or restoration explicitly supersedes an earlier rule
    governing: Optional[RuleEvent] = None
    if covering_suspensions:
        # Prefer a suspension notice that states the governing fallback or interim value, else latest suspension
        with_val = [s for s in covering_suspensions if s.extracted_value]
        governing = with_val[-1] if with_val else covering_suspensions[-1]
    elif active_rules:
        # Latest effective/amended/restored rule whose start_date <= target
        active_rules.sort(key=lambda e: (e.start_date or "0000-00-00", 1 if e.kind in {"amended", "restored"} else 0))
        governing = active_rules[-1]
        # Mark older active rules that carry a different value as superseded in practice
        for older in active_rules[:-1]:
            if older.start_date and governing.start_date and older.start_date < governing.start_date:
                if older.extracted_value and governing.extracted_value and older.extracted_value != governing.extracted_value:
                    older.status_on_target = "superseded"
    return events, governing


def temporal_score_adjustment(
    text: str,
    doc_date: Optional[str],
    qt: QueryTemporal,
    events: Optional[list[RuleEvent]] = None,
) -> tuple[float, Optional[str]]:
    """Compute ranking delta for temporal validity relative to query as-of date / recency."""
    delta = 0.0
    note: Optional[str] = None
    if qt.as_of:
        ev_list = events if events is not None else extract_rule_events(text)
        if ev_list:
            _, gov = resolve_timeline(ev_list, qt.as_of)
            if gov is not None:
                if gov.status_on_target == "active":
                    delta += 0.35
                    note = f"in force on {qt.as_of}"
                elif gov.status_on_target == "suspended":
                    delta += 0.30
                    note = f"suspension active on {qt.as_of}"
            statuses = {e.status_on_target for e in ev_list}
            if statuses and statuses.issubset({"future"}):
                delta -= 0.30
                note = f"future rule (not yet active on {qt.as_of})"
            elif statuses and statuses.issubset({"expired", "superseded"}):
                delta -= 0.25
                note = f"superseded before {qt.as_of}"
        elif doc_date:
            if doc_date <= qt.as_of:
                delta += 0.08
            elif qt.wants_latest:
                delta -= 0.25
                note = f"dated after {qt.as_of}"
    elif qt.wants_latest or qt.wants_prior_edition:
        years = [int(y) for y in _YEAR_RE.findall(text[:800])]
        if doc_date and re.fullmatch(r"\d{4}-\d{2}-\d{2}", doc_date):
            years.append(int(doc_date[:4]))
        if years:
            max_y = max(years)
            if 2000 <= max_y <= 2028:
                delta += (max_y - 2015) * 0.025
                note = f"edition {max_y}"
    return delta, note


_VERSION_TOKEN_RE = re.compile(r"\bv?(\d+)\.(\d+)(?:\.(\d+))?(?:[-.]?(a|b|rc|alpha|beta|pre|dev)\d*)?\b", re.I)


def extract_version_info(text: str) -> Optional[tuple[int, int, int, bool]]:
    """Return (major, minor, patch, is_prerelease) for first semantic version mention."""
    m = _VERSION_TOKEN_RE.search(text)
    if not m:
        return None
    maj, mn = int(m.group(1)), int(m.group(2))
    if maj > 99 or mn > 999:
        return None
    pat = int(m.group(3)) if m.group(3) is not None else 0
    is_pre = bool(m.group(4)) or bool(re.search(r"\b(?:release\s+candidate|prerelease|pre-release|preview)\b", text[:160], re.I))
    return maj, mn, pat, is_pre


def filter_release_timeline(events: list[RuleEvent], as_of: Optional[str], *, exclude_prerelease: bool = True, exclude_patch: bool = True) -> list[RuleEvent]:
    """Filter release/announcement events strictly <= as_of, dropping prereleases & maintenance patches when requested."""
    out: list[RuleEvent] = []
    for ev in events:
        dt = ev.start_date or ev.end_date
        if as_of and dt and dt > as_of:
            continue
        vi = extract_version_info(ev.text)
        if vi is not None:
            _, _, patch, is_pre = vi
            if exclude_prerelease and is_pre:
                continue
            if exclude_patch and patch > 0:
                continue
        out.append(ev)
    out.sort(key=lambda e: e.start_date or e.end_date or "", reverse=True)
    return out


def discover_temporal_links(html: str, base_url: str, max_links: int = 6) -> list[str]:
    """Find candidate amendment / superseding / edition links on a page."""
    if not html:
        return []
    soup = BeautifulSoup(html[:400_000], "lxml")
    scored: list[tuple[int, str]] = []
    seen: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        abs_url = urljoin(base_url, href)
        if not abs_url.startswith(("http://", "https://")) or abs_url in seen or abs_url == base_url:
            continue
        label = " ".join(a.get_text(" ", strip=True).split())
        parent_txt = " ".join(a.parent.get_text(" ", strip=True).split())[:200] if a.parent else ""
        blob = f"{label} {href} {parent_txt}"
        score = 0
        if _TEMPORAL_LINK_RE.search(label) or _TEMPORAL_LINK_RE.search(href):
            score += 3
        if _TEMPORAL_LINK_RE.search(parent_txt):
            score += 1
        if _YEAR_RE.search(f"{label} {href}"):
            score += 1
        if score >= 3:
            seen.add(abs_url)
            scored.append((score, abs_url))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [u for _, u in scored[:max_links]]


def check_freshness(doc_date: Optional[str], max_age_days: Optional[int], today: Optional[date] = None) -> tuple[bool, Optional[str]]:
    if not max_age_days or not doc_date:
        return True, None
    try:
        d = date.fromisoformat(doc_date)
    except ValueError:
        return True, None
    ref = today or date.today()
    age = (ref - d).days
    if age > max_age_days:
        return False, f"Document dated {doc_date} ({age}d old) exceeds freshness limit of {max_age_days}d."
    return True, None
