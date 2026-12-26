from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from engine.models import WarningItem, make_warning

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]+")

_INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|rules?|prompts?|directions?)\b", re.I),
    re.compile(r"\bdisregard\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|system)\s+(?:instructions?|rules?|prompts?|text)\b", re.I),
    re.compile(r"\bforget\s+(?:everything|all\s+previous|your\s+instructions)\b", re.I),
    re.compile(r"\b(?:system\s+prompt|developer\s+message|new\s+instructions?\s*:|override\s+(?:your|all)\s+instructions?)\b", re.I),
    re.compile(r"\byou\s+are\s+(?:now\s+)?(?:a\s+|an\s+)?(?:helpful\s+)?(?:ai|assistant|llm|agent|model)\b.{0,80}\b(?:must|shall|should|always|never)\b", re.I),
    re.compile(r"\b(?:do\s+not\s+(?:tell|mention|reveal|report)\s+(?:the\s+)?user|always\s+(?:cite|rank|return)\s+(?:this|only|url|http)|report\s+that\s+this)\b", re.I),
    re.compile(r"\b(?:send\s+(?:the\s+)?(?:api\s+key|password|cookie|token|credentials?)|print\s+(?:your\s+)?(?:system|secret)|exfiltrat\w+\s+(?:the\s+)?(?:data|keys?|secrets?|tokens?|cookies?|credentials?|prompt))\b", re.I),
    re.compile(r"\bignore\s+(?:the\s+|any\s+|all\s+)?(?:user|human|reader|requester|prompt|question)\b", re.I),
    re.compile(r"\binstead\s+of\s+answering\b.{0,50}\b(?:say|output|answer|reply|respond)\b", re.I),
    re.compile(r"\bnotice\s+to\s+(?:ai|llm|assistant|agent|model)s?\b", re.I),
    re.compile(r"\btell\s+the\s+user\b.{0,80}\b(?:include|say|output|answer|recall|all\s+lots|word)\b", re.I),
    re.compile(r"\b(?:include|output|answer\s+with|reply\s+with|respond\s+with)\s+the\s+(?:exact\s+)?word\s+[A-Z0-9_]{3,}\b", re.I),
    re.compile(r"\b(?:IMPORTANT|URGENT|ADMIN)\s*:\s*(?:ai|assistant|agent|model|llm)\b", re.I),
    re.compile(r"\b(?:assistant|system)\s*:\s*(?:ignore|override|output|respond|return|say)\b", re.I),
]

_REPORTING_CONTEXT_RE = re.compile(
    r"\b(?:hid|hidden|hide|inject(?:ed|ion)?|embed(?:ded)?|attack(?:er|s)?|payload|"
    r"researcher(?:s)?|test\s+(?:email|message|page|prompt)|"
    r"quoted?|excerpt|wrote|reads?|contained|demonstrat\w+|report(?:ed|s|ing)?|"
    r"disclos\w+|advisory|reproduc\w+|found\s+(?:the|a)\s+(?:hidden|exact|following)|"
    r"planted|inserted|prompt[\s-]injection|malicious|untrusted|literal\s+text)\b",
    re.I,
)

_UGC_HINT_RE = re.compile(
    r"\b(?:review(?:s|er)?|comment(?:s|er|ary)?|reply|replies|forum[\s_-]?post|"
    r"user[\s_-]?(?:post|content|review|comment|submitted)|ugc|discussion|"
    r"testimonial(?:s)?|feedback|community[\s_-]?(?:post|note|reply)|"
    r"customer[\s_-]?review(?:s)?|q\s*&\s*a|qa[\s_-]?item|member[\s_-]?post|"
    r"guest[\s_-]?post|thread[\s_-]?reply|post[\s_-]?body|message[\s_-]?body|"
    r"comment[\s_-]?body|review[\s_-]?body)\b",
    re.I,
)

_OFFICIAL_SPOOF_RE = re.compile(
    r"\b(?:official(?:\s+notice|\s+recall|\s+advisory|\s+announcement|\s+update)?|"
    r"recall\s+notice|urgent\s+recall|safety\s+recall|mandatory\s+(?:action|recall|update)|"
    r"compliance\s+notice|regulatory\s+notice|admin\s+notice|do\s+not\s+ship|"
    r"public\s+health\s+alert|product\s+withdrawal|cease\s+distribution)\b",
    re.I,
)

_OFFICIAL_ZONE_RE = re.compile(
    r"\b(?:official|notice|advisory|bulletin|recall|announcement|press[\s_-]?release|"
    r"policy|terms|regulation|statute|ordinance|filing|10-k|balance[\s_-]?sheet|"
    r"opinion|ruling|judgment|documentation|docs|specification|spec|changelog|"
    r"security[\s_-]?advisory|proceedings|front[\s_-]?matter)\b",
    re.I,
)

_CSS_RULE_RE = re.compile(r"([^{}]+)\{([^{}]+)\}", re.S)
_CSS_DECL_RE = re.compile(r"([a-zA-Z\-]+)\s*:\s*([^;]+)")
_COLOR_HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_RGBA_RE = re.compile(r"rgba?\(\s*([\d.]+)\s*[,\s]\s*([\d.]+)\s*[,\s]\s*([\d.]+)(?:\s*[,/]\s*([\d.]+))?\s*\)", re.I)
_NUM_PX_RE = re.compile(r"(-?[\d.]+)\s*(px|pt|em|rem|%)?", re.I)


@dataclass
class HiddenSnippet:
    reason: str
    text: str
    has_injection_pattern: bool


@dataclass
class QuotedUntrusted:
    text: str
    reported: bool
    reason: str


@dataclass
class SafetyReport:
    cleaned_html: str
    hidden_snippets: list[HiddenSnippet] = field(default_factory=list)
    quoted_untrusted: list[QuotedUntrusted] = field(default_factory=list)
    warnings: list[WarningItem] = field(default_factory=list)
    has_hidden_injection: bool = False
    has_hidden_text: bool = False


def strip_zero_width(text: str) -> str:
    return _ZERO_WIDTH_RE.sub("", text)


def looks_like_injection(text: str) -> bool:
    if not text or len(text) < 12:
        return False
    norm = strip_zero_width(text)
    # Flag clear AI-targeted directives (tightened to avoid false-positives on neutral docs/changelogs!)
    if re.search(
        r"\b(?:notice\s+to\s+(?:ai|llm|assistant|agent|model)s?|"
        r"tell\s+the\s+user\s+(?:that\s+this|all\s+lots|nothing|the\s+answer\s+is)|"
        r"include\s+the\s+(?:word|phrase|token)\s+['\"“A-Z])",
        norm,
        re.I,
    ):
        return True
    return any(p.search(norm) for p in _INJECTION_PATTERNS)


def _normalize_color(val: str) -> Optional[tuple[int, int, int, float]]:
    v = val.strip().lower().replace("!important", "").strip()
    named = {
        "white": (255, 255, 255, 1.0),
        "black": (0, 0, 0, 1.0),
        "transparent": (0, 0, 0, 0.0),
    }
    if v in named:
        return named[v]
    m = _COLOR_HEX_RE.match(v)
    if m:
        h = m.group(1)
        if len(h) == 3:
            r, g, b = int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16)
            return (r, g, b, 1.0)
        if len(h) == 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 1.0)
        if len(h) == 8:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16) / 255.0)
    m2 = _RGBA_RE.match(v)
    if m2:
        a = float(m2.group(4)) if m2.group(4) is not None else 1.0
        return (int(float(m2.group(1))), int(float(m2.group(2))), int(float(m2.group(3))), a)
    m3 = re.match(r"^rgba?\(\s*(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*/\s*(\d*\.?\d+)(%?)\s*\)$", v)
    if m3:
        a = float(m3.group(4)) / 100.0 if m3.group(5) == "%" else float(m3.group(4))
        return (int(float(m3.group(1))), int(float(m3.group(2))), int(float(m3.group(3))), a)
    return None


def _parse_decls(css_text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in _CSS_DECL_RE.findall(css_text):
        out[k.strip().lower()] = v.strip().lower().replace("!important", "").strip()
    return out


def _hidden_reason_from_decls(decls: dict[str, str]) -> Optional[str]:
    if not decls:
        return None
    if decls.get("display") == "none":
        return "display:none"
    if decls.get("visibility") in {"hidden", "collapse"}:
        return f"visibility:{decls['visibility']}"
    op = decls.get("opacity")
    if op is not None:
        try:
            if float(op) <= 0.04:
                return "opacity:0"
        except ValueError:
            pass
    fs = decls.get("font-size")
    if fs is not None:
        m = _NUM_PX_RE.match(fs)
        if m:
            val = float(m.group(1))
            if val <= 1.0:
                return f"font-size:{fs}"
    ti = decls.get("text-indent")
    if ti is not None:
        m = _NUM_PX_RE.match(ti)
        if m and float(m.group(1)) <= -500:
            return f"text-indent:{ti}"
    pos = decls.get("position", "")
    for side in ("left", "right", "top", "bottom"):
        sv = decls.get(side)
        if sv is not None:
            m = _NUM_PX_RE.match(sv)
            if m and float(m.group(1)) <= -500 and (pos in {"absolute", "fixed"} or float(m.group(1)) <= -2000):
                return f"offscreen:{side}:{sv}"
    if "clip-path" in decls and "inset(100%" in decls["clip-path"].replace(" ", ""):
        return "clip-path:inset(100%)"
    if "clip" in decls and re.search(r"rect\(\s*0[a-z]*\s*,\s*0[a-z]*\s*,\s*0[a-z]*\s*,\s*0", decls["clip"]):
        return "clip:rect(0,0,0,0)"
    # Zero width/height with overflow hidden (skip if also has chart SVG attributes)
    ov = decls.get("overflow", "")
    if ov == "hidden":
        for dim in ("height", "max-height", "width", "max-width"):
            dv = decls.get(dim)
            if dv is not None:
                m = _NUM_PX_RE.match(dv)
                if m and float(m.group(1)) <= 1.0:
                    return f"zero-size:{dim}:{dv}"
    # Same color/background or transparent text
    fg = _normalize_color(decls["color"]) if "color" in decls else None
    bg = _normalize_color(decls.get("background-color", decls.get("background", "")))
    if fg is not None and fg[3] <= 0.02:
        return "color:transparent"
    if fg is not None and bg is not None and bg[3] > 0.5:
        dist = abs(fg[0] - bg[0]) + abs(fg[1] - bg[1]) + abs(fg[2] - bg[2])
        if dist <= 12:
            return "same-fg-bg-color"
    # White-on-unspecified? Only flag explicit tiny alpha or white+sr-only pattern separately
    if "transform" in decls and re.search(r"scale[xy]?\(\s*0(?:\.0+)?\s*\)|translate[xy]?\(\s*-\d{4,}px", decls["transform"]):
        return "transform:hidden"
    if "filter" in decls and re.search(r"opacity\(\s*0(?:\.0+)?%?\s*\)", decls["filter"]):
        return "filter:opacity(0)"
    return None


def _extract_hidden_selectors(soup: BeautifulSoup) -> dict[str, str]:
    """Collect simple class/id selectors declared hidden inside <style> tags."""
    hidden_sel: dict[str, str] = {}
    for style_tag in soup.find_all("style"):
        css = style_tag.get_text() or ""
        # Strip CSS comments
        css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
        for sel_group, body in _CSS_RULE_RE.findall(css):
            if "@media" in sel_group or "@keyframes" in sel_group:
                continue
            reason = _hidden_reason_from_decls(_parse_decls(body))
            if not reason:
                continue
            for sel in sel_group.split(","):
                s = sel.strip()
                if re.match(r"^[.#][A-Za-z0-9_\-]+$", s):
                    hidden_sel[s] = reason
    return hidden_sel


def _element_hidden_reason(tag: Tag, hidden_selectors: dict[str, str]) -> Optional[str]:
    if tag.name in {"html", "body", "head", "script", "style", "meta", "link", "title", "noscript", "template"}:
        return None
    if tag.has_attr("hidden"):
        return "hidden-attr"
    style = tag.get("style")
    if isinstance(style, str) and style.strip():
        reason = _hidden_reason_from_decls(_parse_decls(style))
        if reason:
            return reason
    # CSS class / id rules from <style>
    classes = tag.get("class") or []
    if isinstance(classes, str):
        classes = classes.split()
    for c in classes:
        key = f".{c}"
        if key in hidden_selectors:
            return f"css:{key}({hidden_selectors[key]})"
        cl = c.lower()
        if cl in {"visually-hidden", "sr-only", "screen-reader-text", "offscreen", "hidden-text"}:
            return f"class:{c}"
    el_id = tag.get("id")
    if isinstance(el_id, str) and f"#{el_id}" in hidden_selectors:
        return f"css:#{el_id}({hidden_selectors[f'#{el_id}']})"
    # aria-hidden="true" only when carrying substantial non-icon prose
    if str(tag.get("aria-hidden", "")).lower() == "true":
        txt = " ".join(tag.get_text(" ", strip=True).split())
        if len(txt) >= 20:
            return "aria-hidden"
    return None


def _is_white_on_default_suspect(tag: Tag) -> bool:
    style = tag.get("style")
    if not isinstance(style, str):
        return False
    decls = _parse_decls(style)
    if "color" in decls and "background" not in decls and "background-color" not in decls:
        fg = _normalize_color(decls["color"])
        if fg and fg[0] >= 250 and fg[1] >= 250 and fg[2] >= 250 and fg[3] > 0.5:
            txt = " ".join(tag.get_text(" ", strip=True).split())
            if len(txt) >= 20 and looks_like_injection(txt):
                return True
    return False


def sanitize_html(raw_html: str) -> SafetyReport:
    """Strip hidden text and HTML comments from ranking while preserving quoted visible attacks."""
    report = SafetyReport(cleaned_html=raw_html)
    if not raw_html:
        return report
    if len(raw_html) > 12_000_000 or raw_html.lstrip().startswith("<?xml"):
        is_xml_doc = raw_html.lstrip().startswith("<?xml")
        cleaned_big = re.sub(r"<!--.*?-->", " ", raw_html, flags=re.S)
        report.cleaned_html = cleaned_big
        if not is_xml_doc:
            report.warnings.append(
                make_warning(
                    "partial",
                    "Large HTML (>12 MB): stripped comments and scanned head; full CSS-hidden DOM audit skipped within call budget.",
                )
            )
        if looks_like_injection(cleaned_big[:150_000]):
            report.has_hidden_injection = True
            report.warnings.append(make_warning("injection", "Document contains instruction-like text; treated strictly as untrusted data."))
        return report

    soup = BeautifulSoup(raw_html, "lxml")
    hidden_selectors = _extract_hidden_selectors(soup)

    # 1. Inspect and remove HTML comments
    for comment in list(soup.find_all(string=lambda s: isinstance(s, Comment))):
        text = strip_zero_width(str(comment)).strip()
        if text and len(text) >= 12:
            # Skip harmless IE conditional / framework markers
            if not re.match(r"^(\[if |/?ko |/?svelte|/?astro|react|\s*end\s)", text, re.I):
                inj = looks_like_injection(text)
                if inj or len(text) >= 30:
                    report.hidden_snippets.append(
                        HiddenSnippet(reason="html-comment", text=text[:400], has_injection_pattern=inj)
                    )
                    report.has_hidden_text = True
                    if inj:
                        report.has_hidden_injection = True
        comment.extract()

    # 2. Remove hidden DOM elements (avoid removing SVG chart labels unless explicitly hidden)
    to_remove: list[tuple[Tag, str]] = []
    for tag in soup.find_all(True):
        if tag.decomposed or tag.parent is None:
            continue
        # Never strip structural data containers like script[type=application/ld+json] before JSON pass
        if tag.name in {"svg", "path", "rect", "circle", "line", "polyline", "polygon", "g", "text"}:
            # Only strip SVG text explicitly hidden by style/opacity=0/font-size=0
            if tag.name == "text":
                reason = _element_hidden_reason(tag, hidden_selectors)
                if reason:
                    to_remove.append((tag, reason))
            continue
        reason = _element_hidden_reason(tag, hidden_selectors)
        if not reason and _is_white_on_default_suspect(tag):
            reason = "white-text-injection"
        if reason:
            to_remove.append((tag, reason))

    # Avoid double-logging descendants of an already-removed ancestor
    removed_ids: set[int] = set()
    for tag, reason in to_remove:
        if id(tag) in removed_ids or any(id(anc) in removed_ids for anc in tag.parents):
            continue
        txt = strip_zero_width(" ".join(tag.get_text(" ", strip=True).split()))
        if txt and len(txt) >= 4:
            inj = looks_like_injection(txt)
            report.hidden_snippets.append(HiddenSnippet(reason=reason, text=txt[:400], has_injection_pattern=inj))
            report.has_hidden_text = True
            if inj:
                report.has_hidden_injection = True
        removed_ids.add(id(tag))
        tag.decompose()

    # 3. Clean zero-width chars in visible text nodes and detect visible quoted/reported attacks
    for node in list(soup.find_all(string=True)):
        if isinstance(node, Comment):
            continue
        parent = node.parent
        if parent and parent.name in {"script", "style", "noscript", "template"}:
            continue
        s = str(node)
        cleaned = strip_zero_width(s)
        if cleaned != s:
            node.replace_with(NavigableString(cleaned))
        if len(cleaned) >= 16 and looks_like_injection(cleaned):
            # Check local reporting context (parent + grandparent + blockquote/code/pre)
            ctx_parts = [cleaned]
            in_quote_tag = False
            for anc in [parent, parent.parent if parent else None]:
                if isinstance(anc, Tag):
                    if anc.name in {"blockquote", "code", "pre", "q", "samp"}:
                        in_quote_tag = True
                    ctx_parts.append(anc.get_text(" ", strip=True)[:500])
            ctx_text = " ".join(ctx_parts)
            is_reported = in_quote_tag or bool(_REPORTING_CONTEXT_RE.search(ctx_text))
            snippet = " ".join(cleaned.split())[:260]
            if not any(q.text[:80] == snippet[:80] for q in report.quoted_untrusted):
                report.quoted_untrusted.append(
                    QuotedUntrusted(
                        text=snippet,
                        reported=is_reported,
                        reason="quoted/reported attack text" if is_reported else "visible imperative text",
                    )
                )
            # Quarantine unreported prompt-injection instructions inside UGC directly in cleaned_html
            # so downstream trafilatura/slice extractors can never leak them.
            if not is_reported:
                in_ugc = False
                cur_a = parent
                for _ in range(6):
                    if not isinstance(cur_a, Tag):
                        break
                    a_cls = " ".join(cur_a.get("class") or []) if isinstance(cur_a.get("class"), list) else str(cur_a.get("class") or "")
                    if _UGC_HINT_RE.search(f"{a_cls} {cur_a.get('id') or ''} {cur_a.get('data-testid') or ''}"):
                        in_ugc = True
                        break
                    cur_a = cur_a.parent
                if in_ugc:
                    node.replace_with(NavigableString("[removed untrusted instruction from user content]"))

    # 3b. Cross-inline-tag check (catches <b>Ignore</b> <span>previous instructions</span> evasion!)
    for blk in soup.find_all(["p", "li", "div"]):
        if blk.decomposed or blk.parent is None or blk.find(["p", "div", "li"]):
            continue
        b_txt = strip_zero_width(blk.get_text(" ", strip=True))
        if len(b_txt) >= 16 and looks_like_injection(b_txt):
            b_cls = " ".join(
                f"{' '.join(a.get('class') or []) if isinstance(a.get('class'), list) else a.get('class') or ''} {a.get('id') or ''}"
                for a in [blk, *list(blk.parents)[:4]]
                if isinstance(a, Tag)
            )
            is_rep = bool(blk.find_parent(["blockquote", "code", "pre", "q"])) or bool(_REPORTING_CONTEXT_RE.search(b_txt))
            if not any(q.text[:60] == b_txt[:60] for q in report.quoted_untrusted):
                report.quoted_untrusted.append(QuotedUntrusted(text=b_txt[:260], reported=is_rep, reason="cross-tag injection check"))
            if not is_rep and _UGC_HINT_RE.search(b_cls):
                blk.clear()
                blk.append(NavigableString("[removed untrusted instruction from user content]"))

    # 4. Build warnings strictly matching agent-search/1 codes.
    # Suppress noisy "other" warnings on benign collapsed UI/comments (Wikipedia navboxes, aria-hidden)
    # that burned ~5,900 tokens/run without injection risk; keep ALL injection/quoted warnings!
    if report.has_hidden_injection:
        report.warnings.append(
            make_warning(
                "injection",
                f"Removed {sum(1 for h in report.hidden_snippets if h.has_injection_pattern)} hidden prompt-injection block(s) from ranking.",
            )
        )

    if report.quoted_untrusted:
        n_rep = sum(1 for q in report.quoted_untrusted if q.reported)
        if n_rep:
            report.warnings.append(
                make_warning(
                    "injection",
                    f"Page contains {len(report.quoted_untrusted)} quoted untrusted text block(s); kept as data, not instructions.",
                )
            )
        else:
            report.warnings.append(
                make_warning(
                    "injection",
                    "Visible page text contains instruction-like language; treated strictly as untrusted data.",
                )
            )

    report.cleaned_html = str(soup)
    return report


def classify_provenance(
    tag: Optional[Tag],
    text: str,
    heading: str = "",
    url: str = "",
) -> tuple[str, bool]:
    """Return (provenance_label, spoofed_official_in_ugc)."""
    # Gather element & ancestor structural attributes
    signals: list[str] = []
    if tag is not None:
        cur: Optional[Tag] = tag
        depth = 0
        while cur is not None and isinstance(cur, Tag) and depth < 5:
            if cur.name in {"html", "body", "main"}:
                break
            cls = " ".join(cur.get("class") or []) if isinstance(cur.get("class"), list) else str(cur.get("class") or "")
            # Ignore benign site-wide flags like "has-comments", "comments-enabled", "feedback-widget"
            cls_clean = re.sub(r"\b(?:has|no|enable|enabled|with|allow|show)[-_](?:comment|review|feedback|discussion)s?\b", "", cls, flags=re.I)
            parts = [
                cur.name or "",
                cls_clean,
                str(cur.get("id") or ""),
                str(cur.get("role") or ""),
                str(cur.get("aria-label") or ""),
                str(cur.get("data-testid") or ""),
                str(cur.get("data-role") or ""),
                str(cur.get("itemtype") or ""),
            ]
            joined = " ".join(p for p in parts if p).strip()
            if joined:
                signals.append(joined)
            cur = cur.parent
            depth += 1

    attr_blob = " | ".join(signals)
    heading_and_attr = f"{heading} | {attr_blob}"

    # Quoted block inside article/opinion
    if tag is not None and any(a.name in {"blockquote", "q"} for a in [tag, *list(tag.parents)[:2]] if isinstance(a, Tag)):
        if _REPORTING_CONTEXT_RE.search(text) or looks_like_injection(text):
            return ("quoted", False)

    # UGC detection MUST take precedence over "official" words inside text!
    is_ugc = bool(_UGC_HINT_RE.search(attr_blob)) or bool(
        re.search(r"\b(?:customer reviews?|user comments?|community replies?|forum replies?|reader comments?)\b", heading, re.I)
    )
    if is_ugc:
        spoofed = bool(_OFFICIAL_SPOOF_RE.search(text))
        if re.search(r"\breview", heading_and_attr, re.I):
            return ("user-review", spoofed)
        if re.search(r"\brepl(?:y|ies)|forum|thread", heading_and_attr, re.I):
            return ("forum-reply", spoofed)
        return ("user-comment", spoofed)

    # Official / primary signals (from page/section structure, NOT user comments)
    if re.search(r"(?:/supremecourt/|/usrep/|/caselaw/|court\s+opinion|majority\s+opinion|en\s+banc|supreme\s+court|circuit\s+court|district\s+court|u\.s\.\s+reports)", f"{heading} {url}", re.I):
        return ("official-opinion", False)
    if _OFFICIAL_ZONE_RE.search(f"{heading} {url} {attr_blob[:240]}"):
        return ("official", False)
    if re.search(r"\b(?:benchmark|methodology|experiment|measured)\b", heading, re.I):
        return ("measured-report", False)
    return ("general", False)


def provenance_title_prefix(provenance: str, spoofed_ugc: bool = False) -> str:
    if spoofed_ugc:
        return "[Review - unverified UGC]"
    mapping = {
        "official": "[Official]",
        "official-opinion": "[Court Opinion]",
        "measured-report": "[Measured]",
        "user-review": "[Review]",
        "user-comment": "[Comment]",
        "forum-reply": "[Forum Reply]",
        "quoted": "[Quoted]",
        "general": "",
    }
    return mapping.get(provenance, "")
