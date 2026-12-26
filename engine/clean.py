from __future__ import annotations

import re
from typing import Optional

import trafilatura
from selectolax.lexbor import LexborHTMLParser

_BOILERPLATE_TAGS = ("nav", "footer", "aside", "script", "style", "noscript", "template", "iframe", "form")
_BOILERPLATE_CLASS_RE = re.compile(
    r"\b(?:navbar|nav-bar|site-header|site-footer|sidebar|side-bar|breadcrumb|cookie[-_]?banner|"
    r"consent[-_]?banner|share[-_]?buttons|social[-_]?share|ad[-_]?slot|advertisement|"
    r"newsletter[-_]?signup|popup|modal[-_]?overlay|skip[-_]?link|menu[-_]?toggle|toc[-_]?sidebar|"
    r"interlanguage-link|vector-dropdown|vector-menu|vector-page-toolbar|mw-jump-link|"
    r"mw-editsection|noprint|navbox|catlinks|printfooter|mw-indicators|hatnote|lang-list|"
    r"language-selector|p-lang)\b",
    re.I,
)


def extract_title(html: str, url: str = "") -> str:
    if not html:
        return url
    tree = LexborHTMLParser(html[:200_000])
    t = tree.css_first("title")
    if t and t.text(strip=True):
        return " ".join(t.text(strip=True).split())[:180]
    og = tree.css_first('meta[property="og:title"], meta[name="twitter:title"]')
    if og and og.attributes.get("content"):
        return " ".join(str(og.attributes["content"]).split())[:180]
    h1 = tree.css_first("h1")
    if h1 and h1.text(strip=True):
        return " ".join(h1.text(strip=True).split())[:180]
    return url


def count_tables(html: str) -> int:
    if not html:
        return 0
    return len(re.findall(r"<table\b", html, re.I))


def fast_strip_boilerplate(html: str) -> str:
    """Fast C-level Lexbor boilerplate removal preserving main content, tables, SVG charts, and headings."""
    if not html:
        return ""
    tree = LexborHTMLParser(html)
    # Remove obvious non-content tags (keep <form> only if page has very little content elsewhere)
    for tag in _BOILERPLATE_TAGS:
        if tag == "form":
            continue
        for node in tree.css(tag):
            if tag == "aside":
                cls = str(node.attributes.get("class") or "").lower()
                txt_head = (node.text(strip=True) or "")[:40].lower()
                # Preserve RFC/MDN/spec <aside class="note"> callouts while still stripping sidebar asides!
                if re.search(r"\b(?:note|rfc|warning|advisory|caution|tip|callout|important)\b", cls) or txt_head.startswith(("note:", "warning:", "caution:", "important:")):
                    continue
            node.decompose()

    # Remove site-chrome header only if it does not hold the page's h1 and is NOT inside article/section/main/li
    for hdr in tree.css("header"):
        if hdr.css_first("h1") is not None:
            continue
        anc = hdr.parent
        inside_content = False
        for _ in range(3):
            if anc is None:
                break
            if anc.tag in {"article", "section", "li", "blockquote"}:
                inside_content = True
                break
            anc = anc.parent
        if inside_content:
            continue
        cls = hdr.attributes.get("class") or ""
        role = hdr.attributes.get("role") or ""
        if role == "banner" or "site" in cls.lower() or "nav" in cls.lower() or "global" in cls.lower() or len(hdr.text(strip=True)) < 300:
            hdr.decompose()

    # Remove boilerplate class/id wrappers (careful never to drop main/article/body/table containers)
    for node in tree.css("[class], [id], [role]"):
        if node.tag in {"html", "body", "main", "article", "table"}:
            continue
        if node.parent is None:
            continue
        role = (node.attributes.get("role") or "").lower()
        if role in {"navigation", "banner", "contentinfo", "complementary"}:
            node.decompose()
            continue
        ident = f"{node.attributes.get('class') or ''} {node.attributes.get('id') or ''}"
        if _BOILERPLATE_CLASS_RE.search(ident):
            # Guard: don't destroy a giant main content wrapper accidentally matching a word
            txt_len = len(node.text(strip=True))
            if txt_len < 1500 and node.css_first("table") is None:
                node.decompose()

    return tree.html or ""


def extract_main_prose(html: str, url: str = "") -> Optional[str]:
    """Use trafilatura strictly for prose-heavy articles (skipped on table-heavy filings)."""
    if not html or len(html) > 2_500_000:
        return None
    try:
        text = trafilatura.extract(
            html,
            url=url or None,
            include_tables=True,
            include_comments=False,
            include_links=False,
            favor_recall=True,
            output_format="txt",
        )
        return text.strip() if text and len(text.strip()) >= 80 else None
    except Exception:  # noqa: BLE001
        return None


def extract_links_with_context(html: str, base_url: str, max_links: int = 80) -> list[dict[str, str]]:
    """Extract outbound HTTP(S) links with anchor text and surrounding sentence context."""
    from urllib.parse import urljoin

    if not html:
        return []
    tree = LexborHTMLParser(html[:600_000])
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for a in tree.css("a[href]"):
        href = (a.attributes.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        abs_url = urljoin(base_url, href)
        if not abs_url.startswith(("http://", "https://")):
            continue
        anchor = " ".join(a.text(strip=True).split())
        if len(anchor) < 2 or abs_url in seen:
            continue
        parent = a.parent
        ctx = " ".join(parent.text(strip=True).split())[:220] if parent else anchor
        seen.add(abs_url)
        out.append({"url": abs_url, "anchor": anchor[:120], "context": ctx})
        if len(out) >= max_links:
            break
    return out
