from __future__ import annotations

from dataclasses import dataclass

from engine.rank import HybridRanker
from engine.verify import analyze_claim_support


@dataclass
class _FakeSlice:
    slice_id: str
    kind: str
    title: str
    content: str
    tokens: int = 80
    heading: str = ""
    provenance: str = "official"
    date: str | None = None
    raw_order: int = 0
    spoofed_ugc: bool = False
    is_accepted_answer: bool = False


def test_v33_tip_golang_icytales_foxbusiness_inductees_filtered():
    r = HybridRanker()
    docs_go = [
        {"url": "https://tip.golang.org/doc/go1.24", "title": "Go 1.24 draft", "text": "Go 1.24"},
        {"url": "https://go.dev/blog/go1.24", "title": "Go 1.24 is released!", "date": "2025-02-11", "text": "Go 1.24 released"},
    ]
    rg = r.rank_documents("newest Go first stable feature series release as of March 1 2025 official Go blog", docs_go, dedup=False)
    assert [docs_go[rc.index]["url"] for rc in rg] == ["https://go.dev/blog/go1.24"]

    docs_lv = [
        {"url": "https://icytales.com/11-fun-fact-about-the-louvre-pyramid", "title": "11 fun facts", "text": "Louvre Pyramid I. M. Pei"},
        {"url": "https://www.foxbusiness.com/markets/i-m-pei-architect-who-designed-louvre-pyramid-dies-at-102", "title": "Fox", "text": "I. M. Pei"},
        {"url": "https://en.wikipedia.org/wiki/I._M._Pei", "title": "I. M. Pei", "text": "Ieoh Ming Pei (April 26, 1917 – May 16, 2019)"},
    ]
    rl = r.rank_documents("biography birth year of the architect who designed the Louvre Pyramid", docs_lv, dedup=False)
    assert [docs_lv[rc.index]["url"] for rc in rl] == ["https://en.wikipedia.org/wiki/I._M._Pei"]


def test_v33_london_born_city_birth_and_roebling_excludes_emily():
    r = HybridRanker()
    docs_tr = [
        {"url": "https://en.wikipedia.org/wiki/John_Bardeen", "title": "John Bardeen", "text": "John Bardeen (born May 23, 1908, Madison). Published in London."},
        {"url": "https://www.nobelprize.org/prizes/physics/1956/shockley/facts/", "title": "William B. Shockley — Facts", "text": "William Bradford Shockley Nobel Prize in Physics 1956 Born: 13 February 1910, London, United Kingdom"},
        {"url": "https://www.invent.org/inductees/william-b-shockley", "title": "Inductee", "text": "Shockley transistor"},
    ]
    rt = r.rank_documents("Nobel transistor effect physics London born laureate birth and award year", docs_tr, dedup=False)
    assert docs_tr[rt[0].index]["url"].endswith("/shockley/facts/")
    assert all("inductees" not in docs_tr[rc.index]["url"] for rc in rt)

    docs_rb = [
        {"url": "https://en.wikipedia.org/wiki/Emily_Warren_Roebling", "title": "Emily Warren Roebling", "text": "Emily Warren Roebling (born September 23, 1843) after her husband Washington and her father-in-law John A. Roebling original designer."},
        {"url": "https://www.britannica.com/biography/John-Augustus-Roebling", "title": "John Augustus Roebling", "text": "John Augustus Roebling (born June 12, 1806) original designer who designed the Brooklyn Bridge."},
    ]
    rr = r.rank_documents("biography birth year of the original Brooklyn Bridge designer", docs_rb, dedup=False)
    assert docs_rb[rr[0].index]["url"].endswith("John-Augustus-Roebling")


def test_v33_brown_prefers_inherently_unequal_and_b9_crushes_sidecar_cordons():
    v = analyze_claim_support(
        "Brown v. Board of Education, 347 U.S. 483 (1954) majority opinion racially segregated public school facilities holding",
        [
            ("Majority", "Segregation of white and Negro children in the public schools of a State solely on the basis of race denies equal protection of the laws."),
            ("Majority", "Separate educational facilities are inherently unequal."),
        ],
    )
    assert "inherently unequal" in v.deciding_sentence.lower()

    r = HybridRanker()
    cr = [
        _FakeSlice("side", "table", "Cloud Run pricing", "Table: Cloud Run pricing\n| Tier | Base Fee | Usage |\n| Free Tier | $0 | $0 (Unlimited requests) |\n| Paid Tier | $10 / month per Ambient sidecar |"),
        _FakeSlice("tier1", "section", "Request-based billing", "Permanent free tier: 2 million requests, 180,000 vCPU-seconds, 360,000 GiB-seconds."),
    ]
    assert cr[r.rank_slices("Google Cloud Run production review", cr, role="finance", max_items=2)[0]].slice_id == "tier1"

    cf = [
        _FakeSlice("cord", "section", "Architectural overview", "V8 isolates run inside multiple instances called cordons."),
        _FakeSlice("v8pg", "section", "V8 bugs", "Workers rely on V8 isolates and the patch gap is now under 24 hours for zero-day fixes."),
    ]
    assert cf[r.rank_slices("Cloudflare Workers paid plan", cf, role="security", max_items=2)[0]].slice_id == "v8pg"


def test_v33_acl_2025_accepted_count_and_django_official_beats_wiki():
    r = HybridRanker()
    acl_s = [
        _FakeSlice("p1", "section", "Preface", "Welcome to the 63rd Annual Meeting of ACL 2025 in Vienna."),
        _FakeSlice("p5", "section", "General Chair", "This year we received more than 8300 submissions and accepted 1700 at the main conference and 1392 to Findings."),
    ]
    assert acl_s[r.rank_slices("ACL main conference accepted papers", acl_s, max_items=2)[0]].slice_id == "p5"

    dj_docs = [
        {"url": "https://en.wikipedia.org/wiki/Django_(web_framework)", "title": "Django", "text": "Django 5.2 LTS"},
        {"url": "https://docs.djangoproject.com/en/6.1/releases/5.2/", "title": "Django 5.2 release notes", "text": "Django 5.2 LTS released April 2, 2025"},
    ]
    rd = r.rank_documents("Django latest LTS series as of December 31, 2025 official release notes", dj_docs, dedup=False)
    assert [dj_docs[rc.index]["url"] for rc in rd] == ["https://docs.djangoproject.com/en/6.1/releases/5.2/"]
