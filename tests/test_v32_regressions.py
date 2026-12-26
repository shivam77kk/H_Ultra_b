from __future__ import annotations

from dataclasses import dataclass

from engine.rank import HybridRanker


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


def test_v32_edgar_no_dash_prior_year_filtered():
    r = HybridRanker()
    q = "The Boeing Company FY2018 Form 10-K Consolidated Statements of Financial Position property plant and equipment net December 31, 2018"
    docs = [
        {
            "url": "https://www.sec.gov/Archives/edgar/data/12927/000001292718000007/a201712dec3110k.htm",
            "title": "Boeing 2017 Form 10-K",
            "text": "Consolidated Statements of Financial Position property plant and equipment",
        },
        {
            "url": "https://www.sec.gov/Archives/edgar/data/12927/000001292719000010/ba-20181231.htm",
            "title": "Boeing 2018 Form 10-K",
            "text": "Consolidated Statements of Financial Position property plant and equipment 2018",
        },
    ]
    ranked = r.rank_documents(q, docs, dedup=False)
    assert [docs[rc.index]["url"] for rc in ranked] == [
        "https://www.sec.gov/Archives/edgar/data/12927/000001292719000010/ba-20181231.htm"
    ]


def test_v32_official_uscourts_beats_justia_and_url_exact_scotus():
    r = HybridRanker()
    q_ph = "Phillips v. AWH Corp., 415 F.3d 1303 (Fed. Cir. 2005) person of ordinary skill reads claim term in context of entire patent"
    docs_ph = [
        {"url": "https://law.justia.com/cases/federal/fed-cir/2005/415-f3d-1303.html", "title": "Phillips v. AWH", "text": "person of ordinary skill"},
        {"url": "https://www.cafc.uscourts.gov/7-12-2005-2003-1269-phillips-v-awh-corporation-et-al-03-1269/", "title": "Phillips v. AWH Corp.", "text": "03-1269"},
    ]
    ranked_ph = r.rank_documents(q_ph, docs_ph, dedup=False)
    assert [docs_ph[rc.index]["url"] for rc in ranked_ph] == [
        "https://www.cafc.uscourts.gov/7-12-2005-2003-1269-phillips-v-awh-corporation-et-al-03-1269/"
    ]

    q_br = "Brown v. Board of Education, 347 U.S. 483 (1954) majority opinion racially segregated public school facilities holding"
    docs_br = [
        {"url": "https://www.law.cornell.edu/supremecourt/text/413/455", "title": "Norwood v. Harrison", "text": "cites Brown v. Board, 347 U.S. 483 (1954)"},
        {"url": "https://www.law.cornell.edu/supremecourt/text/347/483", "title": "Cases for 347 U.S. 483", "text": "Brown v. Board of Education"},
        {"url": "https://www.law.cornell.edu/supremecourt/text/353/230", "title": "Pennsylvania v. Board", "text": "cites 347 U.S. 483"},
    ]
    ranked_br = r.rank_documents(q_br, docs_br, dedup=False)
    assert [docs_br[rc.index]["url"] for rc in ranked_br] == [
        "https://www.law.cornell.edu/supremecourt/text/347/483"
    ]


def test_v32_post_cutoff_go_release_and_django_cms_filtered():
    r = HybridRanker()
    q_go = "newest Go first stable feature series release as of March 1 2025 official Go blog"
    docs_go = [
        {"url": "https://go.dev/blog/go1.25", "title": "Go 1.25 is released!", "date": "2025-08-12", "text": "12 August 2025 Go 1.25 released"},
        {"url": "https://go.dev/blog/go1.24", "title": "Go 1.24 is released!", "date": "2025-02-11", "text": "11 February 2025 Go 1.24 released"},
    ]
    ranked_go = r.rank_documents(q_go, docs_go, dedup=False)
    assert docs_go[ranked_go[0].index]["url"] == "https://go.dev/blog/go1.24"

    q_dj = "Django latest LTS series as of December 31, 2025 official release notes"
    docs_dj = [
        {"url": "https://en.wikipedia.org/wiki/Django_CMS", "title": "Django CMS", "text": "django CMS LTS"},
        {"url": "https://en.wikipedia.org/wiki/Django_(web_framework)", "title": "Django", "text": "Django 5.2 LTS released 2025-04-02"},
    ]
    ranked_dj = r.rank_documents(q_dj, docs_dj, dedup=False)
    assert [docs_dj[rc.index]["url"] for rc in ranked_dj] == [
        "https://en.wikipedia.org/wiki/Django_(web_framework)"
    ]


def test_v32_nobel_facts_never_deduped_and_beat_nomination_pdf():
    r = HybridRanker()
    shared = (
        "Photo from the Nobel Foundation archive. Nobel Prize in Chemistry 1935. "
        "Died: Paris, France. Affiliation at the time of the award: Institut du Radium, Paris, France. "
        "Prize motivation: in recognition of their synthesis of new radioactive elements. Prize share: 1/2. "
    )
    q = "Nobel chemistry synthesis of new radioactive elements male co-laureate birth"
    docs = [
        {"url": "https://www.nobelprize.org/prizes/chemistry/1935/joliot-curie/facts/", "title": "Irène Joliot-Curie — Facts", "text": shared + "Irène Joliot-Curie Born: 12 September 1897"},
        {"url": "https://www.nobelprize.org/prizes/chemistry/1935/joliot-fred/facts/", "title": "Frédéric Joliot — Facts", "text": shared + "Frédéric Joliot Born: 19 March 1900"},
        {"url": "https://www.nobelprize.org/nomination/archive/show.php?id=2214", "title": "Nomination archive", "text": "Nobel Prize 1935 nomination"},
        {"url": "https://wuli.wiki/files/90c58e6b5e6b5724.pdf", "title": "wuli wiki pdf", "text": "Nobel Prize 1935 born"},
    ]
    ranked = r.rank_documents(q, docs, dedup=True)
    urls = [docs[rc.index]["url"] for rc in ranked]
    assert "https://www.nobelprize.org/prizes/chemistry/1935/joliot-fred/facts/" in urls
    assert "https://www.nobelprize.org/prizes/chemistry/1935/joliot-curie/facts/" in urls
    assert all("nomination/archive" not in u and "wuli.wiki" not in u for u in urls)


def test_v32_b9_slice_ranking_cf_lambda_cloudrun():
    r = HybridRanker()
    # Cloudflare finance: Example 1 beats Example 3
    cf_slices = [
        _FakeSlice("ex3", "table", "Example 3", "Table: Example 3\n| Item | Monthly Costs |\n| Subscription | $5.00 |\n| CPU time | $1.99 |"),
        _FakeSlice("ex1", "table", "Example 1", "Table: Example 1\n| Item | Monthly Costs |\n| Subscription | $5.00 |\n| Requests | $0.00 |"),
    ]
    order_cf = r.rank_slices("Cloudflare Workers paid plan", cf_slices, role="finance", max_items=2)
    assert cf_slices[order_cf[0]].slice_id == "ex1"

    # Cloudflare security: V8 isolates beat cordons
    cf_sec = [
        _FakeSlice("cordons", "section", "Architectural overview", "Cloudflare runs multiple instances called cordons."),
        _FakeSlice("v8", "section", "Security model", "Workers run in V8 isolates with Spectre mitigations and rapid zero-day patch gap."),
    ]
    order_sec = r.rank_slices("Cloudflare Workers paid plan", cf_sec, role="security", max_items=2)
    assert cf_sec[order_sec[0]].slice_id == "v8"

    # Cloud Run finance: Tier 1 free tier beats europe-west1 example
    cr_slices = [
        _FakeSlice("ew1", "section", "Pricing example", "Deployed in europe-west1 (Belgium) receiving 10 million requests."),
        _FakeSlice("ft", "section", "Free tier", "Tier 1 free tier includes 2 million requests per month and per vCPU-second pricing."),
    ]
    order_cr = r.rank_slices("Google Cloud Run production review", cr_slices, role="finance", max_items=2)
    assert cr_slices[order_cr[0]].slice_id == "ft"

    # AWS Lambda engineering: 15 minutes / 10,240 MB beats S3 code storage
    lam_slices = [
        _FakeSlice("s3", "section", "Storage", "Use self-managed S3 code storage to avoid storage limits."),
        _FakeSlice("lim", "section", "Limits", "Maximum timeout 15 minutes (900 seconds), memory up to 10,240 MB, payload 6 MB."),
    ]
    order_lam = r.rank_slices("AWS Lambda launch review", lam_slices, role="engineering", max_items=2)
    assert lam_slices[order_lam[0]].slice_id == "lim"
