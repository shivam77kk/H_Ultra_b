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


def test_v31_edgar_junk_comment_exhibit_and_wrong_fy_filtered():
    r = HybridRanker()
    q = "Apple Inc. FY2023 Form 10-K Consolidated Balance Sheets Property, plant and equipment, net as of September 30, 2023"
    docs = [
        {
            "url": "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/a10-kexhibit32109302023.htm",
            "title": "Exhibit 32",
            "text": "Apple Inc. FY2023 Form 10-K Exhibit 32 certification",
        },
        {
            "url": "https://www.sec.gov/Archives/edgar/data/320193/000114036124018378/filename1.htm",
            "title": "SEC Comment Letter",
            "text": "Please revise Apple FY2023 Form 10-K",
        },
        {
            "url": "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/R1.htm",
            "title": "Document And Entity Information",
            "text": "Apple Inc. FY2023 Form 10-K",
        },
        {
            "url": "https://www.sec.gov/Archives/edgar/data/320193/000032019322000108/aapl-20220924.htm",
            "title": "Apple 2022 10-K",
            "text": "Apple Inc. Form 10-K September 24, 2022",
        },
        {
            "url": "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm",
            "title": "Apple Inc. FY2023 Form 10-K",
            "text": "Consolidated Balance Sheets Property, plant and equipment, net September 30, 2023",
        },
    ]
    ranked = r.rank_documents(q, docs, dedup=False)
    assert docs[ranked[0].index]["url"].endswith("aapl-20230930.htm")
    assert len(ranked) == 1


def test_v31_scotus_exact_citation_isolation_and_caption_skip():
    r = HybridRanker()
    q = "Brown v. Board of Education, 347 U.S. 483 (1954) majority opinion racially segregated public school facilities holding"
    docs = [
        {
            "url": "https://www.law.cornell.edu/supremecourt/text/413/455",
            "title": "413 U.S. 455",
            "text": "racially segregated public school facilities",
        },
        {
            "url": "https://www.law.cornell.edu/supremecourt/text/347/483",
            "title": "Brown v. Board of Education, 347 U.S. 483",
            "text": "Separate educational facilities are inherently unequal.",
        },
        {
            "url": "https://www.law.cornell.edu/supremecourt/text/353/230",
            "title": "353 U.S. 230",
            "text": "public school facilities segregated",
        },
    ]
    ranked = r.rank_documents(q, docs, dedup=False)
    assert [docs[rc.index]["url"] for rc in ranked] == [
        "https://www.law.cornell.edu/supremecourt/text/347/483"
    ]

    verdict = analyze_claim_support(
        q,
        [
            (
                "Cases for 347 U.S. 483",
                "- Supreme Court - BROWN ET AL. v. BOARD OF EDUCATION OF TOPEKA ET AL. SHAWNEE COUNTY, KAN., et al.",
            ),
            (
                "Majority Opinion",
                "We conclude that in the field of public education the doctrine of separate but equal has no place. Separate educational facilities are inherently unequal.",
            ),
        ],
    )
    assert "inherently unequal" in verdict.deciding_sentence.lower()
    assert "brown et al" not in verdict.deciding_sentence.lower()


def test_v31_federal_circuit_party_isolation_and_findlaw_mirror():
    r = HybridRanker()
    q = "Rafiyev v. Mukasey, 536 F.3d 853 (8th Cir. 2008) Fifth Amendment right to effective assistance of counsel in removal proceedings"
    docs = [
        {
            "url": "https://ecf.ca8.uscourts.gov/opndir/10/06/092799P.pdf",
            "title": "United States Court of Appeals",
            "text": "removal proceedings immigration counsel",
        },
        {
            "url": "https://www.ca4.uscourts.gov/opinions/241154.P.pdf",
            "title": "published",
            "text": "Fifth Amendment removal",
        },
        {
            "url": "https://caselaw.findlaw.com/court/us-8th-circuit/1053010.html",
            "title": "RAFIYEV v. MUKASEY (2008) | FindLaw",
            "text": "Rafiyev v. Mukasey 536 F.3d 853 Fifth Amendment effective assistance",
        },
    ]
    ranked = r.rank_documents(q, docs, dedup=False)
    assert docs[ranked[0].index]["url"] == "https://caselaw.findlaw.com/court/us-8th-circuit/1053010.html"
    assert len(ranked) == 1


def test_v31_ruby_patch_and_wrong_major_filtered_and_go_index_demoted():
    r = HybridRanker()
    q_ruby = "newest Ruby 3.x initial stable series release as of January 31 2025 ruby-lang.org announcement"
    docs_ruby = [
        {"url": "https://www.ruby-lang.org/en/news/2025/05/14/ruby-3-4-4-released/", "title": "Ruby 3.4.4 Released", "text": "Ruby 3.4.4 patch"},
        {"url": "https://www.ruby-lang.org/en/news/2025/12/18/ruby-4-0-0-preview3-released/", "title": "Ruby 4.0.0 preview3", "text": "preview"},
        {"url": "https://www.ruby-lang.org/en/news/2024/12/25/ruby-3-4-0-released/", "title": "Ruby 3.4.0 Released", "text": "Ruby 3.4.0 released 2024-12-25"},
    ]
    ranked_r = r.rank_documents(q_ruby, docs_ruby, dedup=False)
    assert [docs_ruby[rc.index]["url"] for rc in ranked_r] == [
        "https://www.ruby-lang.org/en/news/2024/12/25/ruby-3-4-0-released/"
    ]

    q_go = "newest Go first stable feature series release as of March 1 2025 official Go blog"
    docs_go = [
        {"url": "https://go.dev/doc/devel/release", "title": "Release History", "text": "go1.24.0 released 2025-02-11"},
        {"url": "https://go.dev/blog/go1.24", "title": "Go 1.24 is released!", "text": "Go 1.24 arrives February 2025"},
    ]
    ranked_g = r.rank_documents(q_go, docs_go, dedup=False)
    assert docs_go[ranked_g[0].index]["url"] == "https://go.dev/blog/go1.24"


def test_v31_iana_xml_isolated_and_httpref_dropped():
    r = HybridRanker()
    q = "IANA character sets registry UTF-16BE UTF-16LE UTF-32BE UTF-32LE MIBenum"
    docs = [
        {"url": "https://www.iana.org/assignments/charset-reg", "title": "charset-reg", "text": "UTF-16BE"},
        {"url": "https://httpref.cc/charset/utf-32be/", "title": "UTF-32BE", "text": "MIBenum 1018"},
        {"url": "https://www.iana.org/assignments/character-sets/character-sets.xml", "title": "Character Sets", "text": "UTF-16BE 1013"},
    ]
    ranked = r.rank_documents(q, docs, dedup=False)
    assert [docs[rc.index]["url"] for rc in ranked] == [
        "https://www.iana.org/assignments/character-sets/character-sets.xml"
    ]


def test_v31_bio_birth_slice_beats_faq_retiring_and_phone_stub():
    r = HybridRanker()
    q = "biography birth year of the engineer the Eiffel Tower is named for"
    slices = [
        _FakeSlice("s1", "section", "What is Gustave Eiffel best known for?", "After retiring from engineering, Gustave Eiffel focused on aerodynamics.", raw_order=2),
        _FakeSlice("s2", "section", "Mailing address / phone", "570 685-4871", tokens=3, heading="Phone", raw_order=3),
        _FakeSlice("s3", "section", "Gustave Eiffel quick facts", "FULL NAME: Alexandre Gustave Eiffel BORN: December 15, 1832 BIRTHPLACE: Dijon, France", raw_order=0),
    ]
    order = r.rank_slices(q, slices, max_items=3)
    assert slices[order[0]].slice_id == "s3"


def test_v31_original_designer_beats_successor_and_filters_ticket_bookstore():
    r = HybridRanker()
    q = "biography birth year of the original Brooklyn Bridge designer as distinct from the chief engineer who took over"
    docs = [
        {
            "url": "https://www.rizzolibookstore.com/product/chief-engineer-washington-roebling",
            "title": "Chief Engineer book",
            "text": "Washington Roebling Brooklyn Bridge",
        },
        {
            "url": "https://www.britannica.com/biography/Washington-Augustus-Roebling",
            "title": "Washington Augustus Roebling",
            "text": "Washington Augustus Roebling (born May 26, 1837) under whose direction the Brooklyn Bridge was completed; designed by Roebling with his father.",
        },
        {
            "url": "https://www.britannica.com/biography/John-Augustus-Roebling",
            "title": "John Augustus Roebling",
            "text": "John Augustus Roebling (born June 12, 1806) original designer who designed the Brooklyn Bridge.",
        },
    ]
    ranked = r.rank_documents(q, docs, dedup=False)
    assert docs[ranked[0].index]["url"].endswith("John-Augustus-Roebling")
