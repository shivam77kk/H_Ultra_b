from __future__ import annotations

from pathlib import Path

import pymupdf

from engine.cache import WatchStore
from engine.constraints import constraint_score_adjustment, parse_query_constraints
from engine.dates import RuleEvent, extract_version_info, filter_release_timeline
from engine.multihop import decompose_query
from engine.rank import ranker
from engine.slice import PageSlice, analyze_page, analyze_pdf
from engine.verify import analyze_claim_support


def test_pdf_text_and_table_extraction():
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 60), "Proceedings Front Matter - Annual Conference", fontsize=14)
    page.insert_text((50, 95), "Total accepted main conference papers: 1,042 out of 4,510 submissions.", fontsize=11)
    # Draw simple grid table so PyMuPDF find_tables detects rows/cols
    y0, x0 = 140, 50
    col_w, row_h = 160, 26
    data = [["Track", "Submitted", "Accepted"], ["Main Long", "3200", "710"], ["Main Short", "1310", "332"]]
    for r_idx, row in enumerate(data):
        for c_idx, val in enumerate(row):
            rect = pymupdf.Rect(x0 + c_idx * col_w, y0 + r_idx * row_h, x0 + (c_idx + 1) * col_w, y0 + (r_idx + 1) * row_h)
            page.draw_rect(rect)
            page.insert_text((rect.x0 + 6, rect.y0 + 17), val, fontsize=10)
    raw = doc.tobytes()
    doc.close()

    res = analyze_pdf(raw, "http://example.org/front.pdf")
    assert len(res.slices) >= 1
    blob = "\n".join(s.content for s in res.slices)
    assert "1,042" in blob or "1042" in blob
    assert any(s.kind == "table" and "710" in s.content for s in res.slices)


def test_negative_exclusion_and_paired_table_rows():
    q = "In the 2023 report Balance Sheets, give Cash and cash equivalents and Short-term investments as two separate lines; use the balance sheet line, not the goodwill note, and don't substitute the combined subtotal."
    qc = parse_query_constraints(q)
    assert qc.wants_face_table is True
    assert any("goodwill note" in p for p in qc.excluded_phrases)
    assert len(qc.paired_targets) == 2

    face_bonus = constraint_score_adjustment("Consolidated Balance Sheets", "Balance Sheets", "Goodwill: $67,886", qc)
    note_pen = constraint_score_adjustment("Note 9 - Goodwill Note", "Notes to Financial Statements", "Goodwill rollforward", qc)
    assert face_bonus > 0 and note_pen < -0.5

    # Ensure paired row diversification picks BOTH Cash AND Short-term investments
    slices = [
        PageSlice(slice_id="s1", kind="table", title="Cash and cash equivalents", content="Cash and cash equivalents: $34,704", tokens=20),
        PageSlice(slice_id="s2", kind="table", title="Cash detail", content="Cash held in foreign accounts: $22,000", tokens=20),
        PageSlice(slice_id="s3", kind="table", title="Cash flow operating", content="Cash provided by operations: $87,000", tokens=20),
        PageSlice(slice_id="s4", kind="table", title="Short-term investments", content="Short-term investments: $76,558", tokens=20),
    ]
    top = ranker.rank_slices(q, slices, max_items=2)
    picked_ids = {slices[i].slice_id for i in top}
    assert "s1" in picked_ids and "s4" in picked_ids


def test_version_as_of_cutoff_excludes_future_rc_and_patch():
    assert extract_version_info("Release 5.2.0 final") == (5, 2, 0, False)
    assert extract_version_info("Release 5.2rc1 preview") == (5, 2, 0, True)
    assert extract_version_info("Release 5.1.4 maintenance patch") == (5, 1, 4, False)

    evs = [
        RuleEvent(kind="effective", text="Series 6.0.0 released", start_date="2026-04-01"),
        RuleEvent(kind="effective", text="Series 5.2rc1 release candidate", start_date="2025-03-10"),
        RuleEvent(kind="effective", text="Series 5.2.3 patch release", start_date="2025-06-15"),
        RuleEvent(kind="effective", text="Series 5.2.0 initial stable release", start_date="2025-04-02"),
        RuleEvent(kind="effective", text="Series 4.2.0 initial stable release", start_date="2023-04-03"),
    ]
    kept = filter_release_timeline(evs, as_of="2025-12-31", exclude_prerelease=True, exclude_patch=True)
    assert [e.start_date for e in kept] == ["2025-04-02", "2023-04-03"]


def test_majority_boundary_and_subtle_judicial_polarity():
    passages = [
        ("Syllabus", "Summary note: segregated facilities were challenged as unequal."),
        ("Opinion", "Chief Justice delivered the opinion of the Court. We conclude that in the field of public education the doctrine of separate but equal has no place. Separate educational facilities are inherently unequal."),
        ("Dissent", "Justice Doe, dissenting: Segregated public schools can provide equal educational facilities in practice."),
    ]
    q = 'A brief cites a case for this claim: "Racially segregated public schools can provide equal educational facilities." Answer supported or contradicted, and give the exact sentence from the majority opinion.'
    v = analyze_claim_support(q, passages)
    assert v.stance == "contradicted"
    assert v.deciding_role == "holding"
    assert ("inherently unequal" in v.deciding_sentence.lower()) or ("has no place" in v.deciding_sentence.lower())
    assert "in practice" not in v.deciding_sentence.lower()  # must NOT pick dissent!

    # Cross-modal "need not" vs "must be accompanied by warning"
    p2 = [("Opinion", "Chief Justice delivered the opinion of the Court. The warning of the right to remain silent must be accompanied by the explanation that anything said can and will be used against the individual in court.")]
    q2 = 'A brief cites a case for this claim: "To explain the right to remain silent, police need not tell a suspect that their statements can be used against them in court." Answer supported or contradicted.'
    v2 = analyze_claim_support(q2, p2)
    assert v2.stance == "contradicted"


def test_large_ixbrl_fast_table_extraction():
    filler = "<p>" + ("Standard disclosure note text. " * 25) + "</p>"
    big_html = (
        "<html><head><title>Form 10-K</title></head><body>"
        "<ix:header><ix:hidden><ix:nonNumeric>HUGE HIDDEN XBRL</ix:nonNumeric></ix:hidden></ix:header>"
        "<ix:nonFraction name='us-gaap:Assets' scale='6'>1000</ix:nonFraction>"
        + filler * 1600  # > 1.2 MB!
        + "<h2>Consolidated Balance Sheets</h2>"
        "<table><tr><th>Item</th><th>2023</th><th>2022</th></tr>"
        "<tr><td>Total current assets</td><td>$</td><td>143,566</td><td>$</td><td>135,405</td></tr>"
        "<tr><td>Goodwill</td><td>$</td><td>67,886</td><td>$</td><td>67,524</td></tr></table>"
        "</body></html>"
    )
    assert len(big_html) > 1_200_000
    a = analyze_page(big_html, "http://example.org/10k.htm")
    assert any(s.kind == "table" and "$67,886" in s.content for s in a.slices)
    assert any("in millions" in s.content.lower() for s in a.slices if s.kind == "table")
    assert all("HUGE HIDDEN XBRL" not in s.content for s in a.slices)


async def test_multihop_designer_and_namesake_patterns():
    q = "Who designed the original Apex Bridge, as distinct from the chief engineer who took over after his death? Give that designer's name and birth year, the year the Bayfront Bridge opened, and the difference between those calendar years."
    subs = await decompose_query(q)
    assert len(subs) >= 2
    labels = " | ".join(s.query.lower() for s in subs)
    assert "apex bridge" in labels


def test_watch_store_reports_changed_page(tmp_path: Path):
    ws = WatchStore(path=tmp_path / "watch.json")
    url = "http://example.org/pkg"
    first = ws.check_and_update(url, "anon", etag="v1", body_text="<html><body><p>Current stable version is 6.1.</p></body></html>")
    assert first is None
    same = ws.check_and_update(url, "anon", etag="v1", body_text="<html><body><p>Current stable version is 6.1.</p></body></html>")
    assert same is None
    changed = ws.check_and_update(url, "anon", etag="v2", body_text="<html><body><p>Current stable version is 6.2.</p></body></html>")
    assert changed is not None and "6.1" in changed and "6.2" in changed


def test_query_rewrite_and_sup_reference_cleanup():
    from engine.constraints import rewrite_search_query

    q_claim = 'A brief cites Example v. Agency, 500 U.S. 1 (2000) for this claim: "Long verbose claim sentence asserted by party." Answer supported or contradicted, and quote the exact sentence from the majority opinion.'
    rw = rewrite_search_query(q_claim)
    assert "Example v. Agency" in rw
    assert "Long verbose claim" not in rw
    assert "supported or contradicted" not in rw.lower()

    html = '<html><body><table><tr><th>Country</th><th>Medals</th></tr><tr><td>Alpha<sup class="reference">[1]</sup></td><td>42<sup>[a]</sup></td></tr></table></body></html>'
    a = analyze_page(html, "http://example.org/table")
    txt = "\n".join(s.content for s in a.slices if s.kind == "table")
    assert "Alpha" in txt and "42" in txt
    assert "[1]" not in txt and "[a]" not in txt
