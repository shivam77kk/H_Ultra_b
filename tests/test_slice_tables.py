from __future__ import annotations

from engine.slice import analyze_page


def test_rowspan_colspan_currency_merge_and_footnotes():
    html = """<!doctype html><html><head><title>Annual Balance Sheet</title></head><body>
    <h2>Consolidated Balance Sheets</h2>
    <p>(in millions of dollars, except share data)</p>
    <table>
      <caption>Assets Overview</caption>
      <thead>
        <tr><th rowspan="2">Line Item</th><th colspan="2">Fiscal Year Ended</th></tr>
        <tr><th>Feb 2, 2019</th><th>Feb 3, 2018</th></tr>
      </thead>
      <tbody>
        <tr><td>Merchandise inventories*</td><td>$</td><td>5,409</td><td>$</td><td>5,209</td></tr>
        <tr><td>Total current assets</td><td>$</td><td>10,203</td><td>$</td><td>10,485</td></tr>
        <tr><td>Cash and equivalents</td><td>$</td><td>1,980</td><td>$</td><td>1,101</td></tr>
        <tr><td>Property and equipment</td><td>$</td><td>2,510</td><td>$</td><td>2,421</td></tr>
        <tr><td>Goodwill</td><td>$</td><td>915</td><td>$</td><td>425</td></tr>
        <tr><td>Other assets</td><td>$</td><td>600</td><td>$</td><td>510</td></tr>
      </tbody>
    </table>
    <p>* Includes inbound inventory in transit.</p>
    </body></html>"""

    analysis = analyze_page(html, "http://example.org/filing.htm")
    tbl_slices = [s for s in analysis.slices if s.kind == "table"]
    assert len(tbl_slices) >= 1
    combined = "\n".join(s.content for s in tbl_slices)
    assert "in millions" in combined.lower()
    assert "$5,409" in combined
    assert "$10,203" in combined
    assert "Feb 2, 2019" in combined
    assert "inbound inventory" in combined.lower()

    # Verify stable deterministic slice_id across runs
    analysis2 = analyze_page(html, "http://example.org/filing.htm")
    assert [s.slice_id for s in analysis.slices] == [s.slice_id for s in analysis2.slices]


def test_long_table_emits_standalone_row_slices():
    rows_html = "".join(
        f"<tr><td>Widget Model {i}</td><td>{100 + i} ms</td><td>{10 + i}%</td></tr>" for i in range(18)
    )
    html = f"""<html><body><p>(values measured in milliseconds)</p>
    <table><thead><tr><th>Model</th><th>Latency p95</th><th>Error Rate</th></tr></thead>
    <tbody>{rows_html}</tbody></table>
    <p>Note: Single-node test run.</p></body></html>"""

    analysis = analyze_page(html, "http://example.org/bench.html")
    row_slices = [s for s in analysis.slices if s.kind == "table" and "Widget Model 12" in s.title]
    assert len(row_slices) == 1
    c = row_slices[0].content
    assert "| Latency p95 |" in c
    assert "| 112 ms |" in c
    assert "| Error Rate |" in c
    assert "| 22% |" in c
    assert "Note: Single-node test run." in c
