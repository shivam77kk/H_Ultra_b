from __future__ import annotations

from engine.charts import extract_charts, parse_linked_dataset


def test_chartjs_script_json_extraction():
    html = """<html><body><canvas id="c"></canvas><script>
    new Chart(document.getElementById('c'), {
      type: 'bar',
      data: {
        labels: ['Q1', 'Q2', 'Q3'],
        datasets: [{ label: 'Revenue ($M)', data: [12.5, 18.2, 21.0] }]
      },
      options: { plugins: { title: { text: 'Quarterly Revenue' } } }
    });
    </script></body></html>"""
    charts = extract_charts(html)
    assert len(charts) == 1
    assert charts[0].source == "script-json"
    assert charts[0].derived_from_geometry is False
    assert "Quarterly Revenue" in charts[0].title
    assert "| Q2 | 18.2 |" in charts[0].content


def test_svg_data_attrs_and_figcaption():
    html = """<html><body><figure>
    <svg width="320" height="200" aria-label="Accepted Papers">
      <title>Conference Papers</title>
      <rect data-label="2024" data-value="940" x="20" y="60" width="40" height="100"/>
      <rect data-label="2025" data-value="1024" x="80" y="40" width="40" height="120"/>
    </svg>
    <figcaption>Main conference papers accepted per year.</figcaption>
    </figure></body></html>"""
    charts = extract_charts(html)
    assert len(charts) == 1
    assert "1024" in charts[0].content
    assert charts[0].derived_from_geometry is False


def test_svg_geometry_interpolation_warns_derived():
    html = """<html><body>
    <svg width="300" height="220">
      <title>Latency Comparison</title>
      <text x="10" y="20">100</text>
      <text x="10" y="200">0</text>
      <text x="100" y="215">Alpha</text>
      <text x="180" y="215">Beta</text>
      <rect x="85" y="110" width="30" height="90"/>
      <rect x="165" y="56" width="30" height="144"/>
    </svg></body></html>"""
    charts = extract_charts(html)
    assert len(charts) == 1
    assert charts[0].derived_from_geometry is True
    assert any("derived" in w.detail.lower() for w in charts[0].warnings)
    assert "50" in charts[0].content
    assert "80" in charts[0].content


def test_linked_csv_parser():
    csv_txt = "Year,Throughput\n2024,4200\n2025,6800\n"
    ch = parse_linked_dataset(csv_txt, "text/csv", "http://example.org/data/metrics.csv")
    assert ch is not None
    assert "| 2025 | 6800 |" in ch.content
