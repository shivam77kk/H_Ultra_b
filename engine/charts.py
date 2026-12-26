from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag

from engine.models import WarningItem, make_warning

_CHART_CONTAINER_RE = re.compile(r"\b(?:chart|graph|plot|highcharts|echarts|plotly|vega|recharts|apexchart|chartjs)\b", re.I)
_CHART_JSON_PATTERNS = [
    re.compile(r"(?:new\s+Chart\s*\([^,]+,\s*)(\{)", re.S),
    re.compile(r"(?:Highcharts\.chart\s*\([^,]+,\s*)(\{)", re.S),
    re.compile(r"(?:setOption\s*\(\s*)(\{)", re.S),
    re.compile(r"(?:Plotly\.newPlot\s*\([^,]+,\s*)(\[)", re.S),
    re.compile(r"(?:vegaEmbed\s*\([^,]+,\s*)(\{)", re.S),
    re.compile(r"(?:var|let|const)\s+(?:chartData|chartConfig|graphData|plotData)\s*=\s*([{\[])", re.S),
]
_NUM_RE = re.compile(r"^-?\$?\s*[\d,]+(?:\.\d+)?%?$")


@dataclass
class ExtractedChart:
    title: str
    content: str  # Markdown rows / structured text
    source: str  # figcaption | svg-text | script-json | linked-data | browser-instance | svg-geometry
    derived_from_geometry: bool = False
    warnings: list[WarningItem] = field(default_factory=list)
    data_links: list[str] = field(default_factory=list)


def _extract_balanced(text: str, start_idx: int, max_len: int = 120_000) -> Optional[str]:
    """Safely extract a balanced JSON/JS object or array literal without eval."""
    if start_idx >= len(text):
        return None
    opener = text[start_idx]
    closer = "}" if opener == "{" else "]" if opener == "[" else ""
    if not closer:
        return None
    depth = 0
    in_str: Optional[str] = None
    escaped = False
    end_limit = min(len(text), start_idx + max_len)
    for i in range(start_idx, end_limit):
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in {'"', "'"}:
            in_str = ch
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start_idx : i + 1]
    return None


def _relaxed_json_loads(raw: str) -> Optional[Any]:
    """Parse strict JSON or simple JS object literals (unquoted keys, single quotes, trailing commas)."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Strip JS comments
    s = re.sub(r"//[^\n]*", "", raw)
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    # Remove simple callback functions before trying JSON parse
    s = re.sub(r":\s*function\s*\([^)]*\)\s*\{[^}]*\}", ': ""', s)
    # Quote bare JS keys (safe heuristic)
    s = re.sub(r'([{,]\s*)([A-Za-z_$][A-Za-z0-9_$]*)\s*:', r'\1"\2":', s)
    # Convert single-quoted strings to double-quoted (when no embedded double quote)
    s = re.sub(r"'([^'\"\\]*)'", r'"\1"', s)
    # Strip trailing commas
    s = re.sub(r",\s*([}\]])", r"\1", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def _rows_from_chart_json(obj: Any, fallback_title: str = "") -> Optional[tuple[str, str]]:
    """Turn Chart.js / Highcharts / Plotly / Vega / generic JSON chart config into Markdown rows."""
    if isinstance(obj, dict):
        # Chart.js: {data: {labels: [...], datasets: [{label, data: [...]}]}} or {labels, datasets}
        data_node = obj.get("data") if isinstance(obj.get("data"), dict) and "datasets" in obj.get("data", {}) else obj
        if isinstance(data_node, dict) and isinstance(data_node.get("datasets"), list):
            labels = data_node.get("labels") or []
            datasets = [d for d in data_node["datasets"] if isinstance(d, dict)]
            if datasets:
                title = (
                    (obj.get("options") or {}).get("plugins", {}).get("title", {}).get("text")
                    or obj.get("title")
                    or fallback_title
                    or "Chart data"
                )
                if isinstance(title, dict):
                    title = title.get("text") or fallback_title or "Chart data"
                headers = ["Category"] + [str(d.get("label") or f"Series {i+1}") for i, d in enumerate(datasets)]
                max_len = max([len(labels)] + [len(d.get("data") or []) for d in datasets])
                if max_len == 0:
                    return None
                lines = [f"| {' | '.join(headers)} |", f"| {' | '.join(['---'] * len(headers))} |"]
                for idx in range(min(max_len, 60)):
                    cat = str(labels[idx]) if idx < len(labels) else f"Point {idx + 1}"
                    vals = []
                    for d in datasets:
                        arr = d.get("data") or []
                        v = arr[idx] if idx < len(arr) else ""
                        if isinstance(v, dict):
                            v = v.get("y", v.get("value", json.dumps(v)))
                        vals.append(str(v))
                    lines.append(f"| {cat} | {' | '.join(vals)} |")
                return str(title).strip(), "\n".join(lines)

        # Highcharts: {title:{text}, xAxis:{categories}, series:[{name, data}]}
        if isinstance(obj.get("series"), list) and obj["series"]:
            title_obj = obj.get("title")
            title = (title_obj.get("text") if isinstance(title_obj, dict) else title_obj) or fallback_title or "Chart data"
            cats = []
            x_axis = obj.get("xAxis")
            if isinstance(x_axis, dict):
                cats = x_axis.get("categories") or []
            elif isinstance(x_axis, list) and x_axis and isinstance(x_axis[0], dict):
                cats = x_axis[0].get("categories") or []
            series_list = [s for s in obj["series"] if isinstance(s, dict) and isinstance(s.get("data"), list)]
            if series_list:
                headers = ["Category"] + [str(s.get("name") or f"Series {i+1}") for i, s in enumerate(series_list)]
                max_len = max([len(cats)] + [len(s["data"]) for s in series_list])
                lines = [f"| {' | '.join(headers)} |", f"| {' | '.join(['---'] * len(headers))} |"]
                for idx in range(min(max_len, 60)):
                    cat = str(cats[idx]) if idx < len(cats) else None
                    vals = []
                    for s in series_list:
                        pt = s["data"][idx] if idx < len(s["data"]) else ""
                        if isinstance(pt, dict):
                            if cat is None and ("name" in pt or "x" in pt or "category" in pt):
                                cat = str(pt.get("name", pt.get("category", pt.get("x"))))
                            vals.append(str(pt.get("y", pt.get("value", ""))))
                        elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                            if cat is None:
                                cat = str(pt[0])
                            vals.append(str(pt[1]))
                        else:
                            vals.append(str(pt))
                    lines.append(f"| {cat if cat is not None else f'Point {idx+1}'} | {' | '.join(vals)} |")
                return str(title).strip(), "\n".join(lines)

        # Vega / Vega-Lite: {data: {values: [...]}}
        if isinstance(obj.get("data"), dict) and isinstance(obj["data"].get("values"), list):
            vals = [r for r in obj["data"]["values"] if isinstance(r, dict)]
            if vals:
                title = obj.get("title") or obj.get("description") or fallback_title or "Chart data"
                if isinstance(title, dict):
                    title = title.get("text") or fallback_title or "Chart data"
                keys = list(vals[0].keys())[:8]
                lines = [f"| {' | '.join(keys)} |", f"| {' | '.join(['---'] * len(keys))} |"]
                for r in vals[:60]:
                    lines.append(f"| {' | '.join(str(r.get(k, '')) for k in keys)} |")
                return str(title).strip(), "\n".join(lines)

        # ECharts: {xAxis: {data: [...]}, series: [...]}
        if isinstance(obj.get("xAxis"), dict) and isinstance(obj["xAxis"].get("data"), list) and isinstance(obj.get("series"), list):
            return _rows_from_chart_json(
                {"title": obj.get("title"), "xAxis": {"categories": obj["xAxis"]["data"]}, "series": obj["series"]},
                fallback_title=fallback_title,
            )

    # Plotly traces array: [{name, x:[...], y:[...]}]
    if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj):
        if any("x" in x and "y" in x for x in obj):
            traces = [x for x in obj if isinstance(x.get("x"), list) and isinstance(x.get("y"), list)]
            if traces:
                xs = traces[0]["x"]
                headers = ["X"] + [str(t.get("name") or f"Series {i+1}") for i, t in enumerate(traces)]
                lines = [f"| {' | '.join(headers)} |", f"| {' | '.join(['---'] * len(headers))} |"]
                for idx in range(min(len(xs), 60)):
                    vals = [str(t["y"][idx]) if idx < len(t["y"]) else "" for t in traces]
                    lines.append(f"| {xs[idx]} | {' | '.join(vals)} |")
                return fallback_title or "Plot series", "\n".join(lines)
        # List of record dicts [{label:..., value:...}]
        if len(obj) >= 2 and all(len(x) <= 8 for x in obj[:5]):
            keys = list(obj[0].keys())[:8]
            if any(isinstance(obj[0].get(k), (int, float)) for k in keys):
                lines = [f"| {' | '.join(keys)} |", f"| {' | '.join(['---'] * len(keys))} |"]
                for r in obj[:60]:
                    lines.append(f"| {' | '.join(str(r.get(k, '')) for k in keys)} |")
                return fallback_title or "Chart data", "\n".join(lines)
    return None


def _csv_to_markdown(csv_text: str, title: str = "Linked CSV data") -> Optional[ExtractedChart]:
    rows = list(csv.reader(io.StringIO(csv_text.strip())))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if len(rows) < 2:
        return None
    header = rows[0][:10]
    lines = [f"| {' | '.join(c.strip() for c in header)} |", f"| {' | '.join(['---'] * len(header))} |"]
    for r in rows[1:61]:
        padded = [c.strip() for c in r[: len(header)]] + [""] * max(0, len(header) - len(r))
        lines.append(f"| {' | '.join(padded)} |")
    return ExtractedChart(title=title, content="\n".join(lines), source="linked-data")


def _extract_svg_geometry(svg: Tag, title: str) -> Optional[ExtractedChart]:
    """Interpolate bar/point values from SVG axes + geometry. Always marks as derived."""
    # Parse numeric axis ticks from <text x=... y=...>
    y_ticks: list[tuple[float, float]] = []  # (pixel_y, numeric_val)
    x_labels: list[tuple[float, str]] = []  # (pixel_x, label)
    for t in svg.find_all("text"):
        txt = t.get_text(" ", strip=True)
        if not txt:
            continue
        xs = t.get("x")
        ys = t.get("y")
        if xs is None or ys is None:
            continue
        try:
            px = float(str(xs).split()[0])
            py = float(str(ys).split()[0])
        except ValueError:
            continue
        clean_num = txt.replace(",", "").replace("$", "").replace("%", "").strip()
        if _NUM_RE.match(txt) and re.fullmatch(r"-?\d+(?:\.\d+)?", clean_num):
            y_ticks.append((py, float(clean_num)))
        elif len(txt) <= 24:
            x_labels.append((px, txt))

    if len(y_ticks) < 2:
        return None
    # Keep leftmost cluster of y-axis ticks (vertical axis)
    y_ticks_sorted = sorted(y_ticks, key=lambda p: p[0])
    # Fit simple linear scale from top tick to bottom tick
    top_py, top_val = y_ticks_sorted[0]
    bot_py, bot_val = y_ticks_sorted[-1]
    if abs(bot_py - top_py) < 10 or top_val == bot_val:
        return None

    def _y_to_val(py: float) -> float:
        ratio = (bot_py - py) / (bot_py - top_py)
        return bot_val + ratio * (top_val - bot_val)

    bars: list[tuple[float, float, str]] = []
    for rect in svg.find_all("rect"):
        try:
            rx = float(rect.get("x", "0"))
            ry = float(rect.get("y", "0"))
            rw = float(rect.get("width", "0"))
            rh = float(rect.get("height", "0"))
        except ValueError:
            continue
        # Ignore background canvas rects
        if rh <= 0 or rw <= 0 or rw > 300:
            continue
        if abs(ry - top_py) < 2 and abs((ry + rh) - bot_py) < 2:
            continue
        label = str(rect.get("data-label") or rect.get("aria-label") or "").strip()
        if not label and x_labels:
            cx = rx + rw / 2.0
            nearest = min(x_labels, key=lambda xl: abs(xl[0] - cx))
            if abs(nearest[0] - cx) < 60:
                label = nearest[1]
        val = round(_y_to_val(ry), 2)
        bars.append((rx, val, label or f"Bar {len(bars) + 1}"))

    if not bars:
        # Try circle/scatter points
        for circ in svg.find_all("circle"):
            try:
                cx = float(circ.get("cx", "0"))
                cy = float(circ.get("cy", "0"))
                cr = float(circ.get("r", "0"))
            except ValueError:
                continue
            if cr <= 0 or cr > 20:
                continue
            label = str(circ.get("data-label") or circ.get("aria-label") or "").strip()
            if not label and x_labels:
                nearest = min(x_labels, key=lambda xl: abs(xl[0] - cx))
                if abs(nearest[0] - cx) < 60:
                    label = nearest[1]
            bars.append((cx, round(_y_to_val(cy), 2), label or f"Point {len(bars) + 1}"))

    if not bars:
        return None
    bars.sort(key=lambda b: b[0])
    lines = [
        "| Label | Value (derived) |",
        "| --- | --- |",
        *[f"| {lbl} | {val:g} |" for _, val, lbl in bars[:50]],
    ]
    return ExtractedChart(
        title=title,
        content="\n".join(lines),
        source="svg-geometry",
        derived_from_geometry=True,
        warnings=[
            make_warning("other", "Chart values derived from SVG geometry interpolation; verify against source data.")
        ],
    )


def extract_charts(raw_html: str, base_url: str = "", extra_json_payloads: Optional[list[tuple[str, Any]]] = None) -> list[ExtractedChart]:
    """Extract charts using priority ladder: figcaption/SVG/aria/data-* -> script JSON -> linked CSV/JSON -> geometry."""
    charts: list[ExtractedChart] = []
    if not raw_html or raw_html.lstrip().startswith("<?xml"):
        return charts
    soup = BeautifulSoup(raw_html[:2_000_000], "lxml")

    # 1. Inspect <figure> / chart containers / <svg>
    for svg in soup.find_all("svg"):
        # Skip tiny UI icons (<= 24px or <= 2 primitives with no text/title/data-*)
        try:
            w = float(re.sub(r"[^0-9.]", "", str(svg.get("width") or "0")) or 0)
            h = float(re.sub(r"[^0-9.]", "", str(svg.get("height") or "0")) or 0)
        except ValueError:
            w = h = 0
        vb = str(svg.get("viewBox") or svg.get("viewbox") or "").split()
        if w == 0 and h == 0 and len(vb) == 4:
            try:
                w, h = float(vb[2]), float(vb[3])
            except ValueError:
                pass
        svg_title = ""
        title_el = svg.find("title")
        if title_el:
            svg_title = title_el.get_text(" ", strip=True)
        desc_el = svg.find("desc")
        svg_desc = desc_el.get_text(" ", strip=True) if desc_el else ""
        aria = str(svg.get("aria-label") or "").strip()

        figcaption_txt = ""
        parent_fig = svg.find_parent("figure")
        if parent_fig:
            fc = parent_fig.find("figcaption")
            if fc:
                figcaption_txt = fc.get_text(" ", strip=True)

        data_points: list[tuple[str, str, str]] = []
        for el in svg.find_all(True):
            dv = el.get("data-value") or el.get("data-y")
            dl = el.get("data-label") or el.get("data-x") or el.get("aria-label")
            ds = el.get("data-series") or ""
            if dv is not None:
                data_points.append((str(dl or "").strip(), str(dv).strip(), str(ds).strip()))

        texts = [" ".join(t.get_text(" ", strip=True).split()) for t in svg.find_all("text")]
        texts = [t for t in texts if t]

        # Skip small decorative icons and brand/wordmark logos (e.g. "Medium Logo")
        if (0 < w <= 48 and 0 < h <= 48) and not data_points and not figcaption_txt:
            continue
        if re.search(r"\b(?:logo|wordmark|favicon|avatar|badge|icon|lock|menu|search|close|arrow|chevron)\b", f"{svg_title} {aria}", re.I) and not data_points and not figcaption_txt:
            continue
        if not data_points and not figcaption_txt and len(texts) < 2 and len(svg_title.split()) <= 1 and not re.search(r"\d", f"{svg_title} {aria} {svg_desc}"):
            continue
        if not (svg_title or svg_desc or aria or figcaption_txt or data_points or len(texts) >= 4):
            continue

        chart_title = svg_title or aria or figcaption_txt[:100] or "Chart"
        if data_points:
            has_series = any(s for _, _, s in data_points)
            if has_series:
                lines = ["| Label | Series | Value |", "| --- | --- | --- |"]
                for dl, dv, ds in data_points[:60]:
                    lines.append(f"| {dl or '-'} | {ds or '-'} | {dv} |")
            else:
                lines = ["| Label | Value |", "| --- | --- |"]
                for dl, dv, _ in data_points[:60]:
                    lines.append(f"| {dl or '-'} | {dv} |")
            meta = " ".join(x for x in [figcaption_txt, svg_desc] if x and x != chart_title)
            body = (f"{meta}\n\n" if meta else "") + "\n".join(lines)
            charts.append(ExtractedChart(title=chart_title, content=body, source="svg-text"))
            continue

        # Try SVG geometry interpolation before falling back to raw label dump
        geom = _extract_svg_geometry(svg, chart_title)
        if geom is not None:
            meta = " ".join(x for x in [figcaption_txt, svg_desc] if x and x != chart_title)
            if meta:
                geom.content = f"{meta}\n\n{geom.content}"
            charts.append(geom)
            continue

        # Metadata/text summary fallback
        parts = [p for p in [figcaption_txt, svg_desc, aria if aria != chart_title else ""] if p]
        if texts:
            parts.append("SVG labels: " + " | ".join(texts[:40]))
        if parts:
            charts.append(ExtractedChart(title=chart_title, content="\n".join(parts), source="figcaption" if figcaption_txt else "svg-text"))

    # 2. Chart config JSON in <script> tags
    for script in soup.find_all("script"):
        s_type = str(script.get("type") or "").lower()
        body = script.string or script.get_text() or ""
        if not body or len(body) < 20:
            continue
        if "json" in s_type and s_type != "application/ld+json":
            parsed = _relaxed_json_loads(body.strip())
            if parsed is not None:
                res = _rows_from_chart_json(parsed)
                if res:
                    charts.append(ExtractedChart(title=res[0], content=res[1], source="script-json"))
            continue
        for pat in _CHART_JSON_PATTERNS:
            for m in pat.finditer(body):
                raw_obj = _extract_balanced(body, m.start(1))
                if not raw_obj:
                    continue
                parsed = _relaxed_json_loads(raw_obj)
                if parsed is not None:
                    res = _rows_from_chart_json(parsed)
                    if res:
                        charts.append(ExtractedChart(title=res[0], content=res[1], source="script-json"))

    # 3. Linked CSV/JSON data files referenced near charts or via data-* attributes
    data_links: list[str] = []
    for el in soup.find_all(["a", "div", "canvas", "figure", "section"]):
        for attr in ("href", "data-csv", "data-json", "data-src", "data-data-url"):
            val = el.get(attr)
            if not isinstance(val, str) or not val.strip():
                continue
            low = val.lower()
            if re.search(r"\.(?:csv|tsv|json)(?:\?|$)", low) or (
                attr != "href" and _CHART_CONTAINER_RE.search(" ".join(el.get("class") or []))
            ):
                abs_u = urljoin(base_url, val.strip()) if base_url else val.strip()
                if abs_u.startswith(("http://", "https://")) and abs_u not in data_links:
                    data_links.append(abs_u)

    if data_links and not any(c.source == "script-json" for c in charts):
        # Record discovered links so fetch/slice can hydrate them asynchronously
        charts_with_links = ExtractedChart(
            title="Linked chart dataset",
            content="Data source links: " + ", ".join(data_links[:4]),
            source="linked-data",
            data_links=data_links[:4],
        )
        charts.append(charts_with_links)

    # 4. Browser-extracted live JS chart instances (Chart.js / Highcharts)
    if extra_json_payloads:
        for src_url, payload in extra_json_payloads:
            if src_url.endswith("#__chart_instances__") and isinstance(payload, list):
                for inst in payload:
                    res = _rows_from_chart_json(inst)
                    if res:
                        charts.append(ExtractedChart(title=res[0], content=res[1], source="browser-instance"))

    # Deduplicate charts with identical content
    uniq: list[ExtractedChart] = []
    seen: set[str] = set()
    for c in charts:
        sig = f"{c.title.lower()[:40]}|{c.content[:120]}"
        if sig not in seen:
            seen.add(sig)
            uniq.append(c)
    return uniq


def parse_linked_dataset(text: str, content_type: str, url: str) -> Optional[ExtractedChart]:
    """Turn a fetched CSV or JSON dataset into Markdown rows."""
    ct = content_type.lower()
    if "csv" in ct or url.lower().endswith(".csv"):
        return _csv_to_markdown(text, title=url.rsplit("/", 1)[-1] or "CSV chart data")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    res = _rows_from_chart_json(obj, fallback_title=url.rsplit("/", 1)[-1] or "JSON chart data")
    if res:
        return ExtractedChart(title=res[0], content=res[1], source="linked-data")
    return None
