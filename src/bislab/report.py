"""Self-contained HTML report rendering.

No template engine, no CDN, no JavaScript. Every page is a single file with inline
CSS and inline SVG so it opens offline and survives being emailed around. All
data-derived strings pass through :func:`html.escape`.
"""

from __future__ import annotations

import math
from html import escape
from pathlib import Path

from .cases.base import CaseResult, Chart

PALETTE = ("#b4552d", "#2f6f6a", "#8a6a1f", "#5b4b8a")
CASE_ORDER = (
    ("basket", "Basket affinity"),
    ("support", "Support staffing"),
    ("attribution", "Attribution"),
    ("demand", "Demand backtest"),
    ("process", "Process mining"),
)

CSS = """
:root {
  --paper: #f7f4ee;
  --ink: #211d19;
  --muted: #6b625a;
  --rule: #d9d0c3;
  --accent: #b4552d;
  --teal: #2f6f6a;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
  line-height: 1.55;
}
main { max-width: 880px; margin: 0 auto; padding: 48px 28px 96px; }
a { color: var(--teal); }
.masthead {
  display: flex; justify-content: space-between; gap: 16px; align-items: baseline;
  border-bottom: 2px solid var(--ink); padding-bottom: 10px; margin-bottom: 34px;
  font-family: ui-sans-serif, system-ui, "Segoe UI", sans-serif;
  font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase;
}
.masthead a { text-decoration: none; color: var(--ink); }
h1 { font-size: 2.35rem; line-height: 1.15; margin: 0 0 10px; font-weight: 600; }
h2 {
  font-family: ui-sans-serif, system-ui, "Segoe UI", sans-serif;
  font-size: 0.82rem; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--muted); margin: 44px 0 14px; font-weight: 600;
}
.question { font-size: 1.12rem; color: var(--muted); font-style: italic; margin: 0 0 18px; }
.headline { font-size: 1.18rem; max-width: 68ch; border-left: 3px solid var(--accent); padding-left: 16px; }
.metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 14px; margin: 30px 0; }
.metric { border-top: 1px solid var(--rule); padding-top: 10px; }
.metric .label { font-family: ui-sans-serif, system-ui, sans-serif; font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }
.metric .value { font-size: 1.55rem; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }
.metric .note { font-size: 0.8rem; color: var(--muted); }
figure { margin: 26px 0 8px; }
figcaption { font-size: 0.85rem; color: var(--muted); margin-top: 8px; }
svg { width: 100%; height: auto; display: block; }
table { border-collapse: collapse; width: 100%; font-size: 0.9rem; font-variant-numeric: tabular-nums; }
th { text-align: left; font-family: ui-sans-serif, system-ui, sans-serif; font-size: 11px; letter-spacing: 0.07em; text-transform: uppercase; color: var(--muted); border-bottom: 1px solid var(--ink); padding: 6px 10px 6px 0; }
td { border-bottom: 1px solid var(--rule); padding: 7px 10px 7px 0; vertical-align: top; }
td.num, th.num { text-align: right; padding-right: 18px; }
.table-note { font-size: 0.8rem; color: var(--muted); margin: 6px 0 0; }
.notes { max-width: 72ch; }
.notes p { margin: 0 0 10px; }
.provenance { margin-top: 56px; border-top: 1px solid var(--rule); padding-top: 14px; font-size: 0.8rem; color: var(--muted); font-family: ui-sans-serif, system-ui, sans-serif; }
.cases { list-style: none; padding: 0; margin: 26px 0 0; }
.cases li { border-top: 1px solid var(--rule); padding: 20px 0; }
.cases .num { font-family: ui-sans-serif, system-ui, sans-serif; font-size: 12px; color: var(--muted); letter-spacing: 0.1em; }
.cases h2 { margin: 2px 0 6px; text-transform: none; letter-spacing: 0; font-size: 1.25rem; font-family: inherit; color: var(--ink); font-weight: 600; }
.cases p { margin: 0 0 6px; color: var(--muted); }
details { margin-top: 10px; font-size: 0.82rem; }
summary { cursor: pointer; color: var(--muted); }
.lede { font-size: 1.05rem; max-width: 64ch; }
"""


def _svg(chart: Chart) -> str:
    expected = len(chart.categories)
    if any(len(series.values) != expected for series in chart.series):
        raise ValueError("every chart series must have one value per category")
    width, height = 720, 340
    rotated = any(len(label) > 12 for label in chart.categories)
    left, right, top, bottom = 64, 18, 20, 104 if rotated else 78
    plot_w, plot_h = width - left - right, height - top - bottom
    maximum = chart.maximum()
    ceiling = _nice_ceiling(maximum)
    n = len(chart.categories)
    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape(chart.title)}" xmlns="http://www.w3.org/2000/svg">',
        f"<title>{escape(chart.title)}</title>",
        f"<desc>{escape(chart.caption)}</desc>",
    ]
    for tick in range(5):
        value = ceiling * tick / 4
        y = top + plot_h - plot_h * tick / 4
        parts.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" '
            f'stroke="#d9d0c3" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" '
            f'fill="#6b625a" font-family="ui-sans-serif, system-ui, sans-serif">'
            f"{escape(_tick_label(value, chart.unit))}</text>"
        )
    baseline = top + plot_h
    parts.append(
        f'<line x1="{left}" x2="{width - right}" y1="{baseline}" y2="{baseline}" '
        f'stroke="#211d19" stroke-width="1"/>'
    )
    step = max(1, math.ceil(n / 14))
    for index, label in enumerate(chart.categories):
        if index % step and index != n - 1:
            continue
        x = _slot_center(index, n, left, plot_w)
        if rotated:
            parts.append(
                f'<text transform="rotate(-32 {x:.1f} {baseline + 16})" x="{x:.1f}" '
                f'y="{baseline + 16}" text-anchor="end" font-size="10" fill="#6b625a" '
                f'font-family="ui-sans-serif, system-ui, sans-serif">'
                f"{escape(_trim(label, 26))}</text>"
            )
        else:
            parts.append(
                f'<text x="{x:.1f}" y="{baseline + 16}" text-anchor="middle" font-size="10" '
                f'fill="#6b625a" font-family="ui-sans-serif, system-ui, sans-serif">'
                f"{escape(_trim(label, 14))}</text>"
            )
    if chart.kind == "lines":
        parts.extend(_line_series(chart, left, top, plot_w, plot_h, ceiling, n))
    else:
        parts.extend(_bar_series(chart, left, top, plot_w, plot_h, ceiling, n))
    legend_y = height - 14
    for index, series in enumerate(chart.series):
        x = left + index * 150
        color = PALETTE[index % len(PALETTE)]
        parts.append(f'<rect x="{x}" y="{legend_y - 9}" width="10" height="10" fill="{color}"/>')
        parts.append(
            f'<text x="{x + 16}" y="{legend_y}" font-size="11" fill="#211d19" '
            f'font-family="ui-sans-serif, system-ui, sans-serif">{escape(series.name)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _bar_series(
    chart: Chart, left: float, top: float, plot_w: float, plot_h: float, ceiling: float, n: int
) -> list[str]:
    parts: list[str] = []
    count = len(chart.series)
    slot = plot_w / max(1, n)
    bar_w = min(38.0, slot * 0.8 / count)
    group_w = bar_w * count
    for index in range(n):
        base_x = left + slot * index + (slot - group_w) / 2
        for s_index, series in enumerate(chart.series):
            value = series.values[index]
            if value <= 0:
                continue
            bar_h = plot_h * min(1.0, value / ceiling)
            x = base_x + s_index * bar_w
            parts.append(
                f'<rect x="{x:.1f}" y="{top + plot_h - bar_h:.1f}" width="{max(1.0, bar_w - 1):.1f}" '
                f'height="{bar_h:.1f}" fill="{PALETTE[s_index % len(PALETTE)]}">'
                f"<title>{escape(series.name)} — {escape(chart.categories[index])}: "
                f"{escape(_tick_label(value, chart.unit))}</title></rect>"
            )
    return parts


def _line_series(
    chart: Chart, left: float, top: float, plot_w: float, plot_h: float, ceiling: float, n: int
) -> list[str]:
    parts: list[str] = []
    denominator = max(1, n - 1)
    for s_index, series in enumerate(chart.series):
        color = PALETTE[s_index % len(PALETTE)]
        points = " ".join(
            f"{left + plot_w * i / denominator:.1f},"
            f"{top + plot_h - plot_h * min(1.0, v / ceiling):.1f}"
            for i, v in enumerate(series.values)
        )
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.4" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for i, v in enumerate(series.values):
            cx = left + plot_w * i / denominator
            cy = top + plot_h - plot_h * min(1.0, v / ceiling)
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.4" fill="{color}">'
                f"<title>{escape(series.name)} — {escape(chart.categories[i])}: "
                f"{escape(_tick_label(v, chart.unit))}</title></circle>"
            )
    return parts


def _slot_center(index: int, n: int, left: float, plot_w: float) -> float:
    if n <= 1:
        return left + plot_w / 2
    return left + plot_w * (index + 0.5) / n


def _nice_ceiling(value: float) -> float:
    if value <= 0:
        return 1.0
    magnitude = float(10 ** math.floor(math.log10(value)))
    for candidate in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if value <= candidate * magnitude:
            return candidate * magnitude
    return 10 * magnitude


def _tick_label(value: float, unit: str) -> str:
    if unit == "$" and value >= 1000:
        return f"${value / 1000:,.0f}k"
    if unit == "%":
        return f"{value:.0f}%"
    if value >= 1000:
        return f"{value / 1000:,.0f}k"
    if value >= 10 or value == int(value):
        return f"{value:,.0f}"
    return f"{value:.1f}"


def _trim(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _chart_table(chart: Chart) -> str:
    header = "".join(f"<th>{escape(category)}</th>" for category in chart.categories)
    rows = "".join(
        f"<tr><th>{escape(series.name)}</th>"
        + "".join(f'<td class="num">{escape(_tick_label(v, chart.unit))}</td>' for v in series.values)
        + "</tr>"
        for series in chart.series
    )
    return (
        '<details class="chart-data"><summary>Chart data as a table</summary>'
        f'<table><thead><tr><th>{escape(chart.title)}</th>{header}</tr></thead>'
        f"<tbody>{rows}</tbody></table></details>"
    )


def _masthead(position: int | None) -> str:
    tail = "Index" if position is None else f"Case {position:02d} of {len(CASE_ORDER):02d}"
    return (
        '<div class="masthead">'
        '<a href="index.html">BIS Analytics Lab</a>'
        f"<span>{escape(tail)}</span>"
        "</div>"
    )


def render_case(result: CaseResult, position: int) -> str:
    parts: list[str] = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{escape(result.title)} — BIS Analytics Lab</title>",
        f"<style>{CSS}</style></head><body><main>",
        _masthead(position),
        f"<h1>{escape(result.title)}</h1>",
        f'<p class="question">{escape(result.question)}</p>',
        f'<p class="headline">{escape(result.headline)}</p>',
        '<section class="metrics">',
    ]
    for metric in result.metrics:
        note = f'<div class="note">{escape(metric.note)}</div>' if metric.note else ""
        parts.extend(
            (
                '<div class="metric">',
                f'<div class="label">{escape(metric.label)}</div>',
                f'<div class="value">{escape(metric.value)}</div>',
                note,
                "</div>",
            )
        )
    parts.append("</section>")
    if result.chart is not None:
        parts.extend(
            (
                "<figure>",
                _svg(result.chart),
                f"<figcaption>{escape(result.chart.caption)}</figcaption>",
                _chart_table(result.chart),
                "</figure>",
            )
        )
    for index, table in enumerate(result.tables):
        parts.extend((f"<h2>{escape(table.title)}</h2>", "<table><thead><tr>"))
        parts.extend(f"<th>{escape(column)}</th>" for column in table.columns)
        parts.append("</tr></thead><tbody>")
        for row in table.rows:
            cells = "".join(
                f'<td class="num">{escape(cell)}</td>' if _looks_numeric(cell) and column_index > 0
                else f"<td>{escape(cell)}</td>"
                for column_index, cell in enumerate(row)
            )
            parts.append(f"<tr>{cells}</tr>")
        parts.append("</tbody></table>")
        if table.note:
            parts.append(f'<p class="table-note">{escape(table.note)}</p>')
        _ = index
    parts.extend(('<h2>Method notes</h2>', '<div class="notes">'))
    parts.extend(f"<p>{escape(note)}</p>" for note in result.method_notes)
    parts.extend(("<h2>Assumptions and limits</h2>", '<div class="notes">'))
    parts.extend(f"<p>{escape(note)}</p>" for note in result.assumptions)
    parts.extend(
        (
            f'<p class="provenance">Synthetic dataset: {result.rows:,} rows · seed {result.seed} · '
            f"analysis runtime {result.elapsed_ms:.1f} ms · MIT licensed · "
            "all numbers are computed at page generation time.</p>",
            "</main></body></html>",
        )
    )
    return "\n".join(parts)


def _looks_numeric(cell: str) -> bool:
    stripped = cell.replace(",", "").replace("%", "").replace("$", "").replace("x", "")
    try:
        float(stripped)
    except ValueError:
        return False
    return True


def render_index(results: list[CaseResult]) -> str:
    parts: list[str] = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>BIS Analytics Lab</title>",
        f"<style>{CSS}</style></head><body><main>",
        _masthead(None),
        "<h1>Five questions a BIS analyst is expected to answer</h1>",
        '<p class="lede">Each case generates its own deterministic dataset, runs one '
        "classical method end to end, and publishes the method notes, assumptions, and "
        "measured numbers on the same page. Nothing is fetched at render time.</p>",
        '<ul class="cases">',
    ]
    for position, result in enumerate(results, start=1):
        parts.extend(
            (
                "<li>",
                f'<div class="num">CASE {position:02d}</div>',
                f'<h2><a href="{escape(result.slug)}.html">{escape(result.title)}</a></h2>',
                f"<p>{escape(result.headline)}</p>",
                f'<p class="table-note">{result.rows:,} generated rows · '
                f"{result.elapsed_ms:.1f} ms</p>",
                "</li>",
            )
        )
    parts.extend(
        (
            "</ul>",
            '<p class="provenance">Generated by <code>bislab run</code> · MIT licensed · '
            "Youssif Abdelfattah</p>",
            "</main></body></html>",
        )
    )
    return "\n".join(parts)


def write_case(result: CaseResult, out_dir: Path, position: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result.slug}.html"
    path.write_text(render_case(result, position), encoding="utf-8")
    return path


def write_index(results: list[CaseResult], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "index.html"
    path.write_text(render_index(results), encoding="utf-8")
    return path
