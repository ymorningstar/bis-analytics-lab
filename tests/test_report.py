from __future__ import annotations

import pytest

from bislab.cases.base import CaseResult, Chart, Metric, Series, Table
from bislab.report import render_case, render_index, write_case, write_index


def _result(**overrides: object) -> CaseResult:
    defaults: dict[str, object] = {
        "slug": "basket",
        "title": "Test case",
        "question": "A question?",
        "headline": "A headline.",
        "metrics": (Metric("Orders", "1,234", "note"),),
        "tables": (Table("A table", ("Left", "Right"), (("one", "2"),)),),
        "chart": Chart(
            title="Chart",
            caption="Caption",
            categories=("a", "b"),
            series=(Series("Series one", (1.0, 2.0)),),
        ),
        "method_notes": ("Method.",),
        "assumptions": ("Assume.",),
        "rows": 100,
        "seed": 7,
        "elapsed_ms": 12.5,
    }
    defaults.update(overrides)
    return CaseResult(**defaults)  # type: ignore[arg-type]


def test_render_case_escapes_user_visible_text() -> None:
    result = _result(
        headline='<script>alert("x")</script>',
        metrics=(Metric("A <b>", '"><img src=x>', "<i>note</i>"),),
    )
    html = render_case(result, 1)
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert '"><img' not in html
    assert "&lt;i&gt;note&lt;/i&gt;" in html


def test_render_case_contains_expected_sections() -> None:
    html = render_case(_result(), 2)
    assert "Case 02 of 05" in html
    assert "Method notes" in html
    assert "Assumptions and limits" in html
    assert "Chart data as a table" in html
    assert "<svg" in html
    assert "seed 7" in html
    assert "100 rows" in html


def test_render_index_links_every_case() -> None:
    results = [
        _result(slug="basket", title="Basket"),
        _result(slug="process", title="Process"),
    ]
    html = render_index(results)
    assert 'href="basket.html"' in html
    assert 'href="process.html"' in html
    assert "CASE 01" in html and "CASE 02" in html


def test_write_case_and_index(tmp_path) -> None:
    result = _result()
    page = write_case(result, tmp_path, 1)
    index = write_index([result], tmp_path)
    assert page.read_text(encoding="utf-8").startswith("<!doctype html>")
    assert index.exists()
    assert "basket.html" in index.read_text(encoding="utf-8")


def test_chart_handles_empty_and_flat_series() -> None:
    flat = _result(
        chart=Chart(
            title="Flat",
            caption="All zero",
            categories=("a",),
            series=(Series("Zero", (0.0,)),),
            kind="bars",
        )
    )
    html = render_case(flat, 1)
    assert "<svg" in html
    lines = _result(
        chart=Chart(
            title="Line",
            caption="Two points",
            categories=("a", "b"),
            series=(Series("One", (1.0, 3.0)), Series("Two", (2.0, 1.0))),
            kind="lines",
        )
    )
    line_html = render_case(lines, 1)
    assert "<polyline" in line_html


def test_chart_with_mismatched_series_raises() -> None:
    broken = _result(
        chart=Chart(
            title="Broken",
            caption="Three categories, two values",
            categories=("a", "b", "c"),
            series=(Series("Short", (1.0, 2.0)),),
        )
    )
    with pytest.raises(ValueError, match="one value per category"):
        render_case(broken, 1)
