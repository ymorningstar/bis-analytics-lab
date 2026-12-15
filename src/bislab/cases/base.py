"""Shared result contract for the five case studies.

Every case returns one :class:`CaseResult`. Keeping the contract this small is what
makes the HTML report, the JSON output, and the tests uniform across five very
different analytical methods.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd


@dataclass(frozen=True)
class Metric:
    """One headline number shown on a card."""

    label: str
    value: str
    note: str = ""


@dataclass(frozen=True)
class Table:
    """A small table rendered in full (these are summaries, not raw data dumps)."""

    title: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    note: str = ""


@dataclass(frozen=True)
class Series:
    """A named series aligned with a chart's categories."""

    name: str
    values: tuple[float, ...]


@dataclass(frozen=True)
class Chart:
    """A deliberately small chart vocabulary: grouped bars or up to three lines."""

    title: str
    caption: str
    categories: tuple[str, ...]
    series: tuple[Series, ...]
    unit: str = ""
    kind: str = "bars"

    def maximum(self) -> float:
        values = [value for item in self.series for value in item.values]
        return max(values) if values else 0.0


@dataclass(frozen=True)
class CaseResult:
    """Everything a case publishes: numbers, method notes, and provenance."""

    slug: str
    title: str
    question: str
    headline: str
    metrics: tuple[Metric, ...]
    tables: tuple[Table, ...]
    chart: Chart | None
    method_notes: tuple[str, ...]
    assumptions: tuple[str, ...]
    rows: int
    seed: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, object]:
        return {
            "slug": self.slug,
            "title": self.title,
            "question": self.question,
            "headline": self.headline,
            "metrics": [
                {"label": m.label, "value": m.value, "note": m.note} for m in self.metrics
            ],
            "tables": [
                {"title": t.title, "columns": list(t.columns), "rows": [list(r) for r in t.rows]}
                for t in self.tables
            ],
            "chart": None
            if self.chart is None
            else {
                "title": self.chart.title,
                "kind": self.chart.kind,
                "categories": list(self.chart.categories),
                "series": [{"name": s.name, "values": list(s.values)} for s in self.chart.series],
                "unit": self.chart.unit,
            },
            "method_notes": list(self.method_notes),
            "assumptions": list(self.assumptions),
            "rows": self.rows,
            "seed": self.seed,
            "elapsed_ms": round(self.elapsed_ms, 1),
        }


@dataclass(frozen=True)
class CaseSpec:
    """What the registry and CLI need to know about a case."""

    slug: str
    title: str
    question: str
    summary: str
    run: Callable[[int], CaseResult]
    generate: Callable[[int], pd.DataFrame]
    dataset: str
