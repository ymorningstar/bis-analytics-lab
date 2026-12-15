"""Measured benchmarks for bislab.

Every number this script prints comes from the current machine, measured in this
process. Generation is timed separately from analysis, then analysis is timed again
from scratch (run() regenerates its dataset so the case is reproducible end to end).

Run: ``python benchmarks/benchmark.py`` or ``python benchmarks/benchmark.py --json``.
"""

from __future__ import annotations

import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from bislab import __version__
from bislab.cases import CASES, CaseSpec
from bislab.report import write_case, write_index

SEED = 7


def peak_rss_mb() -> float | None:
    """Process peak working set where the platform exposes one, else current RSS."""

    try:
        import psutil
    except ImportError:
        return None
    process = psutil.Process()
    info = process.memory_info()
    peak = getattr(info, "peak_wset", None) or info.rss
    return round(float(peak) / (1024 * 1024), 1)


def measure(spec: CaseSpec) -> dict[str, object]:
    started = time.perf_counter()
    frame = spec.generate(SEED)
    generate_ms = (time.perf_counter() - started) * 1000.0
    rows = len(frame)
    del frame
    started = time.perf_counter()
    result = spec.run(SEED)
    analyse_ms = (time.perf_counter() - started) * 1000.0
    return {
        "slug": spec.slug,
        "rows": rows,
        "generate_ms": round(generate_ms, 1),
        "analyse_ms": round(analyse_ms, 1),
        "result": result,
    }


def main(argv: list[str]) -> int:
    as_json = "--json" in argv
    measured = [measure(spec) for spec in CASES]
    results = [item["result"] for item in measured]
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as directory:
        out_dir = Path(directory)
        sizes: dict[str, int] = {}
        for position, result in enumerate(results, start=1):
            path = write_case(result, out_dir, position)
            sizes[result.slug] = path.stat().st_size
        index = write_index(results, out_dir)
        render_ms = (time.perf_counter() - started) * 1000.0
        index_size = index.stat().st_size
    total_ms = sum(float(item["analyse_ms"]) for item in measured)
    payload = {
        "version": __version__,
        "seed": SEED,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "cases": [
            {
                "slug": item["slug"],
                "rows": item["rows"],
                "generate_ms": item["generate_ms"],
                "analyse_ms": item["analyse_ms"],
                "html_kb": round(sizes[str(item["slug"])] / 1024, 1),
            }
            for item in measured
        ],
        "render_ms": round(render_ms, 2),
        "index_kb": round(index_size / 1024, 1),
        "total_analysis_ms": round(total_ms, 1),
        "peak_rss_mb": peak_rss_mb(),
    }
    if as_json:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"bislab {__version__} benchmarks - seed {SEED}")
    print(
        f"Python {platform.python_version()} | pandas {pd.__version__} | "
        f"numpy {np.__version__} | scikit-learn {sklearn.__version__}"
    )
    print()
    print("| Case | Rows | Generate (ms) | Analysis (ms) | HTML (KB) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for item in measured:
        slug = str(item["slug"])
        print(
            f"| {slug} | {item['rows']:,} | {item['generate_ms']} | "
            f"{item['analyse_ms']} | {sizes[slug] / 1024:.1f} |"
        )
    print()
    print(
        f"Render all five pages plus the index: {render_ms:.1f} ms "
        f"(index {index_size / 1024:.1f} KB)"
    )
    print(f"Total analysis time: {total_ms / 1000:.2f} s")
    rss = peak_rss_mb()
    print(f"Peak process working set: {rss} MB" if rss else "Peak memory: psutil not installed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
