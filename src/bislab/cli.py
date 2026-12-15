"""Command-line interface for bislab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from . import __version__
from .cases import CASES, SLUGS, get_case
from .report import write_case, write_index

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .cases.base import CaseResult


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bislab",
        description=(
            "Five reproducible BIS case studies: basket affinity, support staffing, "
            "Markov attribution, demand backtesting, and process mining."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="list the available cases")
    list_parser.add_argument("--json", action="store_true", help="emit JSON")

    run_parser = subparsers.add_parser("run", help="analyse and write HTML reports")
    run_parser.add_argument(
        "--case",
        default="all",
        choices=("all", *SLUGS),
        help="case to run (default: all)",
    )
    run_parser.add_argument(
        "--out", default="reports", help="output directory for HTML pages (default: reports)"
    )
    run_parser.add_argument("--seed", type=int, default=7, help="generator seed (default: 7)")
    run_parser.add_argument("--json", action="store_true", help="emit JSON instead of prose")

    generate_parser = subparsers.add_parser("generate", help="write a case dataset as CSV")
    generate_parser.add_argument("--case", required=True, choices=SLUGS)
    generate_parser.add_argument("--out", required=True, help="CSV path to write")
    generate_parser.add_argument("--seed", type=int, default=7, help="generator seed (default: 7)")
    generate_parser.add_argument("--json", action="store_true", help="emit JSON")
    return parser


def _cmd_list(as_json: bool) -> int:
    if as_json:
        payload = {
            "cases": [
                {
                    "slug": spec.slug,
                    "title": spec.title,
                    "question": spec.question,
                    "summary": spec.summary,
                    "dataset": spec.dataset,
                }
                for spec in CASES
            ]
        }
        print(json.dumps(payload, indent=2))
        return 0
    print(f"bislab {__version__} - five BIS case studies")
    for position, spec in enumerate(CASES, start=1):
        print(f"{position}. {spec.slug:<12} {spec.title}")
        print(f"   {spec.summary}")
        print(f"   dataset: {spec.dataset}")
    return 0


def _cmd_run(case: str, out: str, seed: int, as_json: bool) -> int:
    selected = CASES if case == "all" else (get_case(case),)
    out_dir = Path(out)
    results: list[CaseResult] = []
    pages: dict[str, str] = {}
    for position, spec in enumerate(selected, start=1):
        result = spec.run(seed)
        page = write_case(result, out_dir, position)
        pages[result.slug] = str(page)
        sidecar = out_dir / f"{result.slug}.json"
        sidecar.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        pages[f"{result.slug}.json"] = str(sidecar)
        results.append(result)
    if case == "all":
        index_path = write_index(results, out_dir)
        pages["index"] = str(index_path)
    payload = {
        "version": __version__,
        "seed": seed,
        "cases": [result.to_dict() for result in results],
        "pages": pages,
    }
    if as_json:
        print(json.dumps(payload, indent=2))
        return 0
    for result in results:
        print(f"[{result.slug}] {result.rows:,} rows in {result.elapsed_ms:.1f} ms")
        print(f"  {result.headline}")
    if "index" in pages:
        print(f"wrote {pages['index']} ({len(results)} case pages)")
    return 0


def _cmd_generate(case: str, out: str, seed: int, as_json: bool) -> int:
    spec = get_case(case)
    frame = spec.generate(seed)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    if as_json:
        print(
            json.dumps(
                {
                    "slug": spec.slug,
                    "seed": seed,
                    "rows": len(frame),
                    "path": str(path),
                    "columns": list(frame.columns),
                },
                indent=2,
            )
        )
        return 0
    print(f"wrote {path} ({len(frame):,} rows, {len(frame.columns)} columns) from {spec.slug}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            return _cmd_list(bool(args.json))
        if args.command == "run":
            return _cmd_run(str(args.case), str(args.out), int(args.seed), bool(args.json))
        if args.command == "generate":
            return _cmd_generate(str(args.case), str(args.out), int(args.seed), bool(args.json))
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
