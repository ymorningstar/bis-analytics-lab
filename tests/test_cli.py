from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from bislab.cli import main

CASE_SLUGS = {"basket", "support", "attribution", "demand", "process"}


def test_list_json(capsys) -> None:
    assert main(["list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert {case["slug"] for case in payload["cases"]} == CASE_SLUGS
    assert all(case["dataset"] for case in payload["cases"])


def test_list_text_mentions_every_case(capsys) -> None:
    assert main(["list"]) == 0
    output = capsys.readouterr().out
    for slug in CASE_SLUGS:
        assert slug in output


def test_version_exits_cleanly() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0


def test_unknown_case_exits_with_usage_error() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["generate", "--case", "nope", "--out", "x.csv"])
    assert excinfo.value.code == 2


def test_generate_writes_csv(tmp_path: Path, capsys) -> None:
    path = tmp_path / "events.csv"
    assert main(["generate", "--case", "process", "--out", str(path), "--seed", "3", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rows"] > 0
    assert payload["seed"] == 3
    frame = pd.read_csv(path)
    assert {"order_id", "activity", "timestamp"} <= set(frame.columns)
    assert len(frame) == payload["rows"]


def test_run_single_case_writes_page(tmp_path: Path, capsys) -> None:
    assert main(["run", "--case", "basket", "--out", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [case["slug"] for case in payload["cases"]] == ["basket"]
    assert (tmp_path / "basket.html").exists()
    assert (tmp_path / "basket.json").exists()
    assert not (tmp_path / "index.html").exists()
    assert payload["cases"][0]["rows"] > 10_000
    assert len(payload["cases"][0]["metrics"]) >= 5
    sidecar = json.loads((tmp_path / "basket.json").read_text(encoding="utf-8"))
    assert sidecar["slug"] == "basket"
    assert "basket.json" in payload["pages"]


def test_missing_out_argument_exits_two() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["generate", "--case", "basket"])
    assert excinfo.value.code == 2
