"""The coverage report script: builds a complete page and table from saved replications."""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

from efficient_evals.data import ResultCache, simulate_irt
from efficient_evals.data.result_cache import BlockRow
from efficient_evals.evaluate import StudyConfig, run_study

REPO = Path(__file__).resolve().parents[1]


def method(name: str, selector: dict, assume: bool) -> dict:
    estimator = {"kind": "srs_mean", "interval": "t", "assume_srs": assume}
    return {"name": name, "selectors": [selector], "estimator": estimator}


def test_report_is_built_from_a_small_study(tmp_path: Path) -> None:
    sim = simulate_irt(60, 260, seed=3).matrix
    cache = ResultCache(tmp_path / "cache")
    rows = [BlockRow(s) for s in sim.systems]
    harness = {"harness": "open-llm-leaderboard-v1"}
    cache.add_block("quiz", harness, rows, sim.frame.item_ids, sim.scores)
    graded = np.random.default_rng(0).beta(2, 3, size=(60, 150)).astype(np.float32)
    cache.add_block("essay", harness, rows, [f"e{j}" for j in range(150)], graded)
    cache.close()

    config = StudyConfig.model_validate(
        {
            "cache_dir": str(tmp_path / "cache"),
            "tasks": [{"task": "quiz"}, {"task": "essay"}],
            "split": {"targets": 0.3, "seed": 0},
            "budgets": [20, 50, 100],
            "replications": 30,
            "seed": 0,
            "methods": [
                method("srs", {"kind": "srs"}, False),
                method("bestrand-5", {"kind": "bestrand", "probes": 5, "candidates": 16}, True),
                method("bestrand-50", {"kind": "bestrand", "probes": 50, "candidates": 16}, True),
            ],
            "save_replications": str(tmp_path / "replays"),
        }
    )
    run_study(config)

    out = tmp_path / "report"
    done = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "report_bestrand_coverage.py"),
            "--replays",
            str(tmp_path / "replays"),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr

    page = (out / "index.html").read_text(encoding="utf-8")
    for expected in (
        "<!doctype html>",
        "1. The short answer",
        "2. How the experiment was run",
        "3. Definitions",
        "Table 0. The tasks.",
        "Table 1. Coverage of nominal 95% intervals",
        "Table 2. How much wider than necessary",
        "Table 3. Coverage system by system",
        "Table 5. Tasks with graded scores",
        "How it was built",
        "How to read it",
        "Table view: the numbers plotted in Figure 5",
        "quiz (leaderboard v1)",
        "essay (leaderboard v1)",
    ):
        assert expected in page, expected
    assert page.count("<figure id=") == 5 and page.count('<svg class="chart"') >= 8
    assert "http://" not in page.replace(
        "http://localhost:8000", ""
    )  # self-contained: no external files
    assert "NaN" not in page and "nan%" not in page

    with (out / "coverage_long.csv").open(encoding="utf-8", newline="") as handle:
        rows_csv = list(csv.DictReader(handle))
    # binary task: 3 methods x 4 intervals x 3 budgets; graded task: 3 methods x 2 intervals x 3 budgets
    assert len(rows_csv) == 3 * 4 * 3 + 3 * 2 * 3
    assert {r["interval"] for r in rows_csv if r["task"] == "essay"} == {"t", "z"}
    assert {r["method"] for r in rows_csv} == {"srs", "bestrand-5", "bestrand-50"}
    for row in rows_csv:
        assert 0.0 <= float(row["coverage"]) <= 1.0 and float(row["mean_width"]) > 0
    srs_t = [
        float(r["coverage"]) for r in rows_csv if r["method"] == "srs" and r["interval"] == "t"
    ]
    assert min(srs_t) > 0.85  # a real simple random sample covers near its nominal level
