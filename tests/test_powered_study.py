"""Prediction-powered methods in a study and in a run config: rows, intervals, what was resolved."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from efficient_evals.data import ResultCache, simulate_irt
from efficient_evals.data.result_cache import BlockRow
from efficient_evals.estimate import SRSMean
from efficient_evals.evaluate import ReplayResult, StudyConfig, run_study, summarise
from efficient_evals.run import BenchmarkSpec, RunConfig, run_evaluations
from efficient_evals.run.config import MethodSpec

REPO = Path(__file__).resolve().parents[1]
CONTEXT = {"harness": "sim", "score": "correctness"}
SEED_AND_RANDOM = [
    {"kind": "bestrand", "candidates": 16, "share": 0.5},
    {"kind": "srs", "share": 0.5},
]
METHODS = [
    # no interval named: every interval that applies is computed
    {"name": "srs", "selectors": [{"kind": "srs"}], "estimator": {"kind": "srs_mean"}},
    {
        "name": "difference",
        "selectors": [{"kind": "srs"}],
        "predictor": {"kind": "item_mean"},
        "estimator": {"kind": "prediction_powered"},
    },
    {
        "name": "seed-fed",
        "selectors": SEED_AND_RANDOM,
        "predictor": {"kind": "difficulty_curve"},
        "estimator": {"kind": "ppi", "predictor_fit": "seed", "intervals": "t"},
    },
    {
        "name": "seed-only",
        "selectors": [{"kind": "bestrand", "candidates": 16}],
        "predictor": {"kind": "item_mean"},
        "estimator": {"kind": "ppi", "lambda": "estimate", "intervals": ["z", "ppi_paper"]},
    },
]


def test_a_study_with_prediction_powered_methods(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path / "cache")
    sim = simulate_irt(60, 240, dims=2, seed=5).matrix
    cache.add_block(
        "quiz", CONTEXT, [BlockRow(s) for s in sim.systems], sim.frame.item_ids, sim.scores
    )
    cache.close()
    config = StudyConfig.model_validate(
        {
            "cache_dir": str(tmp_path / "cache"),
            "tasks": [{"task": "quiz"}],
            "split": {"kind": "random", "targets": 0.25, "seed": 1},
            "budgets": [40, 80],
            "replications": 30,
            "seed": 2,
            "methods": METHODS,
            "output": str(tmp_path / "out.csv"),
            "save_replications": str(tmp_path / "replays"),
        }
    )
    (result,) = run_study(config)
    assert not result.skipped

    rows = list(csv.DictReader((tmp_path / "out.csv").open(encoding="utf-8")))
    seen = [(row["method"], row["n"], row["interval"], row["interval_kind"]) for row in rows]
    per_method = {
        "srs": [("t", "design"), ("z", "design"), ("exact", "design"), ("wilson", "design")],
        "difference": [("t", "design"), ("z", "design")],
        "seed-fed": [("t", "design")],
        "seed-only": [("z", "assumed"), ("ppi_paper", "assumed")],
    }
    assert seen == [
        (method, n, name, kind)
        for method, intervals in per_method.items()
        for n in ("40", "80")
        for name, kind in intervals
    ]
    resolved = {row["method"]: row["estimator"] for row in rows}
    assert resolved == {
        "srs": "",
        "difference": "difference",
        "seed-fed": "difference",
        "seed-only": "classic_ppi",
    }
    for row in rows:
        assert 0 < float(row["mae"]) < 0.2 and 0.5 < float(row["coverage"]) <= 1
    # the accuracy columns of a method's rows are the same, whichever interval the row is for
    assert len({row["mae"] for row in rows if (row["method"], row["n"]) == ("srs", "40")}) == 1

    # every interval is kept with the replications, and a saved replay gives the same rows
    saved = ReplayResult.load(next((tmp_path / "replays").glob("*-srs.npz")))
    assert list(saved.intervals) == ["t", "z", "exact", "wilson"] and saved.interval == "t"
    assert saved.intervals["exact"].covered.shape == (2, 30, 15)
    assert summarise(saved, every_interval=True) == [
        r for r in result.summaries if r.method == "srs"
    ]
    assert len(summarise(saved)) == 2  # by default one row per budget, for the main interval

    # running the study again reuses what was saved and writes the same table
    before = (tmp_path / "out.csv").read_text(encoding="utf-8")
    run_study(config)
    assert (tmp_path / "out.csv").read_text(encoding="utf-8") == before

    shown = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/summarize_study.py"),
            str(tmp_path / "out.csv"),
            "--by-task",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "seed-only: classic_ppi" in shown and "seed-fed: difference" in shown
    assert "srs [exact, design]" in shown and "seed-only [ppi_paper, assumed]" in shown
    assert shown.count("difference [t, design]") == 2  # once under coverage, once under width


def test_a_run_config_can_name_a_predictor() -> None:
    spec = MethodSpec.model_validate(
        {
            "name": "seed-fed",
            "selectors": SEED_AND_RANDOM,
            "predictor": {"kind": "difficulty_curve"},
            "estimator": {"kind": "prediction_powered", "predictor_fit": "seed"},
            "n": 0.1,
        }
    )
    assert spec.method_config()["predictor"] == {"kind": "difficulty_curve"}
    with pytest.raises(ValueError, match="needs a predictor"):
        MethodSpec.model_validate(
            {"name": "m", "selectors": [{"kind": "srs"}], "estimator": {"kind": "greg"}, "n": 50}
        )


def test_the_interval_option_of_the_plain_mean() -> None:
    assert SRSMean()._asked() == (("t", "z", "exact", "wilson"), False)
    assert SRSMean(interval="exact")._asked() == (("exact",), True)
    assert SRSMean(intervals=["z", "t", "z"])._asked() == (("z", "t"), True)
    with pytest.raises(ValueError, match="not both"):
        SRSMean(interval="t", intervals=["z"])
    with pytest.raises(ValueError, match="at least one interval"):
        SRSMean(interval=[])


def test_a_run_reports_every_interval_and_the_estimator_used(tmp_path: Path) -> None:
    """Cached results only: nothing is called."""
    cache = ResultCache(tmp_path / "cache")
    sim = simulate_irt(60, 240, dims=2, seed=5).matrix
    rows = [BlockRow(s) for s in sim.systems]
    cache.add_block("quiz", CONTEXT, rows, sim.frame.item_ids, sim.scores)
    cache.close()
    target = sim.systems[0]
    config = RunConfig.model_validate(
        {
            "cache_dir": str(tmp_path / "cache"),
            "benchmarks": ["quiz"],
            "models": [f"{target.provider}/{target.model}"],
            "method": {
                "name": "seed-fed",
                "selectors": SEED_AND_RANDOM,
                "predictor": {"kind": "difficulty_curve"},
                "estimator": {"kind": "prediction_powered", "predictor_fit": "seed"},
                "n": 80,
            },
            "output": str(tmp_path / "run.csv"),
        }
    )
    definitions = {"quiz": BenchmarkSpec.model_validate({"task": "quiz", "context": CONTEXT})}
    (row,) = run_evaluations(config, _NoBackend(), definitions=definitions)
    assert row.status == "ok" and (row.n, row.called) == (80, 0)
    assert (row.estimator, row.interval, row.interval_kind) == ("difference", "t", "design")
    named = json.loads(row.intervals)
    assert list(named) == ["t", "z"] and named["t"] == [row.lower, row.upper, "design"]
    assert named["z"][1] - named["z"][0] < row.upper - row.lower
    written = list(csv.DictReader((tmp_path / "run.csv").open(encoding="utf-8")))
    assert written[0]["estimator"] == "difference" and json.loads(written[0]["intervals"]) == named


class _NoBackend:
    """A backend that must not be asked for anything."""

    def item_ids(self, spec: object) -> list[str]:
        raise AssertionError("nothing should be looked up")

    def preflight(self, config: object) -> None:
        raise AssertionError("nothing should be run")

    def run(self, *args: object, **kwargs: object) -> object:
        raise AssertionError("nothing should be run")
