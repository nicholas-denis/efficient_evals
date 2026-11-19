"""Predictors that learn across benchmarks inside a replay, the predictor replay, and the IRT predictor."""

import csv
from pathlib import Path

import numpy as np
import pytest
import yaml

from efficient_evals import build_method
from efficient_evals.data import ResultCache, ScoreMatrix, Suite, simulate_irt
from efficient_evals.data.result_cache import BlockRow
from efficient_evals.evaluate import (
    PredictorStudyConfig,
    StudyConfig,
    replay,
    replay_predictors,
    replay_suite,
    run_predictor_study,
    run_study,
    summarise,
)
from efficient_evals.predict import DifficultyCurve, ItemMean, SelectedSources
from efficient_evals.suite import plan_suite

SIM = simulate_irt(130, 300, dims=2, seed=23)
COLUMNS = {"alpha": np.arange(0, 120), "beta": np.arange(120, 220), "gamma": np.arange(220, 300)}
CONTEXT = {"harness": "sim", "score": "correctness"}
QUICK = {"sources": None, "alphas": [3.0, 10.0], "resamples": 4, "max_iter": 200}


def cut(matrix: ScoreMatrix) -> dict[str, ScoreMatrix]:
    return {
        task: matrix.subset(item_ids=[matrix.frame.item_ids[j] for j in columns])
        for task, columns in COLUMNS.items()
    }


HISTORY = Suite.of("sim", cut(SIM.matrix.subset(systems=SIM.matrix.systems[:100])))
TARGETS = Suite.of("sim", cut(SIM.matrix.subset(systems=SIM.matrix.systems[100:112])))
SELECTED = {
    "name": "selected",
    "selectors": [{"kind": "srs"}],
    "predictor": {"kind": "selected_sources", **QUICK},
    "estimator": {"kind": "prediction_powered", "intervals": "t"},
}


def test_results_on_other_benchmarks_reach_the_predictor() -> None:
    method = build_method(SELECTED)
    plans = plan_suite(method, TARGETS.frames, 30, history=HISTORY, rng=np.random.default_rng(0))
    chosen = {
        task: np.asarray(TARGETS[task].scores)[:, TARGETS[task].frame.positions(plan.item_ids)]
        for task, plan in plans.plans.items()
    }
    # without the results on other benchmarks this predictor cannot predict
    with pytest.raises(ValueError, match="at least one other benchmark"):
        plans.estimate_many(chosen)
    elsewhere = {
        task: {
            other: (np.arange(TARGETS[other].frame.N), np.asarray(TARGETS[other].scores))
            for other in TARGETS.task_names
            if other != task
        }
        for task in TARGETS.task_names
    }
    out = plans.estimate_many(chosen, known=elsewhere)
    assert set(out) == {"alpha", "beta", "gamma"}
    gamma = out["gamma"]
    # its predictions do not depend on this benchmark's sample: the exact difference estimator
    assert gamma.details["resolved"] == "difference" and gamma.interval_kind == "design"
    fitted = SelectedSources(**QUICK).fit(HISTORY["gamma"].frame, history=HISTORY["gamma"])  # type: ignore[arg-type]
    where = np.asarray(TARGETS["gamma"].frame.positions(plans.plans["gamma"].item_ids))
    f = fitted.predict(where, chosen["gamma"], elsewhere["gamma"])
    e = chosen["gamma"] - f[:, where]
    assert np.allclose(gamma.estimate, f.mean(axis=1) + e.mean(axis=1))
    # one system at a time, through a plan
    one = plans.plans["gamma"].estimate(
        chosen["gamma"][2],
        known={
            task: (where_, scores[2:3]) for task, (where_, scores) in elsewhere["gamma"].items()
        },
    )
    assert one.estimate == pytest.approx(gamma.estimate[2])
    # asked the same thing again, the selection is not recomputed
    first = fitted.select(where, chosen["gamma"], elsewhere["gamma"])
    assert fitted.select(where[:5], chosen["gamma"][:, :5], elsewhere["gamma"]) is first
    assert (
        fitted.select(where, chosen["gamma"], dict(list(elsewhere["gamma"].items())[:1]))
        is not first
    )
    # an estimator that does not use them ignores them
    plain = build_method(
        {"name": "srs", "selectors": [{"kind": "srs"}], "estimator": {"kind": "srs_mean"}}
    )
    plain_plan = plain.plan(TARGETS["gamma"].frame, 30, rng=np.random.default_rng(0))
    shown = np.asarray(TARGETS["gamma"].scores)[
        :, TARGETS["gamma"].frame.positions(plain_plan.item_ids)
    ]
    assert np.array_equal(
        plain_plan.estimate_many(shown, known=elsewhere["gamma"]).estimate,
        plain_plan.estimate_many(shown).estimate,
    )


def test_a_suite_replay_hands_over_the_other_tasks() -> None:
    method = build_method(SELECTED)
    out = replay_suite(method, TARGETS, [30], history=HISTORY, replications=3, seed=1)
    for result in out.values():
        (row,) = summarise(result)
        assert result.estimator == "difference" and row.interval_kind == "design"
        assert 0 < row.mae < 0.2
    # on one task alone there is nothing to learn from
    with pytest.raises(ValueError, match="at least one other benchmark"):
        replay(method, TARGETS["gamma"], [30], history=HISTORY["gamma"], replications=1)


def test_the_predictor_replay() -> None:
    predictors = {
        "item-mean": ItemMean(),
        "curve": DifficultyCurve(),
        "selected": SelectedSources(**QUICK),  # type: ignore[arg-type]
        "selected-both": SelectedSources(**{**QUICK, "fit_on": "both"}),  # type: ignore[arg-type]
    }
    said: list[str] = []
    rows, skipped = replay_predictors(
        predictors, [(HISTORY, TARGETS)], "gamma", [0, 30, 500], replications=3, seed=2,
        progress=said.append,
    )  # fmt: skip
    assert skipped == {"budget 500": "task 'gamma' has only 80 items"}
    by = {(row.predictor, row.n): row for row in rows}
    assert set(by) == {(name, n) for name in predictors for n in (0, 30)}
    for row in rows:
        assert (row.task, row.items, row.history, row.targets) == ("gamma", 80, 100, 12)
        assert row.replications == (3 if row.n else 1)
        assert 0 < row.brier < 0.3 and row.log_loss > 0 and row.score_mae < 0.3
        assert (row.mean_mae is None) == (row.n == 0)
    # the item mean ignores what it is shown; the others learn from it or from elsewhere
    assert by["curve", 30].brier < by["item-mean", 30].brier
    assert by["selected", 0].brier < by["item-mean", 0].brier
    assert by["selected", 0].selected is not None and 0 <= by["selected", 0].stable <= 1
    assert by["item-mean", 0].selected is None
    # by hand, for the item mean with nothing shown
    f = (
        ItemMean()
        .fit(TARGETS["gamma"].frame, history=HISTORY["gamma"])
        .predict([], np.empty((12, 0)))
    )
    y = np.asarray(TARGETS["gamma"].scores, dtype=float)
    assert by["item-mean", 0].brier == pytest.approx(((f - y) ** 2).mean())
    assert by["item-mean", 0].score_bias == pytest.approx((f.mean(axis=1) - y.mean(axis=1)).mean())
    assert len(said) == len(rows) and "Brier" in said[0]

    # leave-one-out: each system in turn, the others as history
    few = Suite.of("few", cut(SIM.matrix.subset(systems=SIM.matrix.systems[:8])))
    folds = [
        (few.subset([s for s in few.systems if s != held]), few.subset([held]))
        for held in few.systems
    ]
    rows, _ = replay_predictors({"curve": DifficultyCurve()}, folds, "beta", [20], replications=2)
    (row,) = rows
    assert (row.history, row.targets, row.replications) == (7, 8, 2)


def test_a_predictor_study_from_a_config(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path / "cache")
    for task, matrix in cut(SIM.matrix.subset(systems=SIM.matrix.systems[:40])).items():
        cache.add_block(
            task,
            CONTEXT,
            [BlockRow(s) for s in matrix.systems],
            matrix.frame.item_ids,
            matrix.scores,
        )
    cache.close()
    settings = {
        "cache_dir": str(tmp_path / "cache"),
        "budgets": [0, 20],
        "replications": 2,
        "predictors": [
            {"name": "item-mean", "kind": "item_mean"},
            {"name": "selected", "kind": "selected_sources", **QUICK},
        ],
    }
    # cached tasks as a suite, divided by a split; only one task is predicted
    config = PredictorStudyConfig.model_validate(
        {
            **settings,
            "suite": {"name": "trio", "tasks": ["alpha", "beta", "gamma"]},
            "split": {"kind": "top_score", "targets": 0.25},
            "hold_out": ["gamma"],
            "output": str(tmp_path / "suite.csv"),
        }
    )
    rows, skipped = run_predictor_study(config)
    assert not skipped and {row.task for row in rows} == {"gamma"} and len(rows) == 4
    assert all((row.history, row.targets) == (30, 10) for row in rows)
    written = list(csv.DictReader((tmp_path / "suite.csv").open(encoding="utf-8")))
    assert [(r["predictor"], r["n"]) for r in written] == [
        ("item-mean", "0"), ("item-mean", "20"), ("selected", "0"), ("selected", "20")]  # fmt: skip

    # benchmarks run here: every model with full results on all of them is held out in turn
    definitions = tmp_path / "benchmarks.yaml"
    definitions.write_text(
        yaml.safe_dump({name: {"task": name, "context": CONTEXT} for name in ("alpha", "beta")}),
        encoding="utf-8",
    )
    config = PredictorStudyConfig.model_validate(
        {**settings, "benchmarks": ["alpha", "beta"], "definitions": str(definitions)}
    )
    rows, skipped = run_predictor_study(config)
    assert not skipped and len(rows) == 8
    assert all((row.history, row.targets) == (39, 40) for row in rows)

    for bad in (
        {**settings, "suite": {"name": "s", "tasks": ["alpha"]}, "benchmarks": ["alpha"]},
        {**settings},
        {**settings, "benchmarks": ["alpha"], "budgets": [-1]},
        {**settings, "benchmarks": ["alpha"], "predictors": [{"kind": "item_mean"}] * 2},
    ):
        with pytest.raises(ValueError):
            PredictorStudyConfig.model_validate(bad)


def test_selected_sources_in_a_study_of_a_suite(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path / "cache")
    for task, matrix in cut(SIM.matrix.subset(systems=SIM.matrix.systems[:40])).items():
        cache.add_block(
            task,
            CONTEXT,
            [BlockRow(s) for s in matrix.systems],
            matrix.frame.item_ids,
            matrix.scores,
        )
    cache.close()
    config = StudyConfig.model_validate(
        {
            "cache_dir": str(tmp_path / "cache"),
            "suites": [{"name": "trio", "tasks": ["alpha", "beta", "gamma"]}],
            "split": {"kind": "random", "targets": 0.25, "seed": 1},
            "budgets": [20],
            "replications": 2,
            "methods": [SELECTED],
        }
    )
    results = run_study(config)
    assert [r.task for r in results] == ["alpha", "beta", "gamma"]
    assert all(r.summaries[0].estimator == "difference" for r in results)


def test_the_irt_predictor_with_the_new_estimators() -> None:
    pytest.importorskip("py_irt")
    sim = simulate_irt(90, 160, dims=2, seed=4)
    history = sim.matrix.subset(systems=sim.matrix.systems[:70])
    targets = sim.matrix.subset(systems=sim.matrix.systems[70:])
    frame = targets.frame
    scores = np.asarray(targets.scores, dtype=np.float64)
    irt = {"dims": 2, "systems": 50, "epochs": 100}

    def run(selectors: list[dict], estimator: dict, n: int = 60) -> tuple:
        config = {"name": "m", "selectors": selectors, "estimator": estimator}
        if estimator["kind"] != "p_irt":
            config["predictor"] = {"kind": "irt", "irt": irt}
        plan = build_method(config).plan(frame, n, history=history, rng=np.random.default_rng(3))
        where = np.asarray(frame.positions(plan.item_ids))
        return plan, plan.estimate_many(scores[:, where])

    # a random sample: 60 answers for 2 ability dimensions, so GREG
    _, greg = run([{"kind": "srs"}], {"kind": "prediction_powered"})
    assert greg.details["resolved"] == "greg" and greg.interval_kind == "design"
    assert np.abs(greg.estimate - scores.mean(axis=1)).mean() < 0.08
    # fewer than 20 answers per dimension: cross-fitted
    _, few = run([{"kind": "srs"}], {"kind": "prediction_powered"}, n=30)
    assert few.details["resolved"] == "cross_fitted_difference"
    # IRT anchors as the seed, the ability fitted on them, a random sample to correct it
    anchors = [
        {"kind": "anchor_points_irt", "irt": irt, "trials": 1, "share": 0.5},
        {"kind": "srs", "share": 0.5},
    ]
    plan, fed = run(anchors, {"kind": "prediction_powered", "predictor_fit": "seed"})
    assert (fed.details["resolved"], fed.details["seed"], fed.details["sampled"]) == (
        "difference", 30, 30)  # fmt: skip
    assert plan.selection.parts[0].design != "srs" and fed.interval_kind == "design"
    # the plug-in estimate with the IRT predictor is p-IRT
    _, plug = run([{"kind": "srs"}], {"kind": "plug_in"})
    _, p_irt = run([{"kind": "srs"}], {"kind": "p_irt", "irt": irt})
    assert np.allclose(plug.estimate, p_irt.estimate, atol=1e-6)
