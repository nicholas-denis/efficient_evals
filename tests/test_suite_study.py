"""Suites in a study config: tasks replayed together, results reported task by task."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from efficient_evals.data import ResultCache, Suite, load_scores, simulate_irt, split_systems
from efficient_evals.data.result_cache import BlockRow
from efficient_evals.evaluate import StudyConfig, replay_suite, run_study, summarise
from efficient_evals.evaluate.study import needs_suite
from efficient_evals.registry import build_method

CONTEXT = {"harness": "sim", "score": "correctness"}
SRS_T = {
    "name": "srs-t",
    "selectors": [{"kind": "srs"}],
    "estimator": {"kind": "srs_mean", "interval": "t"},
}
ANCHORS = {
    "name": "anchors",
    "selectors": [{"kind": "anchor_points_score_vector", "sources": 20, "trials": 2}],
    "estimator": {"kind": "weighted_mean", "assume_srs": True},
}
IRT = {"scope": "suite", "dims": 2, "systems": None, "epochs": 40}
TINY_JOINT = {
    "name": "tiny-joint",
    "selectors": [{"kind": "anchor_points_irt", "trials": 2, "irt": IRT}],
    "estimator": {"kind": "gp_irt", "ability": "suite", "assume_srs": True},
}


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    """Three tasks of 90, 60 and 50 items; the second lacks the first five systems."""
    cache = ResultCache(tmp_path / "cache")
    sim = simulate_irt(60, 200, dims=2, seed=4).matrix
    ids = sim.frame.item_ids
    rows = [BlockRow(s) for s in sim.systems]
    cache.add_block("one", CONTEXT, rows, ids[:90], sim.scores[:, :90])
    cache.add_block("two", CONTEXT, rows[5:], ids[90:150], sim.scores[5:, 90:150])
    cache.add_block("three", CONTEXT, rows, ids[150:], sim.scores[:, 150:])
    cache.close()
    return tmp_path


def config(tmp_path: Path, **changes: object) -> dict:
    settings = {
        "cache_dir": str(tmp_path / "cache"),
        "suites": [
            {"name": "trio", "context": {"harness": "sim"}, "tasks": ["one", "two", "three"]}
        ],
        "split": {"kind": "random", "targets": 0.2, "seed": 1},
        "budgets": [10, 30],
        "replications": 5,
        "seed": 3,
        "methods": [SRS_T, ANCHORS],
    }
    settings.update(changes)
    return settings


def test_a_suite_study_reports_every_task_separately(cache_dir: Path) -> None:
    lines: list[str] = []
    results = run_study(StudyConfig.model_validate(config(cache_dir)), progress=lines.append)
    assert [(r.suite, r.task, r.items) for r in results] == [
        ("trio", "one", 90),
        ("trio", "two", 60),
        ("trio", "three", 50),
    ]
    # 55 systems have all three tasks: 11 targets, 44 history
    assert {(r.history, r.targets) for r in results} == {(44, 11)}
    assert all(r.context == CONTEXT and r.skipped == {} for r in results)
    for result in results:
        assert [(row.method, row.n) for row in result.summaries] == [
            ("srs-t", 10),
            ("srs-t", 30),
            ("anchors", 10),
            ("anchors", 30),
        ]
    assert any("suite trio: 3 tasks, 200 items in all" in line for line in lines)

    # the same numbers as calling the pieces by hand
    cache = ResultCache(cache_dir / "cache")
    full = Suite.of(
        "trio", {task: load_scores(cache, task, CONTEXT) for task in ("one", "two", "three")}
    )
    cache.close()
    split = split_systems(full.systems, targets=0.2, seed=1)
    for position, method in enumerate((SRS_T, ANCHORS)):
        direct = replay_suite(
            build_method(method),
            full.subset(split.targets),
            [10, 30],
            history=full.subset(split.history),
            replications=5,
            seed=3,
        )
        for result in results:
            rows = list(result.summaries[2 * position : 2 * position + 2])
            assert rows == summarise(direct[result.task])
    # a task's truth is its own: the targets' range of scores differs by task
    assert len({r.target_scores for r in results}) == 3


def test_a_suite_study_with_a_joint_irt_model_saves_and_resumes(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("py_irt")
    import efficient_evals.evaluate.study as study

    folder, out = cache_dir / "replays", cache_dir / "reports" / "suite.csv"
    settings = config(
        cache_dir,
        methods=[SRS_T, TINY_JOINT],
        budgets=[10],
        replications=2,
        save_replications=str(folder),
        output=str(out),
    )
    first = run_study(StudyConfig.model_validate(settings))
    for result in first:
        joint = [row for row in result.summaries if row.method == "tiny-joint"]
        assert len(joint) == 1 and joint[0].n == 10 and joint[0].coverage is not None
        assert 0 < joint[0].rmse < 0.3

    with out.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6 and {row["suite"] for row in rows} == {"trio"}
    assert {(row["task"], row["method"]) for row in rows} == {
        (task, method) for task in ("one", "two", "three") for method in ("srs-t", "tiny-joint")
    }
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    assert len(index["replays"]) == 6 and {entry["suite"] for entry in index["replays"]} == {"trio"}
    assert len(list(folder.glob("trio-*-tiny-joint.npz"))) == 3

    calls: list[str] = []
    real = study.replay_suite

    def counting(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        calls.append(args[0].name)  # type: ignore[attr-defined]
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(study, "replay_suite", counting)
    again = run_study(StudyConfig.model_validate(settings))
    assert calls == [] and [r.summaries for r in again] == [r.summaries for r in first]
    # one task's file gone: the method is replayed again for the whole suite
    next(folder.glob("trio-two-*-srs-t.npz")).unlink()
    run_study(StudyConfig.model_validate(settings))
    assert calls == ["srs-t"]


def test_tasks_and_suites_in_one_study(cache_dir: Path) -> None:
    settings = config(
        cache_dir,
        tasks=[{"task": "two", "context": {"harness": "sim"}}],
        methods=[SRS_T],
        budgets=[10],
    )
    results = run_study(StudyConfig.model_validate(settings))
    assert [(r.suite, r.task) for r in results] == [
        ("", "two"),
        ("trio", "one"),
        ("trio", "two"),
        ("trio", "three"),
    ]
    # on its own, a task uses every system it has; in the suite, only those the tasks share
    assert results[0].history + results[0].targets == 55
    assert np.isfinite([r.summaries[0].rmse for r in results]).all()


def test_budgets_larger_than_the_smallest_task_are_skipped(cache_dir: Path) -> None:
    results = run_study(
        StudyConfig.model_validate(config(cache_dir, methods=[SRS_T], budgets=[10, 60]))
    )
    for result in results:
        assert [row.n for row in result.summaries] == [10]
        assert result.skipped == {"budget 60": "the smallest task of the suite has only 50 items"}


def test_suite_config_validation(cache_dir: Path) -> None:
    assert needs_suite(TINY_JOINT) and not needs_suite(SRS_T) and not needs_suite(ANCHORS)
    assert needs_suite(
        {"selectors": [{"kind": "srs"}], "estimator": {"kind": "p_irt", "irt": {"scope": "suite"}}}
    )
    assert needs_suite({"selectors": [{"kind": "anchor_points_irt", "irt": {"scope": "suite"}}]})
    assert not needs_suite(
        {
            "selectors": [{"kind": "anchor_points_irt", "irt": {"dims": 2}}],
            "estimator": {"kind": "p_irt"},
        }
    )

    full = {
        "name": "trio",
        "tasks": [{"task": "one", "context": {"score": "correctness"}}, "two"],
        "context": {"harness": "sim"},
    }
    parsed = StudyConfig.model_validate(config(cache_dir, suites=[full])).suites[0].specs()
    assert [(spec.task, spec.context) for spec in parsed] == [
        ("one", {"harness": "sim", "score": "correctness"}),
        ("two", {"harness": "sim"}),
    ]
    bad = [
        {"suites": []},  # neither tasks nor suites
        {"suites": [{"name": "trio", "tasks": []}]},
        {"suites": [{"name": "trio", "tasks": ["one", "one"]}]},
        {"suites": [{"name": "a", "tasks": ["one"]}, {"name": "a", "tasks": ["two"]}]},
        {"budgets": [0.1]},  # a share is a different number of items on every task
        {"suites": [{"name": "trio", "tasks": ["one"], "contxt": {}}]},  # a misspelt key
        # a method that learns across tasks cannot also run on a task listed on its own
        {"tasks": [{"task": "one"}], "methods": [TINY_JOINT]},
    ]
    for change in bad:
        with pytest.raises((ValidationError, ValueError)):
            StudyConfig.model_validate(config(cache_dir, **change))
    with pytest.raises(ValueError, match="cannot run on the tasks listed under `tasks`"):
        StudyConfig.model_validate(config(cache_dir, tasks=[{"task": "one"}], methods=[TINY_JOINT]))
    # without suites, a method that needs one is refused before anything runs
    with pytest.raises(ValueError, match="learns across the tasks of a suite"):
        StudyConfig.model_validate(
            {**config(cache_dir, methods=[TINY_JOINT]), "suites": [], "tasks": [{"task": "one"}]}
        )
