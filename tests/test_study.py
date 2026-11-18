"""Studies driven by a config: validation, context lookup, what is run, and what is written."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from efficient_evals.data import ResultCache, SystemKey, simulate_irt
from efficient_evals.data.result_cache import BlockRow
from efficient_evals.evaluate import (
    StudyConfig,
    load_study,
    replay,
    resolve_context,
    run_study,
    summarise,
)
from efficient_evals.evaluate.study import resolve_budgets
from efficient_evals.registry import build_method

BINARY = {"harness": "sim-a", "score": "correctness"}
BINARY_OTHER = {"harness": "sim-b", "score": "correctness"}
GRADED = {"harness": "sim-a", "score": "rubric"}


def srs(name: str, interval: str) -> dict:
    return {
        "name": name,
        "selectors": [{"kind": "srs"}],
        "estimator": {"kind": "srs_mean", "interval": interval},
    }


def base_config(tmp_path: Path, **changes: object) -> dict:
    config = {
        "cache_dir": str(tmp_path / "cache"),
        "tasks": [{"task": "quiz", "context": {"harness": "sim-a"}}],
        "split": {"kind": "random", "targets": 0.25, "seed": 1},
        "budgets": [20, 60],
        "replications": 40,
        "seed": 3,
        "methods": [srs("srs-t", "t"), srs("srs-exact", "exact")],
    }
    config.update(changes)
    return config


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    """A cache with a binary task under two harnesses and one graded task."""
    cache = ResultCache(tmp_path / "cache")
    sim = simulate_irt(40, 300, seed=0).matrix
    rows = [BlockRow(s) for s in sim.systems]
    cache.add_block("quiz", BINARY, rows, sim.frame.item_ids, sim.scores)
    cache.add_block("quiz", BINARY_OTHER, rows, sim.frame.item_ids, 1 - sim.scores)
    graded = np.random.default_rng(0).beta(2, 2, size=(40, 120)).astype(np.float32)
    cache.add_block("essay", GRADED, rows, [f"e{j}" for j in range(120)], graded)
    cache.set_system_meta({s: {"date": f"2025-01-{i + 1:02d}"} for i, s in enumerate(sim.systems)})
    cache.close()
    return tmp_path


# ---------------------------------------------------------------- config validation


def test_config_defaults_and_validation(tmp_path: Path) -> None:
    config = StudyConfig.model_validate(base_config(tmp_path))
    assert config.level == 0.95 and config.split.max_targets is None and config.output is None
    assert isinstance(config.split.targets, float)
    assert isinstance(
        StudyConfig.model_validate(base_config(tmp_path, split={"targets": 5})).split.targets, int
    )

    bad = [
        {"budgets": []},
        {"budgets": [0, 10]},
        {"replications": 0},
        {"level": 1.0},
        {"tasks": []},
        {"methods": []},
        {"replicatons": 10},  # a misspelt key
        {"split": {"kind": "alphabetical"}},
        {"tasks": [{"task": "quiz", "harness": "sim-a"}]},  # context keys belong under `context`
        {"methods": [srs("a", "t"), srs("a", "exact")]},  # duplicate names
        {"methods": [srs("a", "bogus")]},  # an interval that does not exist
        {"methods": [{"name": "a", "selectors": [{"kind": "nope"}]}]},
    ]
    for change in bad:
        with pytest.raises((ValidationError, ValueError)):
            StudyConfig.model_validate(base_config(tmp_path, **change))


def test_load_study_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(base_config(tmp_path)), encoding="utf-8")
    config = load_study(path)
    assert config.budgets == [20, 60] and config.methods[1]["estimator"]["interval"] == "exact"
    path.write_text("budgets: [10]\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_study(path)


def test_shipped_configs_are_valid() -> None:
    folder = Path(__file__).resolve().parents[1] / "configs"
    names = sorted(p.name for p in folder.glob("replay_*.yaml"))
    assert {
        "replay_example.yaml",
        "replay_srs_all_tasks.yaml",
        "replay_bestrand_all_tasks.yaml",
    } <= set(names)
    for name in names:
        config = load_study(folder / name)
        assert config.methods and (config.tasks or config.suites or config.benchmarks)


# ---------------------------------------------------------------- finding the cached task


def test_resolve_context(cache_dir: Path) -> None:
    cache = ResultCache(cache_dir / "cache")
    assert resolve_context(cache, "quiz", {"harness": "sim-b"}) == BINARY_OTHER
    assert resolve_context(cache, "quiz", BINARY) == BINARY
    assert resolve_context(cache, "essay") == GRADED  # only one version: no context needed
    with pytest.raises(KeyError, match="matches 2 cached versions"):
        resolve_context(cache, "quiz", {"score": "correctness"})
    with pytest.raises(KeyError, match="matches 0 cached versions"):
        resolve_context(cache, "quiz", {"harness": "sim-z"})
    with pytest.raises(KeyError, match="not in the cache"):
        resolve_context(cache, "missing")
    cache.close()


# ---------------------------------------------------------------- running a study


def test_run_study_matches_a_direct_replay(cache_dir: Path) -> None:
    config = StudyConfig.model_validate(base_config(cache_dir))
    lines: list[str] = []
    (result,) = run_study(config, progress=lines.append)
    assert (result.task, result.context) == ("quiz", BINARY)
    assert (result.items, result.history, result.targets) == (300, 30, 10)
    assert result.skipped == {} and result.seconds > 0
    assert [(r.method, r.n) for r in result.summaries] == [
        ("srs-t", 20),
        ("srs-t", 60),
        ("srs-exact", 20),
        ("srs-exact", 60),
    ]
    assert any("quiz (sim-a)" in line for line in lines)

    # the same numbers as calling the pieces by hand
    from efficient_evals.data import load_scores, split_systems

    cache = ResultCache(cache_dir / "cache")
    scores = load_scores(cache, "quiz", BINARY)
    split = split_systems(scores.systems, targets=0.25, seed=1)
    direct = summarise(
        replay(
            build_method(srs("srs-t", "t")),
            scores.subset(systems=split.targets),
            [20, 60],
            history=scores.subset(systems=split.history),
            replications=40,
            seed=3,
        )
    )
    cache.close()
    assert list(result.summaries[:2]) == direct
    assert result.target_scores[0] < result.target_scores[1]
    assert run_study(config)[0].summaries == result.summaries  # reproducible


def test_the_interval_named_in_the_config_is_the_one_used(cache_dir: Path) -> None:
    methods = [srs("t", "t"), srs("z", "z"), srs("exact", "exact"), srs("wilson", "wilson")]
    config = StudyConfig.model_validate(base_config(cache_dir, methods=methods, budgets=[30]))
    by_name = {row.method: row for row in run_study(config)[0].summaries}
    # same samples, so the point estimates agree and only the intervals differ
    assert len({row.rmse for row in by_name.values()}) == 1
    assert by_name["z"].width < by_name["t"].width
    assert by_name["z"].coverage <= by_name["t"].coverage
    assert by_name["wilson"].width < by_name["exact"].width
    assert len({round(row.width, 6) for row in by_name.values()}) == 4


def test_study_options_split_level_and_max_targets(cache_dir: Path) -> None:
    few = StudyConfig.model_validate(
        base_config(cache_dir, split={"kind": "chronological", "targets": 8, "max_targets": 3})
    )
    (result,) = run_study(few)
    assert (result.history, result.targets) == (32, 3)
    wide = run_study(StudyConfig.model_validate(base_config(cache_dir, level=0.99)))[0]
    narrow = run_study(StudyConfig.model_validate(base_config(cache_dir, level=0.8)))[0]
    assert wide.summaries[0].width > narrow.summaries[0].width
    assert wide.summaries[0].bias == narrow.summaries[0].bias


def test_unsuitable_methods_and_budgets_are_skipped_with_a_reason(cache_dir: Path) -> None:
    config = StudyConfig.model_validate(
        base_config(
            cache_dir,
            tasks=[{"task": "essay"}, {"task": "quiz", "context": {"harness": "sim-b"}}],
            budgets=[50, 200],
        )
    )
    essay, quiz = run_study(config)
    assert "needs binary scores" in essay.skipped["srs-exact"]
    assert "only 120 items" in essay.skipped["budget 200"]
    assert [(r.method, r.n) for r in essay.summaries] == [("srs-t", 50)]
    assert quiz.skipped == {} and len(quiz.summaries) == 4

    too_big = StudyConfig.model_validate(base_config(cache_dir, budgets=[1000]))
    (nothing,) = run_study(too_big)
    assert nothing.summaries == () and list(nothing.skipped) == ["budget 1000"]


def test_budgets_as_counts_and_shares(cache_dir: Path) -> None:
    assert resolve_budgets([50, 0.1, 0.5], 300) == [50, 30, 150]
    assert resolve_budgets([0.02, 0.05], 1319) == [26, 66]  # rounded to the nearest item
    assert resolve_budgets([0.001], 300) == [1]  # never below one item
    assert resolve_budgets([30, 0.1, 400, 1.0], 300) == [30, 300]  # repeats and oversize dropped
    config = StudyConfig.model_validate(
        base_config(
            cache_dir,
            budgets=[0.1, 60],
            tasks=[{"task": "quiz", "context": BINARY}, {"task": "essay"}],
        )
    )
    assert isinstance(config.budgets[0], float) and isinstance(config.budgets[1], int)
    quiz, essay = run_study(config)
    assert sorted({r.n for r in quiz.summaries}) == [30, 60]  # 10% of 300 items
    assert sorted({r.n for r in essay.summaries}) == [12, 60]  # 10% of 120 items
    for bad in ([0.0], [1.5], [-0.2]):
        with pytest.raises(ValidationError):
            StudyConfig.model_validate(base_config(cache_dir, budgets=bad))


def test_a_history_based_method_runs_from_a_config(cache_dir: Path) -> None:
    bestrand = {
        "name": "bestrand",
        "selectors": [{"kind": "bestrand", "probes": 5, "candidates": 16}],
        "estimator": {"kind": "mean"},
    }
    config = StudyConfig.model_validate(
        base_config(cache_dir, methods=[bestrand, srs("srs-t", "t")], budgets=[30], replications=30)
    )
    (result,) = run_study(config)
    by_name = {row.method: row for row in result.summaries}
    assert by_name["bestrand"].coverage is None and by_name["srs-t"].coverage is not None
    assert by_name["bestrand"].rmse > 0 and by_name["bestrand"].mae_p95 >= by_name["bestrand"].mae
    assert by_name["bestrand"].srs_rmse == by_name["srs-t"].srs_rmse  # same targets, same theory


def test_an_interrupted_study_resumes_from_saved_replays(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import efficient_evals.evaluate.study as study

    folder, out = cache_dir / "replays", cache_dir / "reports" / "s.csv"
    settings = base_config(
        cache_dir,
        tasks=[{"task": "quiz", "context": BINARY}, {"task": "essay"}],
        methods=[srs("srs-t", "t")],
        save_replications=str(folder),
        output=str(out),
    )
    first = run_study(StudyConfig.model_validate(settings))

    calls = []
    real_replay = study.replay

    def counting(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        calls.append(args[0].name)  # type: ignore[attr-defined]
        return real_replay(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(study, "replay", counting)
    lines: list[str] = []
    again = run_study(StudyConfig.model_validate(settings), progress=lines.append)
    assert calls == [] and sum("reusing saved replications" in line for line in lines) == 2
    assert [r.summaries for r in again] == [r.summaries for r in first]

    # any change to the settings means the saved replay no longer applies
    run_study(StudyConfig.model_validate({**settings, "seed": 99}))
    assert calls == ["srs-t", "srs-t"]
    calls.clear()
    run_study(StudyConfig.model_validate({**settings, "seed": 99, "budgets": [20]}))
    assert calls == ["srs-t", "srs-t"]
    # a replay whose note is missing (the run died while writing it) is computed again
    calls.clear()
    next(folder.glob("quiz-*.npz.json")).unlink()
    run_study(StudyConfig.model_validate({**settings, "seed": 99, "budgets": [20]}))
    assert calls == ["srs-t"]


def test_outputs_are_written_after_every_task(cache_dir: Path) -> None:
    """If a later task fails, the tasks already finished are on disk."""
    folder, out = cache_dir / "replays", cache_dir / "reports" / "partial.csv"
    settings = base_config(
        cache_dir,
        tasks=[{"task": "quiz", "context": BINARY}, {"task": "not-cached"}],
        methods=[srs("srs-t", "t")],
        save_replications=str(folder),
        output=str(out),
    )
    with pytest.raises(KeyError, match="not in the cache"):
        run_study(StudyConfig.model_validate(settings))
    with out.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {r["task"] for r in rows} == {"quiz"} and len(rows) == 2
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    assert [e["task"] for e in index["replays"]] == ["quiz"]


def test_summary_is_written_as_csv(cache_dir: Path) -> None:
    out = cache_dir / "reports" / "summary.csv"
    config = StudyConfig.model_validate(base_config(cache_dir, output=str(out)))
    (result,) = run_study(config)
    with out.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4 and rows[0]["task"] == "quiz" and rows[0]["method"] == "srs-t"
    assert int(rows[0]["targets"]) == 10 and int(rows[0]["items"]) == 300
    assert float(rows[1]["rmse"]) == pytest.approx(result.summaries[1].rmse)
    assert '"harness": "sim-a"' in rows[0]["context"]


def test_a_study_uses_an_open_cache_without_closing_it(cache_dir: Path) -> None:
    cache = ResultCache(cache_dir / "cache")
    config = StudyConfig.model_validate(base_config(cache_dir, cache_dir="does-not-exist"))
    assert run_study(config, cache=cache)[0].targets == 10
    assert cache.systems("quiz", BINARY)[0] == SystemKey("simulated", "system-00000")
    cache.close()
