"""Running models on benchmarks: cache first, run what is missing, keep what was paid for."""

import csv
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from efficient_evals.data import ResultCache, SystemKey, simulate_irt
from efficient_evals.data.item_map import map_items
from efficient_evals.data.result_cache import BlockRow
from efficient_evals.run import (
    BenchmarkSpec,
    CallsFailed,
    ModelSpec,
    RunConfig,
    RunOutcome,
    format_rows,
    load_definitions,
    load_run,
    run_evaluations,
)

SIM = simulate_irt(64, 200, dims=2, seed=7)
ITEMS = [f"q{j}" for j in range(200)]
OLD = {"harness": "old-harness", "score": "correctness"}
# the three models to evaluate answer like the last three simulated systems
MODELS = ["acme/alpha", "acme/beta", "other/gamma"]
ANSWERS = {name: SIM.matrix.scores[61 + k] for k, name in enumerate(MODELS)}

DEFINITIONS = {
    "quiz": {
        "task": "quiz",
        "inspect": {"task": "fake/quiz"},
        "generate": {"temperature": 0},
        "borrowed_history": {
            "context": {"harness": "old-harness"},
            "items": {"kind": "prefix", "prefix": "id-"},
        },
    },
    # the same dataset, but only the 120 items the old results cover count as the benchmark
    "quiz_covered": {
        "task": "quiz",
        "inspect": {"task": "fake/quiz"},
        "generate": {"temperature": 0},
        "frame": "borrowed",
        "borrowed_history": {
            "task": "quiz_part",
            "context": {"harness": "old-harness"},
            "items": {"kind": "position"},
        },
    },
    "old_quiz": {"task": "quiz", "context": {"harness": "old-harness"}},  # cached results only
}


class FakeBackend:
    """Answers from the simulated matrix, and counts what it is asked to do."""

    def __init__(self) -> None:
        self.listed = 0
        self.checked = 0
        self.calls: list[tuple[str, str, int]] = []  # (benchmark task, model, items run)
        self.broken: set[str] = set()  # items that fail
        self.no_key = False

    def item_ids(self, spec: BenchmarkSpec) -> Sequence[str]:
        self.listed += 1
        return ITEMS

    def preflight(self, config: RunConfig) -> None:
        self.checked += 1
        if self.no_key:
            raise CallsFailed("the key LAS_API_KEY is not set")

    def run(
        self, spec: BenchmarkSpec, model: ModelSpec, item_ids: Sequence[str], config: RunConfig
    ) -> RunOutcome:
        self.calls.append((spec.task, model.model, len(item_ids)))
        answers = ANSWERS[model.model]
        good = {i: float(answers[int(i[1:])]) for i in item_ids if i not in self.broken}
        bad = {i: "429 insufficient funds" for i in item_ids if i in self.broken}
        return RunOutcome(
            good, bad, log=f"logs/{model.model.replace('/', '-')}.eval", source="fake 1.0"
        )


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """A cache holding old results of 50 systems: all 200 items, and the first 120 separately."""
    cache = ResultCache(tmp_path / "cache")
    rows = [BlockRow(s) for s in SIM.matrix.systems[:50]]
    cache.add_block("quiz", OLD, rows, [f"id-q{j}" for j in range(200)], SIM.matrix.scores[:50])
    cache.add_block(
        "quiz_part", OLD, rows, [str(j) for j in range(120)], SIM.matrix.scores[:50, :120]
    )
    cache.close()
    (tmp_path / "benchmarks.yaml").write_text(yaml.safe_dump(DEFINITIONS), encoding="utf-8")
    return tmp_path


def config(home: Path, **changes: object) -> RunConfig:
    settings: dict = {
        "cache_dir": str(home / "cache"),
        "definitions": str(home / "benchmarks.yaml"),
        "benchmarks": ["quiz"],
        "models": MODELS[:2],
        "output": str(home / "out.csv"),
    }
    settings.update(changes)
    return RunConfig.model_validate(settings)


SRS_50 = {
    "name": "srs-50",
    "selectors": [{"kind": "srs"}],
    "estimator": {"kind": "srs_mean", "interval": "t"},
    "n": 50,
}
BESTRAND = {
    "name": "bestrand",
    "selectors": [{"kind": "bestrand", "probes": 3}],
    "estimator": {"kind": "srs_mean", "interval": "t", "assume_srs": True},
    "n": 40,
}


# ---------------------------------------------------------------- cache first, then run


def test_a_second_run_of_the_same_config_calls_nothing(home: Path) -> None:
    backend = FakeBackend()
    lines: list[str] = []
    first = run_evaluations(config(home), backend, progress=lines.append)
    assert backend.calls == [("quiz", "acme/alpha", 200), ("quiz", "acme/beta", 200)]
    assert [(r.benchmark, r.provider, r.model) for r in first] == [
        ("quiz", "acme", "alpha"),
        ("quiz", "acme", "beta"),
    ]
    for row, name in zip(first, MODELS, strict=False):
        # every item was run, so the estimate is the model's score on the benchmark
        assert row.estimate == pytest.approx(ANSWERS[name].mean()) and (row.n, row.N) == (200, 200)
        assert (row.cached, row.called, row.failed, row.status) == (0, 200, 0, "ok")
        assert row.method == "all-items" and row.interval_kind == "none" and row.history == "none"
        assert json.loads(row.context) == {
            "harness": "inspect",
            "inspect_task": "fake/quiz",
            "generate": {"temperature": 0},
        }
    assert first[0].log == "logs/acme-alpha.eval"

    backend.calls.clear()
    again = run_evaluations(config(home), backend, progress=lines.append)
    assert backend.calls == []  # everything came from the cache
    assert [(r.cached, r.called) for r in again] == [(200, 0), (200, 0)]
    assert [r.estimate for r in again] == [r.estimate for r in first]
    assert any("nothing to run" in line for line in lines)
    # the item list was asked for once and kept; the key check ran only when there were calls
    assert backend.listed == 1 and backend.checked == 1
    assert len(list((home / "cache" / "frames").glob("quiz-*.json"))) == 1

    with (home / "out.csv").open(encoding="utf-8", newline="") as handle:
        written = list(csv.DictReader(handle))
    assert len(written) == 2 and written[0]["model"] == "alpha" and written[0]["status"] == "ok"
    assert "alpha" in format_rows(again)

    # what was stored: under the benchmark's own definition, with where it came from
    cache = ResultCache(home / "cache")
    context = json.loads(first[0].context)
    assert cache.systems("quiz", context) == [SystemKey("acme", "alpha"), SystemKey("acme", "beta")]
    assert cache.get("quiz", SystemKey("acme", "alpha"), ITEMS, context).complete
    cache.close()


def test_only_missing_items_are_run_and_every_model_gets_the_same_items(home: Path) -> None:
    backend = FakeBackend()
    first = run_evaluations(config(home, method=SRS_50), backend)
    assert backend.calls == [("quiz", "acme/alpha", 50), ("quiz", "acme/beta", 50)]
    assert all(
        r.n == 50 and r.interval_kind == "design" and r.lower < r.estimate < r.upper for r in first
    )
    cache = ResultCache(home / "cache")
    context = json.loads(first[0].context)
    alpha = set(
        np.array(ITEMS)[cache.get("quiz", SystemKey("acme", "alpha"), ITEMS, context).found]
    )
    beta = set(np.array(ITEMS)[cache.get("quiz", SystemKey("acme", "beta"), ITEMS, context).found])
    cache.close()
    assert alpha == beta and len(alpha) == 50

    # another draw (another seed) overlaps the first: only the new items are called
    backend.calls.clear()
    second = run_evaluations(config(home, method=SRS_50, seed=1, models=MODELS[:1]), backend)
    (row,) = second
    assert 0 < row.cached < 50 and row.cached + row.called == 50
    assert backend.calls == [("quiz", "acme/alpha", row.called)]
    # a model seen for the first time is run in full; the others are not touched
    backend.calls.clear()
    run_evaluations(config(home, method=SRS_50, models=MODELS), backend)
    assert backend.calls == [("quiz", "other/gamma", 50)]


def test_a_changed_setting_is_another_benchmark_definition(home: Path) -> None:
    backend = FakeBackend()
    run_evaluations(config(home, method=SRS_50, models=MODELS[:1]), backend)
    definitions = load_definitions(home / "benchmarks.yaml")
    warmer = definitions["quiz"].model_copy(update={"generate": {"temperature": 0.7}})
    backend.calls.clear()
    rows = run_evaluations(
        config(home, method=SRS_50, models=MODELS[:1]), backend, definitions={"quiz": warmer}
    )
    assert backend.calls == [("quiz", "acme/alpha", 50)]  # not found under the new settings
    assert json.loads(rows[0].context)["generate"] == {"temperature": 0.7}


def test_dry_run_calls_nothing_and_stores_nothing(home: Path) -> None:
    backend = FakeBackend()
    lines: list[str] = []
    rows = run_evaluations(
        config(home, method=SRS_50, dry_run=True), backend, progress=lines.append
    )
    assert backend.calls == [] and backend.checked == 0
    assert [(r.status, r.cached, r.estimate) for r in rows] == [("dry run", 0, None)] * 2
    assert sum("50 would be run" in line for line in lines) == 2


# ---------------------------------------------------------------- history: own, or borrowed


def test_history_is_strict_unless_the_config_says_otherwise(home: Path) -> None:
    backend = FakeBackend()
    with pytest.raises(ValueError, match="history_strict is true"):
        run_evaluations(config(home, method=BESTRAND), backend)
    assert backend.calls == []

    lines: list[str] = []
    rows = run_evaluations(
        config(home, method=BESTRAND, history_strict=False), backend, progress=lines.append
    )
    assert [(r.history, r.history_systems, r.n, r.N) for r in rows] == [
        ("borrowed", 50, 40, 200)
    ] * 2
    assert all(r.interval_kind == "assumed" and r.status == "ok" for r in rows)
    assert any("borrowed from another definition" in line for line in lines)
    # a method that uses no history borrows none, whatever the setting
    (plain, _) = run_evaluations(config(home, method=SRS_50, history_strict=False), backend)
    assert (plain.history, plain.history_systems) == ("none", 0)
    # an estimator that learns from history counts too: p-IRT on a random sample
    p_irt = {
        "name": "srs-p",
        "selectors": [{"kind": "srs"}],
        "estimator": {"kind": "p_irt"},
        "n": 30,
    }
    with pytest.raises(ValueError, match="history_strict is true"):
        run_evaluations(config(home, method=p_irt), backend)


def test_the_covered_items_can_be_the_benchmark(home: Path) -> None:
    backend = FakeBackend()
    rows = run_evaluations(
        config(home, benchmarks=["quiz_covered"], method=BESTRAND, history_strict=False), backend
    )
    assert [(r.N, r.n, r.history, r.history_systems) for r in rows] == [
        (120, 40, "borrowed", 50)
    ] * 2
    full = run_evaluations(config(home, benchmarks=["quiz_covered"]), backend)
    assert full[0].N == 120 and full[0].estimate == pytest.approx(
        ANSWERS["acme/alpha"][:120].mean()
    )
    # all 200 items as the benchmark, with old results for 120 of them only: refused
    definitions = load_definitions(home / "benchmarks.yaml")
    whole = definitions["quiz_covered"].model_copy(update={"frame": "all"})
    with pytest.raises(ValueError, match="no results for 80 of the 200 items"):
        run_evaluations(
            config(home, benchmarks=["quiz_covered"], method=BESTRAND, history_strict=False),
            backend,
            definitions={"quiz_covered": whole},
        )


def test_history_builds_up_from_ones_own_runs(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Start with no usable history; after enough full runs, methods learn from them."""
    backend = FakeBackend()
    others = [f"lab/m{k}" for k in range(4)]
    for k, name in enumerate(others):
        monkeypatch.setitem(ANSWERS, name, SIM.matrix.scores[52 + k])
    with pytest.raises(ValueError, match="0 systems have full results"):
        run_evaluations(config(home, method=BESTRAND, min_history=4, models=MODELS[:1]), backend)

    run_evaluations(config(home, models=others), backend)  # four models, every item
    backend.calls.clear()
    (row,) = run_evaluations(
        config(home, method=BESTRAND, min_history=4, models=MODELS[:1]), backend
    )
    assert (row.history, row.history_systems, row.status, row.n) == ("same", 4, "ok", 40)
    assert backend.calls == [("quiz", "acme/alpha", 40)]
    # the model being evaluated is never part of its own history: three systems are left
    with pytest.raises(ValueError, match="3 systems have full results"):
        run_evaluations(config(home, method=BESTRAND, min_history=4, models=others[:1]), backend)
    # with enough of its own, a benchmark does not borrow even when allowed to
    (row,) = run_evaluations(
        config(home, method=BESTRAND, min_history=4, models=MODELS[:1], history_strict=False),
        backend,
    )
    assert (row.history, row.history_systems) == ("same", 4)


# ---------------------------------------------------------------- when calls fail


def test_failed_calls_are_loud_and_lose_nothing(home: Path) -> None:
    backend = FakeBackend()
    backend.broken = {f"q{j}" for j in range(0, 200, 4)}  # a quarter of the items fail
    lines: list[str] = []
    with pytest.raises(CallsFailed, match="50 of 200 calls failed; 150 succeeded and are stored"):
        run_evaluations(config(home), backend, progress=lines.append)
    assert "CALLS FAILED" in lines and any("429 insufficient funds" in line for line in lines)
    assert backend.calls == [("quiz", "acme/alpha", 200)]  # stopped before the second model
    with (home / "out.csv").open(encoding="utf-8", newline="") as handle:
        (written,) = list(csv.DictReader(handle))
    assert (
        written["status"].startswith("failed:")
        and written["called"] == "150"
        and written["failed"] == "50"
    )
    assert written["estimate"] == ""  # no estimate from an incomplete set of items

    # the endpoint recovers: only the 50 failed items are called for the first model
    backend.broken = set()
    backend.calls.clear()
    rows = run_evaluations(config(home), backend)
    assert backend.calls == [("quiz", "acme/alpha", 50), ("quiz", "acme/beta", 200)]
    assert [(r.cached, r.called, r.status) for r in rows] == [(150, 50, "ok"), (0, 200, "ok")]


def test_on_error_continue_goes_on_to_the_next_model(home: Path) -> None:
    backend = FakeBackend()
    backend.broken = {"q3"}
    rows = run_evaluations(config(home, on_error="continue", method=None), backend)
    assert [r.status.split(":")[0] for r in rows] == ["failed", "failed"] and len(
        backend.calls
    ) == 2
    assert all(r.called == 199 and r.failed == 1 and r.estimate is None for r in rows)


def test_a_missing_key_stops_the_run_before_any_call(home: Path) -> None:
    backend = FakeBackend()
    backend.no_key = True
    with pytest.raises(CallsFailed, match="LAS_API_KEY is not set"):
        run_evaluations(config(home), backend)
    assert backend.calls == []


def test_a_benchmark_that_exists_only_in_the_cache(home: Path) -> None:
    backend = FakeBackend()
    old_system = f"{SIM.matrix.systems[0].provider}/{SIM.matrix.systems[0].model}"
    rows = run_evaluations(config(home, benchmarks=["old_quiz"], models=[old_system]), backend)
    assert rows[0].estimate == pytest.approx(SIM.matrix.scores[0].mean()) and rows[0].cached == 200
    assert backend.listed == 0 and backend.calls == []
    with pytest.raises(CallsFailed, match="exists only as cached results and cannot be run"):
        run_evaluations(config(home, benchmarks=["old_quiz"], models=MODELS[:1]), backend)


# ---------------------------------------------------------------- replay on benchmarks run here


def test_a_replay_study_with_own_models_as_targets_and_borrowed_history(home: Path) -> None:
    from efficient_evals.data import ItemFrame
    from efficient_evals.evaluate import StudyConfig, replay, run_study, summarise
    from efficient_evals.registry import build_method
    from efficient_evals.run.history import borrowed_history, same_definition_history

    def study(**changes: object) -> StudyConfig:
        settings: dict = {
            "cache_dir": str(home / "cache"),
            "definitions": str(home / "benchmarks.yaml"),
            "benchmarks": ["quiz"],
            "history_strict": False,
            "budgets": [20, 60],
            "replications": 30,
            "seed": 3,
            "methods": [
                {
                    "name": "srs-t",
                    "selectors": [{"kind": "srs"}],
                    "estimator": {"kind": "srs_mean", "interval": "t"},
                },
                {
                    "name": "bestrand",
                    "selectors": [{"kind": "bestrand", "probes": 3}],
                    "estimator": {"kind": "srs_mean", "interval": "t", "assume_srs": True},
                },
            ],
        }
        settings.update(changes)
        return StudyConfig.model_validate(settings)

    with pytest.raises(ValueError, match="has not been run under this definition yet"):
        run_study(study())
    run_evaluations(config(home, models=MODELS), FakeBackend())  # three models, every item

    lines: list[str] = []
    (result,) = run_study(study(), progress=lines.append)
    assert (result.task, result.items, result.targets, result.history) == ("quiz", 200, 3, 50)
    assert [(r.method, r.n) for r in result.summaries] == [
        ("srs-t", 20),
        ("srs-t", 60),
        ("bestrand", 20),
        ("bestrand", 60),
    ]
    assert any("borrowed" in line and "3 target systems" in line for line in lines)

    # the same numbers as replaying by hand: own models as targets, the old results as history
    cache = ResultCache(home / "cache")
    spec = load_definitions(home / "benchmarks.yaml")["quiz"]
    frame = ItemFrame.of(ITEMS)
    targets = same_definition_history(cache, "quiz", spec.run_context(), frame)
    history = borrowed_history(cache, spec, frame, ITEMS, exclude=targets.systems)
    cache.close()
    assert {s.model for s in targets.systems} == {
        "alpha",
        "beta",
        "gamma",
    } and history.n_systems == 50
    assert np.allclose(sorted(targets.truth()), sorted(ANSWERS[m].mean() for m in MODELS))
    method = build_method(study().methods[1])
    direct = summarise(replay(method, targets, [20, 60], history=history, replications=30, seed=3))
    assert list(result.summaries[2:]) == direct

    # the covered items as the benchmark; and a strict study splits the own models themselves
    (covered,) = run_study(study(benchmarks=["quiz_covered"]))
    assert (covered.items, covered.targets, covered.history) == (120, 3, 50)
    (strict,) = run_study(
        study(history_strict=True, split={"targets": 1, "seed": 0}, methods=study().methods[:1])
    )
    assert (strict.targets, strict.history) == (1, 2)
    with pytest.raises(ValueError, match="not defined"):
        run_study(study(benchmarks=["nope"]))


# ---------------------------------------------------------------- configs


def test_run_config(home: Path, tmp_path: Path) -> None:
    run = config(home, endpoint={"inspect_prefix": "openai-api/las", "api_key_env": "LAS_API_KEY"})
    assert run.history_strict is True and run.on_error == "stop" and run.method is None
    kimi = ModelSpec(model="deepinfra/moonshotai/Kimi-K3")
    assert kimi.system == SystemKey("deepinfra", "moonshotai/Kimi-K3")
    assert run.endpoint.inspect_name(kimi) == "openai-api/las/deepinfra/moonshotai/Kimi-K3"
    assert ModelSpec(model="local-model").system == SystemKey("unknown", "local-model")
    renamed = ModelSpec(model="x/y", provider="p", name="n", inspect_model="openai/y")
    assert (
        renamed.system == SystemKey("p", "n") and run.endpoint.inspect_name(renamed) == "openai/y"
    )

    path = tmp_path / "run.yaml"
    path.write_text(
        yaml.safe_dump({"benchmarks": ["quiz"], "models": MODELS, "method": SRS_50}),
        encoding="utf-8",
    )
    assert load_run(path).method.n == 50 and len(load_run(path).models) == 3
    bad = [
        {"models": []},
        {"benchmarks": ["quiz", "quiz"]},
        {"models": ["a/b", "a/b"]},
        {"method": {**SRS_50, "n": 0}},
        {"method": {**SRS_50, "n": 1.5}},
        {"method": {**SRS_50, "selectors": [{"kind": "nope"}]}},
        {"on_error": "ignore"},
        {"api_key": "sk-secret"},  # a key never goes in a config
    ]
    for change in bad:
        with pytest.raises((ValidationError, ValueError)):
            config(home, **change)
    with pytest.raises(ValueError, match="not defined"):
        run_evaluations(config(home, benchmarks=["nope"]), FakeBackend())
    with pytest.raises(ValueError, match="asks for 500 items"):
        run_evaluations(config(home, method={**SRS_50, "n": 500}), FakeBackend())
    for broken in (
        {"task": "t", "frame": "borrowed"},
        {"task": "t", "generate": {"temperature": 0}},
    ):
        with pytest.raises(ValidationError):
            BenchmarkSpec.model_validate(broken)


def test_item_maps(tmp_path: Path) -> None:
    ours = ["8603", "70", "12"]
    assert map_items({"kind": "identity"}, ours) == ours and map_items({}, ours) == ours
    assert map_items({"kind": "prefix", "prefix": "id"}, ours) == ["id8603", "id70", "id12"]
    assert map_items({"kind": "position"}, ours) == ["0", "1", "2"]
    assert map_items({"kind": "position", "start": 1}, ours) == ["1", "2", "3"]
    table = tmp_path / "map.csv"
    table.write_text("item_id,source_item_id\n70,a\n8603,b\n", encoding="utf-8")
    assert map_items({"kind": "file", "path": str(table)}, ours) == ["b", "a", None]
    for bad in ({"kind": "guess"}, {"kind": "prefix", "prefx": "id"}, {"kind": "file"}):
        with pytest.raises(ValueError):
            map_items(bad, ours)


# ---------------------------------------------------------------- mixed history, leave-one-out


def test_draws_of_history_systems_always_include_the_preferred_ones() -> None:
    from efficient_evals.data import draw_systems
    from efficient_evals.models import IRTSettings
    from efficient_evals.models.irt import _training_rows

    history = SIM.matrix.subset(systems=SIM.matrix.systems[:50])
    plain = draw_systems(history, 10, np.random.default_rng(3))
    # nothing preferred: exactly the draw made before this option existed
    assert (
        plain.tolist()
        == np.sort(np.random.default_rng(3).choice(50, size=10, replace=False)).tolist()
    )
    assert draw_systems(history, None, np.random.default_rng(3)).tolist() == list(range(50))
    assert draw_systems(history, 80, np.random.default_rng(3)).tolist() == list(range(50))

    own = [history.systems[41], history.systems[7], history.systems[48]]
    history.prefer(own)
    assert history.preferred == tuple(own)
    for seed in range(5):
        rows = draw_systems(history, 10, np.random.default_rng(seed))
        assert len(rows) == len(set(rows.tolist())) == 10 and {7, 41, 48} <= set(rows.tolist())
        assert rows.tolist() == sorted(rows.tolist())
    # more preferred than asked for: a draw among them
    assert set(draw_systems(history, 2, np.random.default_rng(0)).tolist()) < {7, 41, 48}
    # the IRT fit draws its training systems the same way
    assert {7, 41, 48} <= set(
        _training_rows(history, IRTSettings(systems=12), history.truth()).tolist()
    )
    with pytest.raises(KeyError):
        history.prefer([SIM.matrix.systems[60]])


def test_a_mixed_history_stacks_own_results_on_borrowed_ones(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from efficient_evals.data import ItemFrame
    from efficient_evals.run.history import mixed_history

    backend = FakeBackend()
    others = [f"lab/m{k}" for k in range(4)]
    for k, name in enumerate(others):
        monkeypatch.setitem(ANSWERS, name, SIM.matrix.scores[52 + k])
    # one model run here has the same name as a system in the downloaded results
    twin = SIM.matrix.systems[0]
    twin_name = f"{twin.provider}/{twin.model}"
    monkeypatch.setitem(ANSWERS, twin_name, 1 - SIM.matrix.scores[0])
    run_evaluations(config(home, models=[*others, twin_name]), backend)

    cache = ResultCache(home / "cache")
    spec = load_definitions(home / "benchmarks.yaml")["quiz"]
    frame = ItemFrame.of(ITEMS)
    stacked, n_own, n_borrowed = mixed_history(cache, spec, spec.run_context(), frame, ITEMS)
    cache.close()
    assert (n_own, n_borrowed, stacked.n_systems) == (5, 49, 54)  # the twin counts once, as ours
    assert set(stacked.preferred) == set(stacked.systems[:5]) and twin in stacked.preferred
    assert np.array_equal(stacked.scores[stacked.rows([twin])[0]], 1 - SIM.matrix.scores[0])
    assert stacked.complete and stacked.scores.shape == (54, 200)

    # in a run: the method learns from both, and the model being evaluated is in neither part
    mixed = config(home, method=BESTRAND, history_strict=False, history_mix=True, models=MODELS[:1])
    lines: list[str] = []
    (row,) = run_evaluations(mixed, backend, progress=lines.append)
    assert (row.history, row.history_systems, row.history_own, row.status) == ("mixed", 54, 5, "ok")
    assert any(
        "5 systems under this benchmark's own definition stacked with 49" in line for line in lines
    )
    (row,) = run_evaluations(
        mixed.model_copy(update={"models": [ModelSpec(model=others[0])]}), backend
    )
    assert (row.history_systems, row.history_own) == (53, 4)
    # without mixing, the same config borrows only (four of its own are too few to stand alone)
    (row,) = run_evaluations(
        config(home, method=BESTRAND, history_strict=False, models=MODELS[:1]), backend
    )
    assert (row.history, row.history_systems, row.history_own) == ("borrowed", 50, 0)
    with pytest.raises(ValueError, match="history_mix needs history_strict: false"):
        config(home, history_mix=True)


def test_a_leave_one_out_study(home: Path) -> None:
    from efficient_evals.data import ItemFrame
    from efficient_evals.evaluate import StudyConfig, replay, run_study, summarise
    from efficient_evals.evaluate.replay import combine_targets
    from efficient_evals.registry import build_method
    from efficient_evals.run.history import mixed_history, same_definition_history

    run_evaluations(config(home, models=MODELS), FakeBackend())  # three models, every item
    bestrand = {
        "name": "bestrand",
        "selectors": [{"kind": "bestrand", "probes": 3}],
        "estimator": {"kind": "srs_mean", "interval": "t", "assume_srs": True},
    }

    def study(**changes: object) -> StudyConfig:
        settings: dict = {
            "cache_dir": str(home / "cache"),
            "definitions": str(home / "benchmarks.yaml"),
            "benchmarks": ["quiz"],
            "history_strict": False,
            "history_mix": True,
            "leave_one_out": True,
            "budgets": [20, 60],
            "replications": 25,
            "seed": 3,
            "methods": [bestrand],
        }
        settings.update(changes)
        return StudyConfig.model_validate(settings)

    lines: list[str] = []
    (result,) = run_study(study(), progress=lines.append)
    assert (result.targets, result.history, result.items) == (
        3,
        52,
        200,
    )  # 50 borrowed + the 2 others
    assert any("leave-one-out; mixed: 2 run here + 50 borrowed" in line for line in lines)

    # by hand: each model in turn, with a history built without it
    cache = ResultCache(home / "cache")
    spec = load_definitions(home / "benchmarks.yaml")["quiz"]
    frame = ItemFrame.of(ITEMS)
    own = same_definition_history(cache, "quiz", spec.run_context(), frame)
    replays = []
    for system in own.systems:
        history, n_own, n_borrowed = mixed_history(
            cache, spec, spec.run_context(), frame, ITEMS, exclude=[system]
        )
        assert (n_own, n_borrowed) == (2, 50) and system not in history.systems
        replays.append(
            replay(
                build_method(bestrand),
                own.subset(systems=[system]),
                [20, 60],
                history=history,
                replications=25,
                seed=3,
            )
        )
    cache.close()
    together = combine_targets(replays)
    assert together.error.shape == (2, 25, 3) and together.targets == own.systems
    assert np.array_equal(together.truth, own.truth())
    assert list(result.summaries) == summarise(together)

    # the same with only the other models run here as history, and with only the borrowed one
    (strict,) = run_study(study(history_strict=True, history_mix=False))
    assert (strict.targets, strict.history) == (3, 2)
    (borrowed,) = run_study(study(history_mix=False))
    assert (borrowed.targets, borrowed.history) == (3, 50)
    with pytest.raises(ValueError, match="leave_one_out: true"):
        study(leave_one_out=False)
    with pytest.raises(ValueError, match="history_strict: false"):
        study(history_strict=True)


def test_an_interrupted_run_keeps_its_scores_and_starts_nothing_else(home: Path) -> None:
    class Interrupted(FakeBackend):
        stop_after: int | None = 70

        def run(
            self, spec: BenchmarkSpec, model: ModelSpec, item_ids: Sequence[str], config: RunConfig
        ) -> RunOutcome:
            whole = super().run(spec, model, item_ids, config)
            if self.stop_after is None:
                return whole
            done = dict(list(whole.scores.items())[: self.stop_after])  # Ctrl+C arrives here
            return RunOutcome(done, {}, log=whole.log, source=whole.source, interrupted=True)

    backend = Interrupted()
    lines: list[str] = []
    with pytest.raises(KeyboardInterrupt, match="70 of 200 scores were obtained and are stored"):
        run_evaluations(config(home, on_error="continue"), backend, progress=lines.append)
    assert backend.calls == [("quiz", "acme/alpha", 200)]  # the second model was not started
    assert any("interrupted" in line for line in lines) and "CALLS FAILED" not in lines
    with (home / "out.csv").open(encoding="utf-8", newline="") as handle:
        (written,) = list(csv.DictReader(handle))
    assert written["status"].startswith("interrupted:") and written["called"] == "70"

    # run again: only what is missing is called
    backend.stop_after = None
    backend.calls.clear()
    rows = run_evaluations(config(home, on_error="continue"), backend)
    assert backend.calls == [("quiz", "acme/alpha", 130), ("quiz", "acme/beta", 200)]
    assert [(r.cached, r.called, r.status) for r in rows] == [(70, 130, "ok"), (0, 200, "ok")]


def test_repeated_splits_of_the_models_run_here(home: Path) -> None:
    from efficient_evals.data import SystemKey
    from efficient_evals.evaluate import ReplayResult, StudyConfig, run_study

    run_evaluations(config(home, models=MODELS), FakeBackend())  # three models, every item
    # nine more models with full results under the benchmark's own definition
    spec = load_definitions(home / "benchmarks.yaml")["quiz"]
    cache = ResultCache(home / "cache")
    extra = [SystemKey("lab", f"m{k}") for k in range(9)]
    cache.add_block(
        "quiz", spec.run_context(), [BlockRow(s) for s in extra], ITEMS, SIM.matrix.scores[50:59]
    )
    cache.close()

    def study(**changes: object) -> StudyConfig:
        settings: dict = {
            "cache_dir": str(home / "cache"),
            "definitions": str(home / "benchmarks.yaml"),
            "benchmarks": ["quiz"],
            "history_strict": False,
            "own_split": {"targets": 4, "splits": 3, "seed": 1},
            "exclude_models": ["lab/m8"],
            "budgets": [20],
            "replications": 6,
            "seed": 3,
            "methods": [
                {
                    "name": "srs",
                    "selectors": [{"kind": "srs"}],
                    "estimator": {"kind": "srs_mean", "interval": "t"},
                    "budgets": [20, 45],
                },
                {
                    "name": "seed-plus-25",
                    "selectors": [{"kind": "srs", "as_seed": True}, {"kind": "srs", "n": 25}],
                    "predictor": {"kind": "difficulty_curve"},
                    "estimator": {
                        "kind": "prediction_powered",
                        "predictor_fit": "seed",
                        "intervals": "t",
                    },
                },
            ],
            "save_replications": str(home / "replays"),
        }
        settings.update(changes)
        return StudyConfig.model_validate(settings)

    # borrowed: the 50 old systems; the models run here that are not targets are left out
    lines: list[str] = []
    (borrowed,) = run_study(study(), progress=lines.append)
    assert (borrowed.targets, borrowed.history) == (11, 50)  # 12 models, one excluded
    assert any("3 splits with 4 targets each; borrowed" in line for line in lines)
    rows = {(r.method, r.n): r for r in borrowed.summaries}
    assert set(rows) == {("srs", 20), ("srs", 45), ("seed-plus-25", 20)}
    # a method that adds a sample of fixed size is compared with a random sample of the total
    assert (rows["seed-plus-25", 20].n_used, rows["srs", 45].n_used) == (45, 45)
    assert rows["seed-plus-25", 20].srs_rmse == pytest.approx(rows["srs", 45].srs_rmse)
    assert rows["seed-plus-25", 20].estimator == "difference"
    saved = ReplayResult.load(next((home / "replays").glob("*-seed-plus-25.npz")))
    assert saved.error.shape == (1, 6, 12) and saved.used == (45,)  # 3 splits of 4 targets
    assert all(f"{s.provider}/{s.model}" != "lab/m8" for s in saved.targets)
    # each split draws its own items: the same targets in two splits get different estimates
    assert len({tuple(saved.targets[i : i + 4]) for i in (0, 4, 8)}) == 3

    # own: only the other models of the pool; mixed: both
    (own,) = run_study(study(history_strict=True, save_replications=None))
    assert (own.targets, own.history) == (11, 7)
    (mixed,) = run_study(study(history_mix=True, save_replications=None))
    assert (mixed.targets, mixed.history) == (11, 57)
    with pytest.raises(ValueError, match="not both"):
        study(leave_one_out=True)
    with pytest.raises(ValueError, match="needs more"):
        run_study(study(own_split={"targets": 11, "splits": 1}))
    # a pool defined by another benchmark too: only models with full results on both count
    (pooled,) = run_study(study(pool_benchmarks=["quiz", "quiz_covered"], save_replications=None))
    assert pooled.targets == 11
