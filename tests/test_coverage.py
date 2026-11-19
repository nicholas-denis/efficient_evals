"""The as-if-SRS interval, saved replays, and intervals rebuilt from them after the fact."""

import json
from pathlib import Path

import numpy as np
import pytest

from efficient_evals import Method, build_method
from efficient_evals.data import ItemFrame, ResultCache, ScoreMatrix, SystemKey, simulate_irt
from efficient_evals.data.result_cache import BlockRow
from efficient_evals.estimate import INTERVALS, Mean, SRSMean
from efficient_evals.evaluate import ReplayResult, StudyConfig, replay, run_study, summarise
from efficient_evals.evaluate.coverage import (
    as_if_srs_bounds,
    as_if_srs_coverage,
    standardized_errors,
    sufficient,
)
from efficient_evals.select import SRS, BestRand, FixedIds

SIM = simulate_irt(70, 300, seed=8).matrix
HISTORY = SIM.subset(systems=SIM.systems[:40])
TARGETS = SIM.subset(systems=SIM.systems[40:])


def graded_matrix(seed: int = 0) -> ScoreMatrix:
    scores = np.random.default_rng(seed).beta(2, 3, size=(25, 240)).astype(np.float32)
    systems = tuple(SystemKey("sim", f"g{i}") for i in range(25))
    return ScoreMatrix(systems, ItemFrame.of(f"i{j}" for j in range(240)), scores)


# ---------------------------------------------------------------- the as-if-SRS estimator


def test_assume_srs_applies_the_srs_formulas_to_any_single_selection() -> None:
    rng = np.random.default_rng(0)
    strict = Method("b", (BestRand(),), SRSMean())
    with pytest.raises(ValueError, match="cannot handle"):
        strict.plan(SIM.frame, 40, history=HISTORY, rng=rng)

    method = Method("bestrand-as-srs", (BestRand(),), SRSMean(interval="t", assume_srs=True))
    plan = method.plan(SIM.frame, 40, history=HISTORY, rng=np.random.default_rng(0))
    y = TARGETS.values(plan.item_ids, [TARGETS.systems[0]])[0]
    result = plan.estimate(y)
    assert result.interval_kind == "assumed" and result.details["assumed_srs"] is True
    assert result.estimate == pytest.approx(y.mean())
    assert result.details["sampled"] == 40 and result.details["pool"] == 300
    assert result.details["take_all"] == 0

    # exactly the numbers a simple random sample with these scores would get
    srs_plan = Method("srs", (SRS(),), SRSMean(interval="t")).plan(
        SIM.frame, 40, rng=np.random.default_rng(0)
    )
    as_srs = srs_plan.estimate(y)
    assert result.interval == pytest.approx(as_srs.interval) and result.se == pytest.approx(
        as_srs.se
    )
    assert as_srs.interval_kind == "design" and as_srs.details["assumed_srs"] is False


@pytest.mark.parametrize("interval", INTERVALS)
def test_assume_srs_with_every_interval_type_and_a_fixed_list(interval: str) -> None:
    ids = SIM.frame.item_ids[:30]
    plan = Method("fixed", (FixedIds(ids),), SRSMean(interval=interval, assume_srs=True)).plan(
        SIM.frame
    )
    result = plan.estimate(SIM.values(ids, [SIM.systems[5]])[0])
    assert result.interval_kind == "assumed" and result.details["interval"] == interval
    assert result.interval[0] <= result.estimate <= result.interval[1]


def test_assume_srs_refuses_mixed_selections_and_builds_from_config() -> None:
    mixed = Method("m", (FixedIds(SIM.frame.item_ids[:10]), SRS()), SRSMean(assume_srs=True))
    with pytest.raises(ValueError, match="cannot handle"):
        mixed.plan(SIM.frame, [None, 10], rng=np.random.default_rng(0))
    method = build_method(
        {
            "name": "bestrand-as-srs",
            "selectors": [{"kind": "bestrand", "probes": 5}],
            "estimator": {"kind": "srs_mean", "interval": "wilson", "assume_srs": True},
        }
    )
    plan = method.plan(SIM.frame, 25, history=HISTORY, rng=np.random.default_rng(1))
    many = plan.estimate_many(TARGETS.values(plan.item_ids))
    assert many.interval_kind == "assumed" and len(many) == TARGETS.n_systems


# ---------------------------------------------------------------- saved replays


def test_replay_keeps_standard_errors_and_score_type() -> None:
    out = replay(Method("srs", (SRS(),), SRSMean()), TARGETS, [20, 60], replications=15, seed=1)
    assert out.binary and out.se is not None and out.se.shape == out.error.shape
    assert np.isfinite(out.se).all() and (out.se >= 0).all()
    plain = replay(Method("srs", (SRS(),), Mean()), TARGETS, [20], replications=5, seed=1)
    assert plain.se is None and plain.binary
    graded = replay(Method("srs", (SRS(),), SRSMean()), graded_matrix(), [30], replications=5)
    assert not graded.binary and graded.se is not None


def test_replay_save_and_load_round_trip(tmp_path: Path) -> None:
    out = replay(
        Method("srs-exact", (SRS(),), SRSMean(interval="exact")),
        TARGETS,
        [20, 60],
        replications=12,
        seed=3,
    )
    path = out.save(tmp_path / "nested" / "replay.npz")
    back = ReplayResult.load(path)
    for name in ("method", "budgets", "targets", "N", "interval_kind", "level", "seed", "binary"):
        assert getattr(back, name) == getattr(out, name), name
    for name in ("truth", "item_variance", "error", "se", "covered", "width"):
        assert np.array_equal(getattr(back, name), getattr(out, name)), name
    assert summarise(back) == summarise(out)

    plain = replay(Method("srs", (SRS(),), Mean()), TARGETS, [20], replications=4, seed=3)
    again = ReplayResult.load(plain.save(tmp_path / "plain.npz"))
    assert again.se is None and again.covered is None and again.width is None


# ---------------------------------------------------------------- intervals rebuilt afterwards


@pytest.mark.parametrize("interval", INTERVALS)
def test_rebuilt_intervals_equal_the_ones_computed_during_the_replay(interval: str) -> None:
    method = Method("srs", (SRS(),), SRSMean(interval=interval))
    out = replay(method, TARGETS, [25, 80], replications=40, seed=5)
    for b in range(2):
        lower, upper = as_if_srs_bounds(out, b, interval=interval)
        covered = (lower <= out.truth[None, :]) & (out.truth[None, :] <= upper)
        assert np.allclose(upper - lower, out.width[b], atol=1e-6)
        agreement = (covered == out.covered[b]).mean()
        assert agreement == 1.0 if interval in ("exact", "wilson") else agreement > 0.999
        summary = as_if_srs_coverage(out, b, interval=interval)
        assert summary.coverage == pytest.approx(out.covered[b].mean(), abs=1e-3)
        assert summary.width == pytest.approx(float(out.width[b].mean()), abs=1e-6)
        assert summary.coverage + summary.miss_low + summary.miss_high == pytest.approx(1.0)
        assert summary.per_target.shape == (TARGETS.n_systems,) and summary.n == out.budgets[b]


def test_every_interval_and_level_can_be_rebuilt_from_one_replay() -> None:
    """One saved run is enough: no need to replay once per interval type."""
    out = replay(Method("srs", (SRS(),), Mean()), TARGETS, [60], replications=300, seed=2)
    assert out.se is None  # binary scores: the count of right answers is all that is needed
    by_type = {k: as_if_srs_coverage(out, 0, interval=k) for k in INTERVALS}
    assert by_type["z"].width < by_type["t"].width < by_type["exact"].width
    assert by_type["wilson"].width < by_type["exact"].width
    assert by_type["exact"].coverage >= by_type["t"].coverage
    for stats in by_type.values():
        assert 0.92 < stats.coverage < 0.99 and stats.coverage_se < 0.01
    levels = [
        as_if_srs_coverage(out, 0, interval="t", level=level).coverage
        for level in (0.5, 0.8, 0.95, 0.99)
    ]
    assert levels == sorted(levels) and abs(levels[0] - 0.5) < 0.04 and abs(levels[1] - 0.8) < 0.03
    no_fpc = as_if_srs_coverage(out, 0, interval="t", fpc=False)
    assert no_fpc.width > by_type["t"].width and no_fpc.coverage >= by_type["t"].coverage


def test_sufficient_statistics_binary_and_graded() -> None:
    out = replay(Method("srs", (SRS(),), SRSMean()), TARGETS, [40], replications=10, seed=4)
    stats = sufficient(out, 0)
    assert stats.successes is not None and (stats.n, stats.N) == (40, 300)
    assert np.allclose(stats.estimate, out.truth[None, :] + out.error[0], atol=1e-6)
    assert np.allclose(stats.se, out.se[0], atol=1e-6)  # the same as the estimator reported

    graded = graded_matrix()
    g = replay(Method("srs", (SRS(),), SRSMean()), graded, [50], replications=200, seed=4)
    assert sufficient(g, 0).successes is None
    assert 0.92 < as_if_srs_coverage(g, 0, interval="t").coverage < 0.98
    with pytest.raises(Exception, match="binary"):
        as_if_srs_coverage(g, 0, interval="exact")
    plain = replay(Method("srs", (SRS(),), Mean()), graded, [50], replications=3)
    with pytest.raises(ValueError, match="standard error"):
        sufficient(plain, 0)


def test_weighted_estimates_cannot_be_treated_as_counts() -> None:
    out = replay(Method("srs", (SRS(),), Mean()), TARGETS, [40], replications=3)
    shifted = ReplayResult(**{**out.__dict__, "error": out.error + np.float32(0.004)})
    with pytest.raises(ValueError, match="not plain means"):
        sufficient(shifted, 0)


def test_standardized_errors_have_unit_spread_for_a_real_simple_random_sample() -> None:
    out = replay(Method("srs", (SRS(),), SRSMean()), TARGETS, [80], replications=600, seed=6)
    z = standardized_errors(out, 0)
    assert z.shape == out.error[0].shape
    assert abs(np.nanmean(z)) < 0.05 and np.nanstd(z) == pytest.approx(1.0, abs=0.06)
    lone = replay(Method("srs", (SRS(),), SRSMean(interval="exact")), TARGETS, [1], replications=2)
    assert np.isnan(standardized_errors(lone, 0)).all()  # one item: no standard error


def test_as_if_srs_interval_on_bestrand_runs_end_to_end() -> None:
    method = Method("bestrand", (BestRand(probes=None),), SRSMean(assume_srs=True))
    out = replay(method, TARGETS, [40], history=HISTORY, replications=200, seed=9)
    assert out.interval_kind == "assumed" and out.covered is not None
    stats = as_if_srs_coverage(out, 0, interval="t")
    assert stats.coverage == pytest.approx(out.covered[0].mean(), abs=1e-3)
    assert 0.93 < stats.coverage <= 1.0
    # BestRand is at least as accurate as its SRS standard error claims
    assert np.nanstd(standardized_errors(out, 0)) < 1.03


# ---------------------------------------------------------------- saving from a study


def test_a_study_can_save_every_replication(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path / "cache")
    cache.add_block(
        "quiz",
        {"harness": "sim"},
        [BlockRow(s) for s in SIM.systems],
        SIM.frame.item_ids,
        SIM.scores,
    )
    cache.close()
    folder = tmp_path / "replays"
    config = StudyConfig.model_validate(
        {
            "cache_dir": str(tmp_path / "cache"),
            "tasks": [{"task": "quiz"}],
            "split": {"targets": 0.3, "seed": 0},
            "budgets": [20, 50],
            "replications": 25,
            "seed": 1,
            "methods": [
                {
                    "name": "srs",
                    "selectors": [{"kind": "srs"}],
                    "estimator": {"kind": "srs_mean", "interval": "t"},
                },
                {
                    "name": "bestrand",
                    "selectors": [{"kind": "bestrand", "probes": 5, "candidates": 8}],
                    "estimator": {"kind": "srs_mean", "interval": "t", "assume_srs": True},
                },
            ],
            "save_replications": str(folder),
        }
    )
    (result,) = run_study(config)
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    assert index["config"]["replications"] == 25 and index["config"]["seed"] == 1
    assert [entry["method"] for entry in index["replays"]] == ["srs", "bestrand"]
    for entry, kind in zip(index["replays"], ("design", "assumed"), strict=True):
        assert entry["task"] == "quiz" and entry["context"] == {"harness": "sim"}
        assert (entry["items"], entry["targets"]) == (300, 21)
        saved = ReplayResult.load(folder / entry["file"])
        assert saved.interval_kind == kind and saved.error.shape == (2, 25, 21)
        assert summarise(saved) == [r for r in result.summaries if r.method == entry["method"]]
    assert index["replays"][1]["method_config"]["estimator"]["assume_srs"] is True
