"""Item weights: a task's score as a weighted mean of its items, and the methods that support it."""

import csv
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from efficient_evals import Method
from efficient_evals.data import (
    ItemFrame,
    ResultCache,
    ScoreMatrix,
    balance_weights,
    item_weights,
    load_scores,
    simulate_irt,
)
from efficient_evals.data.result_cache import BlockRow
from efficient_evals.data.weights import groups_from_ids
from efficient_evals.estimate import ItemWeightsError, Mean, ScoreTypeError, SRSMean
from efficient_evals.evaluate import StudyConfig, replay, run_study, summarise
from efficient_evals.select import SRS, BestRand, FixedIds

# three sub-tasks of very different sizes; the small one is the hardest
SIM = simulate_irt(60, 300, seed=5)
SIZES = {"algebra": 200, "law": 80, "logic": 20}
IDS = [f"{name}/{j}" for name, size in SIZES.items() for j in range(size)]
GROUPS = [name for name, size in SIZES.items() for _ in range(size)]
SCORES = SIM.matrix.scores.copy()
SCORES[:, 280:] &= np.random.default_rng(0).random((60, 20)) < 0.4
WEIGHTS = balance_weights(GROUPS)
PLAIN = ScoreMatrix(SIM.matrix.systems, ItemFrame.of(IDS), SCORES)
WEIGHTED = ScoreMatrix(SIM.matrix.systems, ItemFrame.of(IDS, WEIGHTS), SCORES)


def test_balance_weights_make_every_group_count_equally() -> None:
    assert WEIGHTS.mean() == pytest.approx(1.0) and WEIGHTS.sum() == pytest.approx(300)
    assert WEIGHTS[0] == pytest.approx(300 / (3 * 200)) and WEIGHTS[299] == pytest.approx(
        300 / (3 * 20)
    )
    for start, stop in ((0, 200), (200, 280), (280, 300)):
        assert WEIGHTS[start:stop].sum() == pytest.approx(100)
    assert groups_from_ids(["a/b/3", "a/b/4", "c/0"]) == ["a/b", "a/b", "c"]
    assert groups_from_ids(["a-3", "b-0"], separator="-") == ["a", "b"]
    with pytest.raises(ValueError, match="no sub-task"):
        groups_from_ids(["17"])
    with pytest.raises(ValueError, match="no items"):
        balance_weights([])


def test_weights_from_a_config_entry(tmp_path: Path) -> None:
    assert np.allclose(item_weights({"kind": "balance", "groups": "id_prefix"}, IDS), WEIGHTS)
    assert np.allclose(item_weights({"kind": "balance"}, IDS), WEIGHTS)

    groups_file, weights_file = tmp_path / "groups.csv", tmp_path / "weights.csv"
    with groups_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item_id", "group"])
        writer.writerows(zip(reversed(IDS), reversed(GROUPS), strict=True))  # any row order
    assert np.allclose(item_weights({"kind": "balance", "groups": str(groups_file)}, IDS), WEIGHTS)
    with weights_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item_id", "weight"])
        writer.writerows((item, 2 if item.startswith("logic") else 1) for item in IDS)
    from_file = item_weights({"kind": "file", "path": str(weights_file)}, IDS)
    assert from_file[0] == 1 and from_file[299] == 2

    for bad in ({"kind": "tilt"}, {"kind": "balance", "by": "x"}, {"kind": "file"}, {}):
        with pytest.raises(ValueError):
            item_weights(bad, IDS)
    with pytest.raises(ValueError, match="no row for 1 items"):
        item_weights({"kind": "file", "path": str(weights_file)}, [*IDS, "extra/0"])
    with pytest.raises(ValueError, match="columns item_id and group"):
        item_weights({"kind": "balance", "groups": str(weights_file)}, IDS)


def test_a_frame_with_weights() -> None:
    frame = ItemFrame.of(["a", "b", "c", "d"], [2, 2, 4, 8])
    assert np.allclose(frame.weights, [0.5, 0.5, 1, 2])  # rescaled to average 1
    assert frame.frame_hash != ItemFrame.of(["a", "b", "c", "d"]).frame_hash
    assert frame.frame_hash == ItemFrame.of(["a", "b", "c", "d"], [1, 1, 2, 4]).frame_hash
    assert ItemFrame.of(["a", "b"]).weights is None
    part = frame.sub(["d", "a"])
    assert part.item_ids == ("d", "a") and np.allclose(part.weights, [1.6, 0.4])
    assert ItemFrame.of(["a", "b"]).sub(["b"]).weights is None
    with pytest.raises(ValueError):
        frame.weights[0] = 9.0  # read-only
    for bad in ([1, 2, 3], [1, -1, 1, 1], [0, 0, 0, 0], [1, np.nan, 1, 1]):
        with pytest.raises(ValueError):
            ItemFrame.of(["a", "b", "c", "d"], bad)


def test_the_truth_is_the_weighted_score() -> None:
    by_group = np.stack(
        [
            SCORES[:, :200].mean(axis=1),
            SCORES[:, 200:280].mean(axis=1),
            SCORES[:, 280:].mean(axis=1),
        ]
    )
    assert np.allclose(WEIGHTED.truth(), by_group.mean(axis=0))  # the mean of the sub-task means
    assert np.allclose(PLAIN.truth(), SCORES.mean(axis=1))
    assert not np.allclose(WEIGHTED.truth(), PLAIN.truth(), atol=0.01)

    # with missing scores: over each system's observed items
    mask = np.random.default_rng(1).random(SCORES.shape) > 0.3
    partial = ScoreMatrix(WEIGHTED.systems, WEIGHTED.frame, np.where(mask, SCORES, 0), mask)
    by_hand = [(WEIGHTS[m] * SCORES[i, m]).sum() / WEIGHTS[m].sum() for i, m in enumerate(mask)]
    assert np.allclose(partial.truth(), by_hand)
    # a subset of items keeps the weights
    some = WEIGHTED.subset(item_ids=IDS[190:290])
    assert np.allclose(some.frame.weights, WEIGHTS[190:290] / WEIGHTS[190:290].mean())


def test_srs_mean_estimates_the_weighted_score() -> None:
    method = Method("srs", (SRS(),), SRSMean(interval="t"))
    plan = method.plan(WEIGHTED.frame, 60, rng=np.random.default_rng(0))
    y = WEIGHTED.values(plan.item_ids)
    w = WEIGHTS[WEIGHTED.frame.positions(plan.item_ids)]
    z = y * w
    results = plan.estimate_many(y)
    assert np.allclose(results.estimate, z.mean(axis=1))  # the sample mean of w * y
    se = np.sqrt((1 - 60 / 300) * z.var(axis=1, ddof=1) / 60)
    half = stats.t.ppf(0.975, 59) * se
    assert np.allclose(results.se, se)
    assert np.allclose(results.upper, np.minimum(z.mean(axis=1) + half, 1.0))
    assert results.details["item_weights"] is True
    # every item: the truth, exactly
    everything = method.plan(WEIGHTED.frame, 300, rng=np.random.default_rng(0))
    assert np.allclose(
        everything.estimate_many(WEIGHTED.values(everything.item_ids)).estimate, WEIGHTED.truth()
    )
    # the same call on a frame without weights says so
    plain = method.plan(PLAIN.frame, 60, rng=np.random.default_rng(0))
    assert plain.estimate_many(PLAIN.values(plain.item_ids)).details["item_weights"] is False

    # take-all items count with their weighted scores; the sample stands for the rest
    fixed = IDS[280:]  # the whole small sub-task
    mixed = Method("mixed", (FixedIds(fixed), SRS()), SRSMean()).plan(
        WEIGHTED.frame, [None, 40], rng=np.random.default_rng(2)
    )
    y = WEIGHTED.values(mixed.item_ids)
    w = WEIGHTS[WEIGHTED.frame.positions(mixed.item_ids)]
    by_hand = ((y * w)[:, :20].sum(axis=1) + 280 * (y * w)[:, 20:].mean(axis=1)) / 300
    assert np.allclose(mixed.estimate_many(y).estimate, by_hand)


@pytest.mark.sim
def test_srs_mean_with_weights_is_unbiased_but_its_t_interval_under_covers() -> None:
    """A random sample estimates a weighted score without bias, and as accurately as theory says.

    The t interval is another matter. The smallest sub-task has 20 of the 300 items and each
    carries weight 5, so a sample of 100 holds about 7 of them and the weighted scores are
    strongly skewed. Coverage of the 95% interval was 87.6% at n = 50, 91.3% at n = 100 and
    93.4% at n = 200, against 95% for the same data without weights. A design that samples each
    sub-task separately is the remedy; it is not implemented yet.
    """
    targets = WEIGHTED.subset(systems=WEIGHTED.systems[40:])
    method = Method("srs", (SRS(),), SRSMean())
    out = replay(method, targets, [100], replications=2000, seed=1)
    (row,) = summarise(out)
    assert np.allclose(out.truth, targets.truth()) and not out.binary
    assert abs(row.bias) < 3 * row.bias_se
    assert 0.92 < row.efficiency < 1.08  # the theory for a random sample of the weighted scores
    assert 0.89 < row.coverage < 0.935

    plain = PLAIN.subset(systems=PLAIN.systems[40:])
    (unweighted,) = summarise(replay(method, plain, [100], replications=2000, seed=1))
    assert 0.94 < unweighted.coverage < 0.96
    assert row.rmse > 1.3 * unweighted.rmse  # weights make the scores more variable


def test_methods_that_do_not_support_weights_are_refused() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ItemWeightsError, match="Mean of method 'plain'"):
        Method("plain", (SRS(),), Mean()).plan(WEIGHTED.frame, 30, rng=rng)
    with pytest.raises(ItemWeightsError, match="BestRand"):
        Method("b", (BestRand(),), SRSMean(assume_srs=True)).plan(
            WEIGHTED.frame, 30, history=WEIGHTED, rng=rng
        )
    for interval in ("exact", "wilson"):
        with pytest.raises(ScoreTypeError, match="not binary"):
            Method("e", (SRS(),), SRSMean(interval=interval)).plan(WEIGHTED.frame, 30, rng=rng)  # type: ignore[arg-type]
    # without weights nothing changes
    assert Method("plain", (SRS(),), Mean()).plan(PLAIN.frame, 30, rng=rng).selection.n == 30


def test_item_weights_from_a_study_config(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path / "cache")
    cache.add_block("quiz", {"harness": "sim"}, [BlockRow(s) for s in PLAIN.systems], IDS, SCORES)
    weighted = load_scores(
        cache, "quiz", {"harness": "sim"}, item_weights={"kind": "balance", "groups": "id_prefix"}
    )
    assert np.allclose(weighted.frame.weights, WEIGHTS) and np.allclose(
        weighted.truth(), WEIGHTED.truth()
    )
    assert load_scores(cache, "quiz", {"harness": "sim"}).frame.weights is None
    cache.close()

    def study(**task: object) -> list:
        return run_study(
            StudyConfig.model_validate(
                {
                    "cache_dir": str(tmp_path / "cache"),
                    "tasks": [{"task": "quiz", **task}],
                    "split": {"targets": 0.25, "seed": 1},
                    "budgets": [40],
                    "replications": 30,
                    "methods": [
                        {
                            "name": "srs-t",
                            "selectors": [{"kind": "srs"}],
                            "estimator": {"kind": "srs_mean", "interval": "t"},
                        },
                        {
                            "name": "srs-exact",
                            "selectors": [{"kind": "srs"}],
                            "estimator": {"kind": "srs_mean", "interval": "exact"},
                        },
                        {
                            "name": "bestrand",
                            "selectors": [{"kind": "bestrand"}],
                            "estimator": {"kind": "srs_mean", "interval": "t", "assume_srs": True},
                        },
                    ],
                    "save_replications": str(tmp_path / "replays"),
                }
            )
        )

    (plain,) = study()
    (balanced,) = study(item_weights={"kind": "balance", "groups": "id_prefix"})
    assert [row.method for row in plain.summaries] == ["srs-t", "srs-exact", "bestrand"]
    # with weights: the methods that cannot estimate a weighted score are left out, with the reason
    assert [row.method for row in balanced.summaries] == ["srs-t"]
    assert (
        "not binary" in balanced.skipped["srs-exact"] and "BestRand" in balanced.skipped["bestrand"]
    )
    assert balanced.target_scores != plain.target_scores  # another target, so another truth
    # the saved replay of the unweighted study was not reused for the weighted one
    assert balanced.summaries[0].srs_rmse != plain.summaries[0].srs_rmse
