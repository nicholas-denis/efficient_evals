"""Replay: simulated evaluations on systems with known truth, and the accuracy summary."""

import math

import numpy as np
import pytest
from scipy import stats

from efficient_evals import Method
from efficient_evals.data import ItemFrame, ScoreMatrix, SystemKey, simulate_irt
from efficient_evals.estimate import Mean, SRSMean
from efficient_evals.evaluate import ReplayResult, format_summary, replay, summarise
from efficient_evals.select import SRS, Custom, FixedIds

SIM = simulate_irt(60, 400, seed=3).matrix
SRS_T = Method("srs-t", (SRS(),), SRSMean())
SRS_EXACT = Method("srs-exact", (SRS(),), SRSMean(interval="exact"))


def bernoulli_matrix(rates: np.ndarray, n_items: int, seed: int) -> ScoreMatrix:
    """Systems with given success rates, independent across items."""
    rng = np.random.default_rng(seed)
    scores = (rng.random((len(rates), n_items)) < rates[:, None]).astype(np.uint8)
    systems = tuple(SystemKey("sim", f"s{i:03d}") for i in range(len(rates)))
    return ScoreMatrix(systems, ItemFrame.of(f"i{j}" for j in range(n_items)), scores)


# ---------------------------------------------------------------- mechanics


def test_replay_shapes_and_contents() -> None:
    out = replay(SRS_T, SIM, [20, 50], replications=30, seed=1)
    assert isinstance(out, ReplayResult)
    assert out.error.shape == out.covered.shape == out.width.shape == (2, 30, 60)
    assert out.method == "srs-t" and out.budgets == (20, 50) and out.N == 400
    assert out.targets == SIM.systems and out.replications == 30
    assert np.allclose(out.truth, SIM.scores.mean(axis=1))
    assert np.allclose(out.item_variance, SIM.scores.var(axis=1, ddof=1))
    assert out.interval_kind == "design" and out.level == 0.95 and out.seconds > 0
    assert np.abs(out.error).max() < 0.5 and (out.width >= 0).all()


def test_replay_is_reproducible_and_cells_are_independent_of_the_request() -> None:
    a = replay(SRS_T, SIM, [20, 50], replications=12, seed=7)
    b = replay(SRS_T, SIM, [20, 50], replications=12, seed=7)
    assert np.array_equal(a.error, b.error) and np.array_equal(a.covered, b.covered)
    assert not np.array_equal(a.error, replay(SRS_T, SIM, [20, 50], replications=12, seed=8).error)
    # fewer replications, or other budgets alongside, do not change a given cell
    assert np.array_equal(
        replay(SRS_T, SIM, [20, 50], replications=5, seed=7).error, a.error[:, :5]
    )
    assert np.array_equal(replay(SRS_T, SIM, [50], replications=12, seed=7).error[0], a.error[1])


def test_replay_reproduces_a_plan_made_by_hand() -> None:
    out = replay(SRS_EXACT, SIM, [40], replications=3, seed=5)
    plan = SRS_EXACT.plan(SIM.frame, 40, rng=np.random.default_rng([5, 40, 2]))
    for t in (0, 17, 59):
        result = plan.estimate(SIM.values(plan.item_ids, [SIM.systems[t]])[0])
        truth = SIM.truth()[t]
        assert out.error[0, 2, t] == pytest.approx(result.estimate - truth, abs=1e-6)
        assert out.covered[0, 2, t] == (result.interval[0] <= truth <= result.interval[1])
        assert out.width[0, 2, t] == pytest.approx(
            result.interval[1] - result.interval[0], abs=1e-6
        )


def test_replay_of_a_point_estimate_method_has_no_coverage() -> None:
    out = replay(Method("srs-plain", (SRS(),), Mean()), SIM, [30], replications=20)
    assert out.covered is None and out.width is None and out.interval_kind == "none"
    row = summarise(out)[0]
    assert row.coverage is None and row.width is None and row.rmse > 0
    assert "srs-plain" in format_summary([row])


def test_replay_works_without_estimate_many() -> None:
    class SlowMean:
        def supports(self, selection):  # type: ignore[no-untyped-def]
            return True

        def fit(self, selection, frame, *, history):  # type: ignore[no-untyped-def]
            fitted = Mean().fit(selection, frame, history=history)

            class OneAtATime:
                def estimate(self, y, *, level=0.95, method=""):  # type: ignore[no-untyped-def]
                    return fitted.estimate(y, level=level, method=method)

            return OneAtATime()

    slow = replay(Method("slow", (SRS(),), SlowMean()), SIM, [30], replications=4, seed=2)
    fast = replay(Method("fast", (SRS(),), Mean()), SIM, [30], replications=4, seed=2)
    assert np.array_equal(slow.error, fast.error)


def test_replay_passes_history_and_rejects_bad_input() -> None:
    seen = []

    def first_items(frame, n, history, rng, exclude):  # type: ignore[no-untyped-def]
        seen.append(history.n_systems)
        return frame.item_ids[:n]

    needs = Method("first", (Custom(first_items, needs_history=True),), Mean())
    history = SIM.subset(systems=SIM.systems[:40])
    targets = SIM.subset(systems=SIM.systems[40:])
    out = replay(needs, targets, [25], history=history, replications=2)
    assert seen == [40, 40] and out.error.shape == (1, 2, 20)
    assert np.array_equal(out.error[0, 0], out.error[0, 1])  # a deterministic selector
    with pytest.raises(ValueError, match="needs the results of past systems"):
        replay(needs, targets, [25], replications=2)

    mask = np.ones(SIM.scores.shape, dtype=bool)
    mask[0, 0] = False
    with pytest.raises(ValueError, match="every item"):
        replay(SRS_T, ScoreMatrix(SIM.systems, SIM.frame, SIM.scores, mask), [20])
    with pytest.raises(ValueError, match="at least one"):
        replay(SRS_T, SIM, [])
    with pytest.raises(ValueError, match="cannot draw"):
        replay(SRS_T, SIM, [401], replications=1)


def test_replay_with_a_fixed_subset_has_the_same_error_every_time() -> None:
    ids = SIM.frame.item_ids[:50]
    method = Method("fixed", (FixedIds(ids),), Mean())
    out = replay(method, SIM, [50], replications=3)
    expected = SIM.scores[:, :50].mean(axis=1) - SIM.truth()
    assert np.allclose(out.error[0], expected[None, :], atol=1e-6)
    row = summarise(out)[0]
    assert row.bias_se == pytest.approx(0.0, abs=1e-9)  # no randomness: no Monte Carlo error


# ---------------------------------------------------------------- summary arithmetic


def test_summarise_matches_hand_computation() -> None:
    error = np.array([[[0.1, -0.1, 0.3], [0.0, 0.2, -0.2]]], dtype=np.float32)  # 2 reps, 3 targets
    covered = np.array([[[True, True, False], [True, False, True]]])
    width = np.full((1, 2, 3), 0.4, dtype=np.float32)
    variance = np.array([0.25, 0.21, 0.09])
    out = ReplayResult(
        method="m",
        budgets=(10,),
        targets=tuple(SystemKey("p", f"s{i}") for i in range(3)),
        N=100,
        truth=np.array([0.5, 0.7, 0.9]),
        item_variance=variance,
        error=error,
        se=None,
        covered=covered,
        width=width,
        interval_kind="design",
        level=0.95,
        seed=0,
        seconds=0.0,
    )
    (row,) = summarise(out)
    per_rep_bias = np.array([0.1, 0.0])
    assert row.bias == pytest.approx(0.05, abs=1e-6)
    assert row.bias_se == pytest.approx(per_rep_bias.std(ddof=1) / math.sqrt(2), abs=1e-6)
    assert row.mae == pytest.approx(0.15, abs=1e-6)
    per_rep_mae = [(0.1 + 0.1 + 0.3) / 3, (0.0 + 0.2 + 0.2) / 3]
    assert row.mae_p95 == pytest.approx(np.percentile(per_rep_mae, 95), abs=1e-6)
    mse = (0.01 + 0.01 + 0.09 + 0.0 + 0.04 + 0.04) / 6
    assert row.rmse == pytest.approx(math.sqrt(mse), abs=1e-6)
    srs_var = ((1 - 10 / 100) * variance / 10).mean()
    assert row.srs_rmse == pytest.approx(math.sqrt(srs_var))
    assert row.efficiency == pytest.approx(srs_var / mse, rel=1e-5)
    assert row.coverage == pytest.approx(4 / 6) and row.width == pytest.approx(0.4)
    # ranking: estimates are truth + error; Kendall's tau per replication, then the mean
    truth = np.array([0.5, 0.7, 0.9])
    taus = [stats.kendalltau(truth, truth + e).statistic for e in error[0].astype(float)]
    assert row.tau == pytest.approx(np.mean(taus)) and -1 <= row.tau <= 1
    assert row.tau_se == pytest.approx(np.std(taus, ddof=1) / math.sqrt(2))
    assert row.coverage_p05 == pytest.approx(np.percentile([1.0, 0.5, 0.5], 5))
    assert (row.n, row.targets, row.replications) == (10, 3, 2)
    assert len(format_summary([row]).splitlines()) == 2


# ---------------------------------------------------------------- statistics of SRS


def test_tail_error_reflects_unlucky_replications() -> None:
    """mae_p95 is the error across targets in a bad draw: above the mean, below the worst."""
    out = replay(SRS_T, SIM, [30], replications=200, seed=4)
    (row,) = summarise(out)
    per_rep = np.abs(out.error[0].astype(np.float64)).mean(axis=1)
    assert row.mae < row.mae_p95 < per_rep.max()
    assert row.mae_p95 == pytest.approx(np.percentile(per_rep, 95))
    assert "MAE p95" in format_summary([row])


def test_rank_agreement_improves_with_the_budget_and_handles_ties() -> None:
    rows = summarise(replay(SRS_T, SIM, [10, 100, 400], replications=60, seed=5))
    assert 0 < rows[0].tau < rows[1].tau < rows[2].tau
    assert rows[2].tau == pytest.approx(1.0) and rows[2].tau_se == pytest.approx(0.0, abs=1e-12)
    assert "tau" in format_summary(rows)
    # every system gets the same estimate: no ranking, counted as 0
    flat = ScoreMatrix(SIM.systems, SIM.frame, np.ones_like(SIM.scores))
    constant = replay(Method("m", (SRS(),), Mean()), flat, [10], replications=3)
    assert summarise(constant)[0].tau == 0.0


def test_srs_is_unbiased_and_matches_the_theoretical_error() -> None:
    out = replay(SRS_T, SIM, [20, 50, 150], replications=600, seed=11)
    for row in summarise(out):
        assert abs(row.bias) < 3 * row.bias_se
        assert row.rmse == pytest.approx(row.srs_rmse, rel=0.03)
        assert 0.94 < row.efficiency < 1.06
        assert row.rmse_se < 0.02 * row.rmse and row.mae < row.rmse
    rmse = [row.rmse for row in summarise(out)]
    assert rmse[0] > rmse[1] > rmse[2]


def test_per_target_error_matches_the_finite_population_formula() -> None:
    """Var(sample mean) = (1 - n/N) S^2 / n for each system separately."""
    n = 80
    out = replay(SRS_T, SIM, [n], replications=1500, seed=13)
    observed = out.error[0].astype(np.float64).var(axis=0, ddof=1)
    theory = (1 - n / out.N) * out.item_variance / n
    assert np.allclose(observed, theory, rtol=0.2)
    assert observed.mean() == pytest.approx(theory.mean(), rel=0.03)


def test_srs_intervals_cover_as_often_as_they_claim() -> None:
    for method, lowest in ((SRS_T, 0.93), (SRS_EXACT, 0.95)):
        out = replay(method, SIM, [50, 150], replications=600, seed=17)
        for row in summarise(out):
            assert lowest - 3 * row.coverage_se < row.coverage < 0.985
            assert 0 < row.width < 0.35
    wide = summarise(replay(SRS_T, SIM, [50], replications=200, seed=1, level=0.99))[0]
    narrow = summarise(replay(SRS_T, SIM, [50], replications=200, seed=1, level=0.8))[0]
    assert wide.width > narrow.width and wide.coverage > narrow.coverage


def test_sampling_every_item_is_exact_in_replay() -> None:
    for method in (SRS_T, SRS_EXACT):
        out = replay(method, SIM, [400], replications=2)
        assert (
            np.abs(out.error).max() < 1e-6 and out.covered.all() and np.abs(out.width).max() < 1e-6
        )


def test_srs_on_graded_scores() -> None:
    rng = np.random.default_rng(0)
    scores = rng.beta(2, 3, size=(30, 500)).astype(np.float32)
    systems = tuple(SystemKey("sim", f"g{i}") for i in range(30))
    graded = ScoreMatrix(systems, ItemFrame.of(f"i{j}" for j in range(500)), scores)
    row = summarise(replay(SRS_T, graded, [60], replications=500, seed=3))[0]
    assert abs(row.bias) < 3 * row.bias_se and 0.93 < row.coverage < 0.97
    with pytest.raises(ValueError, match="needs binary scores"):
        replay(SRS_EXACT, graded, [60], replications=1)


@pytest.mark.sim
def test_coverage_for_systems_near_zero_and_one() -> None:
    """The exact interval keeps its promise for every system; the t interval does not."""
    rates = np.concatenate(
        [np.linspace(0.003, 0.05, 8), np.linspace(0.1, 0.9, 9), [0.97, 0.99, 0.997]]
    )
    matrix = bernoulli_matrix(rates, 3000, seed=21)
    reps = 4000
    tolerance = 4 * math.sqrt(0.05 * 0.95 / reps)

    exact = replay(SRS_EXACT, matrix, [50, 200], replications=reps, seed=1)
    per_target = exact.covered.mean(axis=1)  # [budget, target]
    assert per_target.min() >= 0.95 - tolerance

    wilson = replay(
        Method("w", (SRS(),), SRSMean(interval="wilson")),
        matrix,
        [50, 200],
        replications=reps,
        seed=1,
    )
    assert wilson.covered.mean() > 0.94 and wilson.covered.mean(axis=1).min() > 0.80
    assert wilson.width.mean() < exact.width.mean()

    t = replay(SRS_T, matrix, [50, 200], replications=reps, seed=1)
    t_cover = t.covered.mean(axis=1)
    extreme = (rates < 0.02) | (rates > 0.98)
    middle = (rates >= 0.2) & (rates <= 0.8)
    assert t_cover[0, extreme].max() < 0.80  # badly short at n = 50 for extreme systems
    assert t_cover[:, middle].min() > 0.92  # fine in the middle
    assert t_cover[0, np.isclose(rates, 0.1)].item() < 0.92  # short when n * rate is about 5
    assert t_cover[1, (rates >= 0.1) & (rates <= 0.9)].min() > 0.93  # fine there at n = 200
    assert t_cover[1, (rates > 0.015) & (rates < 0.04)].max() < 0.93  # n * rate near 5: short
    for out in (exact, wilson, t):
        for row in summarise(out):
            assert abs(row.bias) < 3.5 * row.bias_se
