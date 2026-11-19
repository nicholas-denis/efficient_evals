"""Simple random sampling: the selector, the interval formulas, and the estimator."""

import numpy as np
import pytest
from scipy import stats

from efficient_evals import Method, build_method
from efficient_evals.data import ItemFrame, simulate_irt
from efficient_evals.estimate import Mean, Result, Results, ScoreTypeError, SRSMean
from efficient_evals.estimate.base import estimate_many
from efficient_evals.estimate.intervals import (
    TIE_TOLERANCE,
    clopper_pearson,
    hypergeometric_bounds,
    wilson,
)
from efficient_evals.select import SRS, Custom, FixedIds, Part, Selection

FRAME = ItemFrame.of(f"i{j:03d}" for j in range(100))


def srs_plan(n, estimator=None, seed=0, frame=FRAME):
    method = Method("srs", (SRS(),), estimator or SRSMean())
    return method.plan(frame, n, rng=np.random.default_rng(seed))


# ---------------------------------------------------------------- selector


def test_srs_part_has_the_right_shape_and_probabilities() -> None:
    part = SRS().select(FRAME, 20, history=None, rng=np.random.default_rng(0))
    assert part.n == 20 and len(set(part.item_ids)) == 20
    assert part.kind == "probability" and part.design == "srs" and part.pool_size == 100
    assert np.allclose(part.pi, 0.2)
    assert all(i in FRAME for i in part.item_ids)
    assert Selection((part,), FRAME.N).covered


def test_srs_is_seeded() -> None:
    def draw(seed):
        return SRS().select(FRAME, 20, history=None, rng=np.random.default_rng(seed)).item_ids

    assert draw(1) == draw(1) and draw(1) != draw(2)


def test_srs_respects_exclude_and_adjusts_probabilities() -> None:
    taken = frozenset(FRAME.item_ids[:40])
    part = SRS().select(FRAME, 15, history=None, rng=np.random.default_rng(0), exclude=taken)
    assert not set(part.item_ids) & taken
    assert part.pool_size == 60 and np.allclose(part.pi, 15 / 60)


def test_srs_census_and_bad_sizes() -> None:
    rng = np.random.default_rng(0)
    everything = SRS().select(FRAME, 100, history=None, rng=rng)
    assert set(everything.item_ids) == set(FRAME.item_ids) and np.all(everything.pi == 1.0)
    for bad in (0, 101):
        with pytest.raises(ValueError, match="cannot draw"):
            SRS().select(FRAME, bad, history=None, rng=rng)
    with pytest.raises(ValueError, match="needs the number"):
        SRS().select(FRAME, None, history=None, rng=rng)
    with pytest.raises(ValueError, match="cannot draw 70"):
        SRS().select(FRAME, 70, history=None, rng=rng, exclude=frozenset(FRAME.item_ids[:40]))


def test_srs_gives_every_item_the_same_chance() -> None:
    """Over many draws each item is chosen about n/N of the time."""
    frame = ItemFrame.of(f"i{j}" for j in range(50))
    rng = np.random.default_rng(11)
    draws, n = 4000, 10
    counts = np.zeros(50)
    for _ in range(draws):
        counts[frame.positions(SRS().select(frame, n, history=None, rng=rng).item_ids)] += 1
    expected, sd = draws * n / 50, np.sqrt(draws * 0.2 * 0.8)
    assert np.abs(counts - expected).max() < 5 * sd
    assert counts.sum() == draws * n


# ---------------------------------------------------------------- interval formulas


@pytest.mark.parametrize(("pool", "n"), [(30, 10), (25, 24), (40, 1), (12, 12)])
def test_hypergeometric_bounds_match_the_definition(pool: int, n: int) -> None:
    lower, upper = hypergeometric_bounds(pool, n, 0.95)
    threshold = 0.025 * (1 - TIE_TOLERANCE)  # an exact tie with alpha/2 counts as inside
    for x in range(n + 1):
        candidates = np.arange(x, pool - n + x + 1)
        at_least_x = stats.hypergeom.sf(x - 1, pool, candidates, n)
        at_most_x = stats.hypergeom.cdf(x, pool, candidates, n)
        assert lower[x] == candidates[at_least_x > threshold].min()
        assert upper[x] == candidates[at_most_x > threshold].max()


@pytest.mark.parametrize(
    ("pool", "n", "level"), [(30, 10, 0.95), (1000, 50, 0.95), (500, 200, 0.9)]
)
def test_hypergeometric_interval_covers_every_possible_truth(
    pool: int, n: int, level: float
) -> None:
    """Exact check, no simulation: for each true K, add up the chance of the samples that cover it."""
    lower, upper = hypergeometric_bounds(pool, n, level)
    x = np.arange(n + 1)
    worst = 1.0
    for k in range(pool + 1):
        chance = stats.hypergeom.pmf(x, pool, k, n)
        worst = min(worst, float(chance[(lower <= k) & (k <= upper)].sum()))
    assert worst >= level - 1e-9
    assert worst < level + 0.04  # conservative, but not wastefully so


def test_hypergeometric_bounds_shape_and_edges() -> None:
    lower, upper = hypergeometric_bounds(200, 20, 0.95)
    x = np.arange(21)
    assert lower[0] == 0 and upper[20] == 200
    assert np.all(lower <= upper) and np.all(np.diff(lower) >= 0) and np.all(np.diff(upper) >= 0)
    assert np.all(lower >= x) and np.all(upper <= 200 - 20 + x)
    census_low, census_high = hypergeometric_bounds(15, 15, 0.95)
    assert np.array_equal(census_low, np.arange(16)) and np.array_equal(census_high, np.arange(16))
    wide_low, wide_high = hypergeometric_bounds(200, 20, 0.99)
    assert np.all(wide_low <= lower) and np.all(wide_high >= upper)
    with pytest.raises(ValueError):
        hypergeometric_bounds(10, 11, 0.95)
    with pytest.raises(ValueError):
        hypergeometric_bounds(10, 5, 1.0)


def test_clopper_pearson_known_values_and_large_pool_limit() -> None:
    low, high = clopper_pearson([0, 10, 5], 10, 0.95)
    assert low[0] == 0.0 and high[0] == pytest.approx(1 - 0.025**0.1)
    assert high[1] == 1.0 and low[1] == pytest.approx(0.025**0.1)
    assert low[2] == pytest.approx(0.187086, abs=1e-5) and high[2] == pytest.approx(
        0.812914, abs=1e-5
    )
    # a huge pool makes sampling without replacement the same as with replacement
    k_low, k_high = hypergeometric_bounds(1_000_000, 20, 0.95)
    cp_low, cp_high = clopper_pearson(np.arange(21), 20, 0.95)
    assert np.abs(k_low / 1e6 - cp_low).max() < 1e-4 and np.abs(k_high / 1e6 - cp_high).max() < 1e-4


def test_wilson_known_value_and_finite_pool() -> None:
    low, high = wilson([50], 100, 0.95)
    assert low[0] == pytest.approx(0.40383, abs=1e-4) and high[0] == pytest.approx(
        0.59617, abs=1e-4
    )
    f_low, f_high = wilson([50], 100, 0.95, pool=200)
    assert f_high[0] - f_low[0] < high[0] - low[0]
    # the finite-pool version is Wilson with an effective sample size
    n_eff = 100 * 199 / 100
    z = stats.norm.ppf(0.975)
    centre = (0.5 + z**2 / (2 * n_eff)) / (1 + z**2 / n_eff)
    half = z / (1 + z**2 / n_eff) * np.sqrt(0.25 / n_eff + z**2 / (4 * n_eff**2))
    assert f_low[0] == pytest.approx(centre - half) and f_high[0] == pytest.approx(centre + half)
    c_low, c_high = wilson([30], 100, 0.95, pool=100)
    assert c_low[0] == c_high[0] == 0.3
    edge_low, edge_high = wilson([0, 100], 100, 0.95)
    assert edge_low[0] == 0.0 and edge_high[0] > 0 and edge_high[1] == 1.0 and edge_low[1] < 1


# ---------------------------------------------------------------- estimator: which selections


def test_srs_mean_supports_only_what_it_is_valid_for() -> None:
    rng = np.random.default_rng(0)
    est = SRSMean()
    srs = SRS().select(FRAME, 10, history=None, rng=rng)
    fixed = Part.take_all(FRAME.item_ids[:20], design="anchors", pool_size=100)
    rest = SRS().select(FRAME, 10, history=None, rng=rng, exclude=frozenset(fixed.item_ids))

    assert est.supports(Selection((srs,), 100))
    assert est.supports(Selection((fixed, rest), 100))
    assert not est.supports(Selection((fixed,), 100))  # no random part
    late = Part.take_all(fixed.item_ids, design="anchors", pool_size=90)
    assert not est.supports(Selection((rest, late), 100))  # the sample must come last
    other = Part.probability(srs.item_ids, 0.1, design="bernoulli", pool_size=100)
    assert not est.supports(Selection((other,), 100))  # equal chances, but not an SRS
    part_pool = Part.probability(rest.item_ids, 10 / 50, design="srs", pool_size=50)
    assert not est.supports(Selection((fixed, part_pool), 100))  # pool misses 30 items
    wrong_pi = Part.probability(srs.item_ids, 0.5, design="srs", pool_size=100)
    assert not est.supports(Selection((wrong_pi,), 100))

    with pytest.raises(ValueError, match="cannot handle"):
        Method("m", (FixedIds(FRAME.item_ids[:5]),), SRSMean()).plan(FRAME)
    with pytest.raises(ValueError, match="unknown interval"):
        SRSMean(interval="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 2"):
        srs_plan(1, SRSMean(interval="t"))
    assert srs_plan(1, SRSMean(interval="exact")).estimate([1.0]).se is None


# ---------------------------------------------------------------- estimator: the numbers


def test_t_interval_matches_the_textbook_formula() -> None:
    y = np.array([1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=float)
    result = srs_plan(10).estimate(y)
    se = np.sqrt((1 - 10 / 100) * y.var(ddof=1) / 10)
    half = stats.t.ppf(0.975, 9) * se
    assert isinstance(result, Result) and result.method == "srs"
    assert result.estimate == pytest.approx(0.6) and result.se == pytest.approx(se)
    assert result.interval == pytest.approx((0.6 - half, 0.6 + half))
    assert result.interval_kind == "design" and result.level == 0.95
    assert (result.n, result.N) == (10, 100)
    assert result.details["interval"] == "t" and result.details["fpc"] is True

    no_fpc = srs_plan(10, SRSMean(fpc=False)).estimate(y)
    assert no_fpc.se == pytest.approx(np.sqrt(y.var(ddof=1) / 10)) and no_fpc.se > result.se
    narrow = srs_plan(10).estimate(y, level=0.8)
    assert narrow.interval[1] - narrow.interval[0] < 2 * half and narrow.level == 0.8


def test_t_interval_handles_graded_scores_and_stays_in_range() -> None:
    graded = np.linspace(0.05, 0.95, 10)
    result = srs_plan(10).estimate(graded)
    assert (
        result.estimate == pytest.approx(0.5)
        and 0 < result.interval[0] < 0.5 < result.interval[1] < 1
    )
    near_one = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0.9])
    assert srs_plan(10).estimate(near_one).interval[1] <= 1.0
    all_right = srs_plan(10).estimate(np.ones(10))
    assert all_right.interval == (1.0, 1.0)  # no variation in the sample: a zero-width interval


def test_exact_and_wilson_intervals() -> None:
    y = np.array([1, 0, 1, 1, 0, 1, 1, 1, 0, 1], dtype=float)
    exact = srs_plan(10, SRSMean(interval="exact")).estimate(y)
    low, high = hypergeometric_bounds(100, 10, 0.95)
    assert exact.interval == (low[7] / 100, high[7] / 100)
    assert exact.interval[0] < 0.7 < exact.interval[1] and exact.interval_kind == "design"

    binomial = srs_plan(10, SRSMean(interval="exact", fpc=False)).estimate(y)
    cp_low, cp_high = clopper_pearson([7], 10, 0.95)
    assert binomial.interval == pytest.approx((cp_low[0], cp_high[0]))
    assert binomial.interval[1] - binomial.interval[0] > exact.interval[1] - exact.interval[0]

    w = srs_plan(10, SRSMean(interval="wilson")).estimate(y)
    w_low, w_high = wilson([7], 10, 0.95, pool=100)
    assert w.interval == pytest.approx((w_low[0], w_high[0]))

    # the exact interval is informative even when the sample shows no variation
    all_right = srs_plan(10, SRSMean(interval="exact")).estimate(np.ones(10))
    assert all_right.interval[0] < 1.0 and all_right.interval[1] == 1.0

    for kind in ("exact", "wilson"):
        with pytest.raises(ScoreTypeError, match="needs binary scores"):
            srs_plan(10, SRSMean(interval=kind)).estimate(np.linspace(0.05, 0.95, 10))


@pytest.mark.parametrize("interval", ["t", "exact", "wilson"])
def test_sampling_every_item_gives_the_truth_with_no_uncertainty(interval: str) -> None:
    sim = simulate_irt(3, 100, seed=2)
    plan = srs_plan(100, SRSMean(interval=interval), frame=sim.matrix.frame)
    for s, truth in zip(sim.matrix.systems, sim.matrix.truth(), strict=True):
        result = plan.estimate(sim.matrix.values(plan.item_ids, [s])[0])
        assert result.estimate == pytest.approx(truth)
        assert result.interval == pytest.approx((truth, truth)) and result.se == pytest.approx(0.0)


def test_bad_scores_are_rejected() -> None:
    plan = srs_plan(10)
    with pytest.raises(ValueError, match="expected 10 scores"):
        plan.estimate(np.ones(9))
    with pytest.raises(ValueError, match="no score"):
        plan.estimate(np.array([np.nan] + [1.0] * 9))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        plan.estimate(np.array([1.5] + [1.0] * 9))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        plan.estimate(np.array([-0.001] + [1.0] * 9))
    # rounding noise just outside the range is accepted (it occurs in real data)
    noisy = plan.estimate(np.array([1.0000000000000004, -1e-12] + [0.5] * 8))
    assert noisy.estimate == pytest.approx(0.5)
    with pytest.raises(ValueError, match="per system"):
        plan.estimate_many(np.ones((3, 9)))


def test_estimate_many_agrees_with_one_at_a_time() -> None:
    sim = simulate_irt(8, 100, seed=4)
    for interval in ("t", "exact", "wilson"):
        plan = srs_plan(30, SRSMean(interval=interval), frame=sim.matrix.frame)
        scores = sim.matrix.values(plan.item_ids)
        many = plan.estimate_many(scores)
        assert isinstance(many, Results) and len(many) == 8
        for i in range(8):
            one = plan.estimate(scores[i])
            assert many.result(i) == one
            assert one.interval[0] <= one.estimate <= one.interval[1]


def test_results_stack_and_fallback_loop() -> None:
    plan = srs_plan(10)
    scores = np.random.default_rng(0).integers(0, 2, size=(4, 10)).astype(float)
    singles = [plan.estimate(row) for row in scores]
    stacked = Results.stack(singles)
    assert np.allclose(stacked.estimate, scores.mean(axis=1)) and stacked.result(2) == singles[2]

    class OneAtATime:  # an estimator without estimate_many
        def estimate(self, y, *, level=0.95, method=""):  # type: ignore[no-untyped-def]
            return plan.estimate(y, level=level)

    looped = estimate_many(OneAtATime(), scores)
    assert np.array_equal(looped.estimate, stacked.estimate) and np.array_equal(
        looped.lower, stacked.lower
    )

    point = Method("p", (SRS(),), Mean()).plan(FRAME, 10, rng=np.random.default_rng(0))
    assert point.estimate_many(scores).lower is None
    with pytest.raises(ValueError, match="with and without"):
        Results.stack([singles[0], point.estimate(scores[0])])
    with pytest.raises(ValueError, match="agree"):
        Results(estimate=np.zeros(2), n=1, N=2, method="m", lower=np.zeros(2), upper=np.ones(2))
    with pytest.raises(ValueError, match=r"\[system, item\]"):
        estimate_many(plan.fitted, np.ones(10))


def test_each_system_gets_its_own_estimate_and_interval() -> None:
    """Several systems on the same sample: every row is handled alone, nothing is pooled."""
    sim = simulate_irt(6, 100, seed=9)
    for interval in ("t", "z", "exact", "wilson"):
        plan = srs_plan(40, SRSMean(interval=interval), frame=sim.matrix.frame)
        scores = sim.matrix.values(plan.item_ids)  # [6 systems, 40 items]
        together = plan.estimate_many(scores)
        assert together.estimate.shape == together.lower.shape == together.upper.shape == (6,)
        assert np.allclose(together.estimate, scores.mean(axis=1))  # each system's own sample mean

        # a system's result does not change when the other systems' scores change, are
        # reordered, or are absent
        changed = scores.copy()
        changed[1:] = 1 - changed[1:]
        assert plan.estimate_many(changed).result(0) == together.result(0)
        assert plan.estimate_many(scores[::-1]).result(5) == together.result(0)
        assert plan.estimate_many(scores[:1]).result(0) == together.result(0)
        assert plan.estimate(scores[0]) == together.result(0)

    # systems with different scores get different intervals from the same sample
    plan = srs_plan(40, frame=sim.matrix.frame)
    out = plan.estimate_many(sim.matrix.values(plan.item_ids))
    assert len(set(np.round(out.estimate, 6))) > 1 and len(set(np.round(out.se, 6))) > 1


def test_z_interval_uses_the_normal_quantile() -> None:
    y = np.array([1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=float)
    z = srs_plan(10, SRSMean(interval="z")).estimate(y)
    t = srs_plan(10).estimate(y)
    se = np.sqrt((1 - 10 / 100) * y.var(ddof=1) / 10)
    half = stats.norm.ppf(0.975) * se
    assert z.estimate == t.estimate and z.se == pytest.approx(se) == t.se
    assert z.interval == pytest.approx((0.6 - half, 0.6 + half))
    assert z.interval[1] - z.interval[0] < t.interval[1] - t.interval[0]
    assert z.details["interval"] == "z" and z.interval_kind == "design"
    graded = srs_plan(10, SRSMean(interval="z")).estimate(np.linspace(0.05, 0.95, 10))
    assert 0 < graded.interval[0] < 0.5 < graded.interval[1] < 1
    with pytest.raises(ValueError, match="at least 2"):
        srs_plan(1, SRSMean(interval="z"))
    # the two agree for large samples
    big = ItemFrame.of(f"i{j}" for j in range(20_000))
    scores = (np.random.default_rng(0).random(5000) < 0.4).astype(float)
    wide = srs_plan(5000, frame=big).estimate(scores)
    narrow = srs_plan(5000, SRSMean(interval="z"), frame=big).estimate(scores)
    assert narrow.interval == pytest.approx(wide.interval, abs=1e-5)


# ---------------------------------------------------------------- take-all items plus a sample


def test_take_all_items_count_exactly_and_the_sample_covers_the_rest() -> None:
    rng = np.random.default_rng(5)
    scores = (rng.random(100) < 0.6).astype(float)
    truth = scores.mean()
    fixed_ids = FRAME.item_ids[:20]
    method = Method("mixed", (FixedIds(fixed_ids), SRS()), SRSMean())
    plan = method.plan(FRAME, [None, 16], rng=np.random.default_rng(1))
    sel = plan.selection
    assert sel.covered and sel.parts[1].pool_size == 80 and np.allclose(sel.parts[1].pi, 16 / 80)

    y = scores[FRAME.positions(plan.item_ids)]
    result = plan.estimate(y)
    sample = y[20:]
    assert result.estimate == pytest.approx((y[:20].sum() + 80 * sample.mean()) / 100)
    se = 0.8 * np.sqrt((1 - 16 / 80) * sample.var(ddof=1) / 16)
    assert result.se == pytest.approx(se)
    half = stats.t.ppf(0.975, 15) * se
    assert result.interval == pytest.approx((result.estimate - half, result.estimate + half))
    assert result.details["take_all"] == 20 and result.details["pool"] == 80

    # unbiased over repeated samples, and its standard error is honest
    errors, ses = [], []
    for seed in range(3000):
        p = method.plan(FRAME, [None, 16], rng=np.random.default_rng(seed))
        r = p.estimate(scores[FRAME.positions(p.item_ids)])
        errors.append(r.estimate - truth)
        ses.append(r.se)
    errors = np.array(errors)
    assert abs(errors.mean()) < 3 * errors.std(ddof=1) / np.sqrt(len(errors))
    rest = scores[20:]
    theory = 0.8 * np.sqrt((1 - 16 / 80) * rest.var(ddof=1) / 16)
    assert errors.std(ddof=1) == pytest.approx(theory, rel=0.05)
    assert np.sqrt(np.mean(np.square(ses))) == pytest.approx(theory, rel=0.05)


def test_take_all_items_remove_their_share_of_the_uncertainty() -> None:
    """If everything that varies is taken with certainty, the estimate is exact."""
    scores = np.ones(100)
    scores[:20] = [0, 1] * 10
    method = Method("mixed", (FixedIds(FRAME.item_ids[:20]), SRS()), SRSMean(interval="exact"))
    plan = method.plan(FRAME, [None, 10], rng=np.random.default_rng(0))
    result = plan.estimate(scores[FRAME.positions(plan.item_ids)])
    assert result.estimate == pytest.approx(scores.mean()) and result.interval[1] == pytest.approx(
        0.9
    )
    assert result.interval[0] < 0.9  # the sample cannot rule out a few wrong answers in the rest


# ---------------------------------------------------------------- configuration


def test_srs_method_from_config() -> None:
    method = build_method(
        {
            "name": "srs-exact",
            "selectors": [{"kind": "srs"}],
            "estimator": {"kind": "srs_mean", "interval": "exact", "fpc": True},
        }
    )
    plan = method.plan(FRAME, 25, rng=np.random.default_rng(0))
    result = plan.estimate(np.ones(25))
    assert result.method == "srs-exact" and result.details["interval"] == "exact"
    custom = Custom(lambda f, n, h, r, e: f.item_ids[:n])
    assert not SRSMean().supports(Method("c", (custom,), Mean()).plan(FRAME, 5).selection)
