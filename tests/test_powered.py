"""Estimators that combine a sample with predictions: difference, PPI, GREG, cross-fitted."""

from typing import Any

import numpy as np
import pytest
from scipy import stats

from efficient_evals import build_method
from efficient_evals.data import simulate_irt
from efficient_evals.estimate import PredictionPowered, SRSMean, resolve
from efficient_evals.estimate.powered import too_many_numbers
from efficient_evals.evaluate import replay, summarise
from efficient_evals.method import Plan
from efficient_evals.predict import DifficultyCurve, ItemMean, ScoreVectorRegression
from efficient_evals.predict.base import imputed_score
from efficient_evals.select.base import Part, Selection

SIM = simulate_irt(150, 300, dims=2, seed=11)
HISTORY = SIM.matrix.subset(systems=SIM.matrix.systems[:110])
TARGETS = SIM.matrix.subset(systems=SIM.matrix.systems[110:])
FRAME = TARGETS.frame
N = FRAME.N
SCORES = np.asarray(TARGETS.scores, dtype=np.float64)  # [40 systems, 300 items]
SRS = [{"kind": "srs"}]
SEED = [{"kind": "bestrand", "candidates": 16}]
SEED_AND_RANDOM = [
    {"kind": "bestrand", "candidates": 16, "share": 0.5},
    {"kind": "srs", "share": 0.5},
]
ITEM_MEAN = ItemMean().fit(FRAME, history=HISTORY)
CURVE = DifficultyCurve().fit(FRAME, history=HISTORY)


def plan(
    selectors: list[dict[str, Any]],
    predictor: str | None = "item_mean",
    n: int = 60,
    seed: int = 0,
    **estimator: Any,
) -> tuple[Plan, np.ndarray, np.ndarray]:
    """A plan, the positions of its items, and the target systems' scores on them."""
    config: dict[str, Any] = {
        "name": "m",
        "selectors": selectors,
        "estimator": {"kind": "prediction_powered", **estimator},
    }
    if predictor is not None:
        config["predictor"] = {"kind": predictor}
    made = build_method(config).plan(FRAME, n, history=HISTORY, rng=np.random.default_rng(seed))
    where = np.asarray(FRAME.positions(made.item_ids))
    return made, where, SCORES[:, where]


def test_which_estimator_a_setup_is() -> None:
    def cell(**setup: Any) -> tuple[str, str | None]:
        return resolve(**setup)

    # a predictor that does not use the system's answers: nothing to fit, whatever is asked
    for asked in (None, "observed", "seed", "cross_fit"):
        assert cell(has_seed=False, has_random=True, uses_answers=False, predictor_fit=asked) == (
            "difference",
            None,
        )
        assert cell(has_seed=True, has_random=True, uses_answers=False, predictor_fit=asked) == (
            "difference",
            None,
        )
        assert cell(has_seed=True, has_random=False, uses_answers=False, predictor_fit=asked) == (
            "classic_ppi",
            None,
        )
    # a predictor fitted to the system's answers
    fitted = {"uses_answers": True}
    assert cell(has_seed=False, has_random=True, **fitted) == ("greg", "observed")
    assert cell(has_seed=True, has_random=True, **fitted) == ("greg", "observed")
    assert cell(has_seed=True, has_random=False, **fitted) == ("cross_ppi", "cross_fit")
    assert cell(has_seed=True, has_random=True, predictor_fit="seed", **fitted) == (
        "difference",
        "seed",
    )
    assert cell(has_seed=False, has_random=True, predictor_fit="cross_fit", **fitted) == (
        "cross_fitted_difference",
        "cross_fit",
    )
    assert cell(has_seed=True, has_random=False, predictor_fit="cross_fit", **fitted) == (
        "cross_ppi",
        "cross_fit",
    )
    # one that fits many numbers per system is cross-fitted unless told otherwise
    many = {"uses_answers": True, "many_parameters": True}
    assert cell(has_seed=False, has_random=True, **many)[0] == "cross_fitted_difference"
    assert cell(has_seed=False, has_random=True, predictor_fit="observed", **many)[0] == "greg"
    assert cell(has_seed=True, has_random=False, **many)[0] == "cross_ppi"
    for seed, random in ((False, True), (True, False)):
        with pytest.raises(ValueError, match="needs a seed part"):
            cell(has_seed=seed, has_random=random, predictor_fit="seed", **fitted)
    with pytest.raises(ValueError, match="needs a seed part, a random part"):
        cell(has_seed=False, has_random=False, uses_answers=False)


def test_the_difference_estimator_on_a_random_sample() -> None:
    made, where, y = plan(SRS, n=60)
    out = made.estimate_many(y)
    f = ITEM_MEAN.predict(where, y)  # the same row for every system
    e = y - f[:, where]
    assert np.allclose(out.estimate, f.mean(axis=1) + e.mean(axis=1))
    se = np.sqrt((1 - 60 / N) * e.var(axis=1, ddof=1) / 60)
    assert out.se is not None and np.allclose(out.se, se)
    assert out.details["resolved"] == "difference" and out.details["predictor_fit"] is None
    assert (out.details["seed"], out.details["sampled"]) == (0, 60)
    assert out.interval_kind == "design" and out.details["interval"] == "t"

    # left out, every interval that applies is computed; the first is the main one
    assert list(out.intervals) == ["t", "z"]
    t = float(stats.t.ppf(0.975, 59))
    assert out.lower is not None and np.allclose(out.lower, np.clip(out.estimate - t * se, 0, 1))
    assert np.array_equal(out.intervals["t"].lower, out.lower)
    z = out.intervals["z"]
    assert z.kind == "design" and (z.upper - z.lower <= out.upper - out.lower + 1e-12).all()
    assert np.allclose(z.lower, np.clip(out.estimate - 1.959964 * se, 0, 1))
    # one name computes that one only; a list computes those, in that order
    only = plan(SRS, n=60, intervals="z")[0].estimate_many(y)
    assert list(only.intervals) == ["z"] and np.array_equal(only.lower, z.lower)
    both = plan(SRS, n=60, intervals=["z", "t"])[0].estimate_many(y)
    assert list(both.intervals) == ["z", "t"] and both.details["interval"] == "z"
    one = made.estimate(y[3])
    assert one.estimate == pytest.approx(out.estimate[3]) and set(one.intervals) == {"t", "z"}
    assert one.interval == (one.intervals["t"].lower, one.intervals["t"].upper)

    # a perfect predictor leaves nothing to estimate
    perfect, _, shown = plan(SRS, n=60)
    exact = PredictionPowered(predictor=_Fixed(SCORES[5])).fit(
        perfect.selection, FRAME, history=HISTORY
    )
    result = exact.estimate(shown[5])
    assert result.estimate == pytest.approx(SCORES[5].mean()) and result.se == 0.0


class _Fixed:
    """A predictor that returns given predictions, whatever it is shown."""

    adaptive = False

    def __init__(self, predictions: np.ndarray) -> None:
        self.predictions = np.asarray(predictions, dtype=np.float64)

    def fit(self, frame: Any, *, history: Any) -> "_Fixed":
        return self

    def predict(self, positions: Any, scores: Any, known: Any = None) -> np.ndarray:
        return np.tile(self.predictions, (len(np.atleast_2d(scores)), 1))


def test_lambda() -> None:
    made, where, y = plan(SRS, n=60)
    f = ITEM_MEAN.predict(where, y)
    fs = f[:, where]
    # lambda 0 is the plain sample mean with its interval, lambda 1 the difference estimator
    plain = plan(SRS, n=60, **{"lambda": 0})[0].estimate_many(y)
    mean = SRSMean(interval="t").fit(made.selection, FRAME, history=None).estimate_many(y)
    assert np.allclose(plain.estimate, mean.estimate) and np.allclose(plain.se, mean.se)
    assert np.allclose(plain.lower, mean.lower) and np.allclose(plain.upper, mean.upper)
    assert np.allclose(plan(SRS, n=60, **{"lambda": 1})[0].estimate_many(y).estimate,
                       made.estimate_many(y).estimate)  # fmt: skip

    # estimated, it is the regression estimator with the prediction as the auxiliary variable
    tuned = plan(SRS, n=60, **{"lambda": "estimate"})[0].estimate_many(y)
    for i in (0, 7, 21):
        slope, intercept = np.polyfit(fs[i], y[i], 1)
        assert tuned.estimate[i] == pytest.approx(intercept + slope * f[i].mean())
        residual = y[i] - slope * fs[i]
        se = np.sqrt((1 - 60 / N) * ((residual - residual.mean()) ** 2).sum() / 58 / 60)
        assert tuned.se is not None and tuned.se[i] == pytest.approx(se)
    assert tuned.details["lambda"] == "estimate" and tuned.details["resolved"] == "difference"
    named = build_method(
        {
            "name": "m",
            "selectors": SRS,
            "predictor": {"kind": "item_mean"},
            "estimator": {"kind": "ppi_plus_plus"},
        }
    ).plan(FRAME, 60, history=HISTORY, rng=np.random.default_rng(0))
    assert np.allclose(named.estimate_many(y).estimate, tuned.estimate)
    with pytest.raises(ValueError, match="number or 'estimate'"):
        plan(SRS, **{"lambda": "best"})


def test_a_seed_plus_a_random_sample() -> None:
    made, where, y = plan(SEED_AND_RANDOM, n=80)
    seed, sample = made.selection.parts
    assert (seed.kind, seed.n, sample.kind, sample.n, sample.pool_size) == (
        "take_all", 40, "probability", 40, N - 40)  # fmt: skip
    out = made.estimate_many(y)
    f = ITEM_MEAN.predict(where, y)
    rest = np.ones(N, dtype=bool)
    rest[where[:40]] = False
    e = y[:, 40:] - f[:, where[40:]]
    by_hand = (y[:, :40].sum(axis=1) + (N - 40) * (f[:, rest].mean(axis=1) + e.mean(axis=1))) / N
    assert np.allclose(out.estimate, by_hand)
    # the same thing written over the frame, with weight 1 on the seed and (N - c) / r on the sample
    w = np.concatenate([np.ones(40), np.full(40, (N - 40) / 40)])
    assert np.allclose(out.estimate, (f.sum(axis=1) + (w * (y - f[:, where])).sum(axis=1)) / N)
    se = (N - 40) / N * np.sqrt((1 - 40 / (N - 40)) * e.var(axis=1, ddof=1) / 40)
    assert out.se is not None and np.allclose(out.se, se)
    assert out.details["resolved"] == "difference" and out.interval_kind == "design"
    assert (out.details["seed"], out.details["sampled"]) == (40, 40)
    # the truth cannot be below the seed's total, nor above it plus everything else
    assert (out.lower >= y[:, :40].sum(axis=1) / N - 1e-12).all()
    # lambda 0 is what srs_mean gives on the same selection
    plain = plan(SEED_AND_RANDOM, n=80, **{"lambda": 0})[0].estimate_many(y)
    mean = SRSMean(interval="t").fit(made.selection, FRAME, history=None).estimate_many(y)
    assert np.allclose(plain.estimate, mean.estimate) and np.allclose(plain.se, mean.se)

    # a predictor fitted on the seed answers only; the random part corrects it
    fed, where, y = plan(SEED_AND_RANDOM, "difficulty_curve", n=80, predictor_fit="seed")
    out = fed.estimate_many(y)
    f = CURVE.predict(where[:40], y[:, :40])
    e = y[:, 40:] - f[:, where[40:]]
    rest = np.ones(N, dtype=bool)
    rest[where[:40]] = False
    by_hand = (y[:, :40].sum(axis=1) + (N - 40) * (f[:, rest].mean(axis=1) + e.mean(axis=1))) / N
    assert np.allclose(out.estimate, by_hand)
    assert (out.details["resolved"], out.details["predictor_fit"]) == ("difference", "seed")
    with pytest.raises(ValueError, match="needs a seed part"):
        plan(SRS, "difficulty_curve", predictor_fit="seed")

    # shares of the budget
    with pytest.raises(ValueError, match="every selector a share"):
        plan([{"kind": "bestrand", "share": 0.5}, {"kind": "srs"}])
    with pytest.raises(ValueError, match="sum to 1"):
        plan([{"kind": "bestrand", "share": 0.5}, {"kind": "srs", "share": 0.4}])
    with pytest.raises(ValueError, match="with none"):
        plan([{"kind": "bestrand", "share": 0.99}, {"kind": "srs", "share": 0.01}], n=20)
    uneven = build_method(
        {"name": "m", "selectors": [{"kind": "srs", "share": 0.3}, {"kind": "srs", "share": 0.7}]}
    )
    assert uneven.sizes(25) == [8, 17] and uneven.sizes(10) == [3, 7]


def test_greg() -> None:
    made, where, y = plan(SRS, "difficulty_curve", n=60)
    out = made.estimate_many(y)
    assert (out.details["resolved"], out.details["predictor_fit"]) == ("greg", "observed")
    assert out.interval_kind == "design" and list(out.intervals) == ["t", "z"]
    f = CURVE.predict(where, y)  # fitted on every observed answer
    fs = f[:, where]
    for i in (0, 9, 30):
        slope, intercept = np.polyfit(fs[i], y[i], 1)
        assert out.estimate[i] == pytest.approx(intercept + slope * f[i].mean())
        # as calibration: weights that reproduce N and the total of the predictions
        g = 1 + (f[i].mean() - fs[i].mean()) * (fs[i] - fs[i].mean()) / fs[i].var()
        assert g.mean() == pytest.approx(1.0) and (g * fs[i]).mean() == pytest.approx(f[i].mean())
        assert out.estimate[i] == pytest.approx((g * y[i]).mean())
        residual = g * (y[i] - intercept - slope * fs[i])
        se = np.sqrt((1 - 60 / N) * ((residual - residual.mean()) ** 2).sum() / 58 / 60)
        assert out.se is not None and out.se[i] == pytest.approx(se)

    # with a seed: weighted least squares over all observed answers, weights 1 / pi
    made, where, y = plan(SEED_AND_RANDOM, "difficulty_curve", n=80)
    out = made.estimate_many(y)
    assert out.details["resolved"] == "greg"
    f = CURVE.predict(where, y)
    w = np.concatenate([np.ones(40), np.full(40, (N - 40) / 40)])
    for i in (2, 17):
        x = np.column_stack([np.ones(80), f[i, where]])
        beta = np.linalg.solve(x.T @ (w[:, None] * x), x.T @ (w * y[i]))
        assert out.estimate[i] == pytest.approx(beta[0] + beta[1] * f[i].mean())
        # the seed still counts exactly: seed total + fitted line on the rest + weighted residuals
        rest = np.ones(N, dtype=bool)
        rest[where[:40]] = False
        residual = y[i, 40:] - x[40:] @ beta
        other = (
            y[i, :40].sum()
            + (beta[0] + beta[1] * f[i, rest]).sum()
            + (N - 40) / 40 * residual.sum()
        ) / N
        assert out.estimate[i] == pytest.approx(other)
    with pytest.raises(ValueError, match="its own slope"):
        plan(SRS, "difficulty_curve", **{"lambda": "estimate"})
    # with predictions that ignore the sample, GREG's formula is lambda estimated
    f = ITEM_MEAN.predict(where, y)
    tuned = plan(SRS, n=60, **{"lambda": "estimate"})
    slope, intercept = np.polyfit(f[0, tuned[1]], tuned[2][0], 1)
    assert tuned[0].estimate_many(tuned[2]).estimate[0] == pytest.approx(
        intercept + slope * f[0].mean()
    )


def test_classic_ppi_on_a_seed_only() -> None:
    made, where, y = plan(SEED, n=50)
    out = made.estimate_many(y)
    assert out.details["resolved"] == "classic_ppi" and out.interval_kind == "assumed"
    assert list(out.intervals) == ["t", "z", "ppi_paper"]
    f = ITEM_MEAN.predict(where, y)
    e = y - f[:, where]
    assert np.allclose(out.estimate, f.mean(axis=1) + e.mean(axis=1))
    se = np.sqrt((1 - 50 / N) * e.var(axis=1, ddof=1) / 50)
    assert out.se is not None and np.allclose(out.se, se)

    # it is the difference estimator computed as if the seed were a simple random sample
    as_srs = Selection((Part.probability(made.item_ids, 50 / N, design="srs", pool_size=N),), N)
    forced = (
        PredictionPowered(predictor=ItemMean()).fit(as_srs, FRAME, history=HISTORY).estimate_many(y)
    )
    assert forced.details["resolved"] == "difference" and forced.interval_kind == "design"
    assert np.allclose(out.estimate, forced.estimate) and np.allclose(out.lower, forced.lower)

    # the papers' interval: another centre, and a variance in two parts
    rest = np.ones(N, dtype=bool)
    rest[where] = False
    centre = f[:, rest].mean(axis=1) + e.mean(axis=1)
    half = 1.959964 * np.sqrt(
        f[:, rest].var(axis=1, ddof=1) / (N - 50) + e.var(axis=1, ddof=1) / 50
    )
    paper = out.intervals["ppi_paper"]
    assert paper.kind == "assumed"
    assert np.allclose(paper.lower, np.clip(centre - half, 0, 1), atol=1e-6)
    assert np.allclose(paper.upper, np.clip(centre + half, 0, 1), atol=1e-6)
    assert np.allclose(centre - out.estimate, 50 / N * (f[:, rest].mean(1) - f[:, where].mean(1)))
    # it belongs to classic PPI only
    with pytest.raises(ValueError, match="classic PPI only"):
        plan(SRS, intervals=["t", "ppi_paper"])


def test_cross_fitting() -> None:
    # a predictor that fits many numbers per system for the answers observed is cross-fitted
    # by default: fewer than 20 answers per fitted number
    assert too_many_numbers(110, 60) and too_many_numbers(16, 200) and too_many_numbers(2, 39)
    assert not too_many_numbers(2, 40) and not too_many_numbers(0, 2)
    assert ScoreVectorRegression().fit(FRAME, history=HISTORY).numbers_per_system == 110
    assert (CURVE.numbers_per_system, ITEM_MEAN.numbers_per_system) == (2, 0)
    few_plan, _, few_y = plan(SRS, "difficulty_curve", n=30)  # 30 answers for 2 numbers
    assert few_plan.estimate_many(few_y).details["resolved"] == "cross_fitted_difference"
    made, where, y = plan(SRS, "score_vector_regression", n=60)
    out = made.estimate_many(y)
    assert out.details["resolved"] == "cross_fitted_difference"
    assert (out.details["predictor_fit"], out.details["folds"]) == ("cross_fit", 5)
    assert out.interval_kind == "design"
    ridge = ScoreVectorRegression().fit(FRAME, history=HISTORY)
    fold_of = np.arange(60) % 5
    held_out = np.empty((len(y), 60))
    total = np.zeros((len(y), N))
    for fold in range(5):
        keep = fold_of != fold
        one = ridge.predict(where[keep], y[:, keep])
        held_out[:, ~keep] = one[:, where[~keep]]
        total += one
    f = total / 5
    f[:, where] = held_out
    e = y - held_out
    assert np.allclose(out.estimate, f.mean(axis=1) + e.mean(axis=1))
    assert out.se is not None
    assert np.allclose(out.se, np.sqrt((1 - 60 / N) * e.var(axis=1, ddof=1) / 60))
    # fitted and corrected on the same answers, its residuals are far too small
    in_sample = plan(SRS, "score_vector_regression", n=60, predictor_fit="observed")
    naive = in_sample[0].estimate_many(y)
    assert naive.details["resolved"] == "greg" and np.median(naive.se / out.se) < 0.7

    # a seed only, with a predictor fitted to the answers: cross-PPI, never in-sample
    made, where, y = plan(SEED, "difficulty_curve", n=50)
    out = made.estimate_many(y)
    assert (out.details["resolved"], out.interval_kind) == ("cross_ppi", "assumed")
    assert out.details["folds"] == 5 and list(out.intervals) == ["t", "z"]
    with pytest.raises(ValueError, match="at least 2 folds"):
        plan(SRS, "difficulty_curve", folds=1)


def test_names_and_what_is_refused() -> None:
    def named(
        kind: str, selectors: list[dict[str, Any]], predictor: str | None, **more: Any
    ) -> Any:
        config: dict[str, Any] = {
            "name": "m",
            "selectors": selectors,
            "estimator": {"kind": kind, **more},
        }
        if predictor:
            config["predictor"] = {"kind": predictor}
        made = build_method(config).plan(FRAME, 60, history=HISTORY, rng=np.random.default_rng(0))
        scores = SCORES[:, np.asarray(FRAME.positions(made.item_ids))]
        return made.estimate_many(scores)

    # PPI named with a random sample is the difference estimator: the setup decides
    assert named("ppi", SRS, "item_mean").details["resolved"] == "difference"
    assert named("ppi", SEED, "item_mean").details["resolved"] == "classic_ppi"
    assert named("difference", SRS, "item_mean").details["resolved"] == "difference"
    assert named("greg", SRS, "difficulty_curve").details["resolved"] == "greg"
    assert named("cross_ppi", SEED, "difficulty_curve").details["resolved"] == "cross_ppi"
    # an explicit name that the setup is not
    with pytest.raises(ValueError, match="is the 'difference' estimator .* not 'greg'"):
        named("greg", SRS, "item_mean")
    with pytest.raises(ValueError, match="is the 'classic_ppi' estimator"):
        named("difference", SEED, "item_mean")
    with pytest.raises(ValueError, match="needs a predictor"):
        named("prediction_powered", SRS, None)
    with pytest.raises(ValueError, match="does not use a predictor"):
        named("srs_mean", SRS, "item_mean")
    with pytest.raises(ValueError, match="unknown interval"):
        named("ppi", SRS, "item_mean", intervals="exact")
    with pytest.raises(ValueError, match="unknown predictor_fit"):
        named("ppi", SRS, "item_mean", predictor_fit="sample")
    with pytest.raises(ValueError, match="at least 3 items"):
        build_method(
            {
                "name": "m",
                "selectors": SRS,
                "predictor": {"kind": "difficulty_curve"},
                "estimator": {"kind": "ppi", "predictor_fit": "observed"},
            }
        ).plan(FRAME, 2, history=HISTORY, rng=np.random.default_rng(0))


def test_the_plug_in_estimator() -> None:
    for selectors in (SRS, SEED, SEED_AND_RANDOM):
        made = build_method(
            {
                "name": "m",
                "selectors": selectors,
                "predictor": {"kind": "difficulty_curve"},
                "estimator": {"kind": "plug_in"},
            }
        ).plan(FRAME, 60, history=HISTORY, rng=np.random.default_rng(2))
        where = np.asarray(FRAME.positions(made.item_ids))
        out = made.estimate_many(SCORES[:, where])
        by_hand = imputed_score(CURVE.predict(where, SCORES[:, where]), where, SCORES[:, where])
        assert np.allclose(out.estimate, by_hand)
        assert out.interval_kind == "none" and out.details["resolved"] == "plug_in"


def test_the_difference_estimator_is_unbiased_and_its_interval_covers() -> None:
    def study(selectors: list[dict[str, Any]], predictor: str, **estimator: Any) -> Any:
        method = build_method(
            {
                "name": "m",
                "selectors": selectors,
                "predictor": {"kind": predictor},
                "estimator": {"kind": "prediction_powered", "intervals": "t", **estimator},
            }
        )
        out = replay(method, TARGETS, [80], history=HISTORY, replications=300, seed=4)
        (row,) = summarise(out)
        return out, row

    out, row = study(SRS, "item_mean")
    assert out.estimator == "difference" and out.interval == "t"
    assert abs(row.bias) < 4 * row.bias_se and 0.93 < row.coverage < 0.97
    assert row.efficiency > 1.05  # the item mean explains part of every system's scores
    assert row.interval == "t" and row.interval_kind == "design" and row.estimator == "difference"

    # a seed, a predictor fitted on the seed answers, a random part to correct it
    out, row = study(SEED_AND_RANDOM, "difficulty_curve", predictor_fit="seed")
    assert out.estimator == "difference"
    assert abs(row.bias) < 4 * row.bias_se and 0.93 < row.coverage < 0.97
