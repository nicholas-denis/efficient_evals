"""Slow checks of the prediction-powered estimators: bias and coverage of every setup.

    uv run --no-sync pytest -m sim tests/test_powered_sim.py

Simulated data, 40 target systems, 200 replications per setup. The bounds are wide enough for
the Monte Carlo noise of that size and tight enough to catch a wrong formula.
"""

from typing import Any

import pytest

from efficient_evals import build_method
from efficient_evals.data import simulate_irt
from efficient_evals.evaluate import replay, summarise
from efficient_evals.evaluate.replay import BudgetSummary

pytestmark = pytest.mark.sim

SIM = simulate_irt(240, 400, dims=2, seed=7)
HISTORY = SIM.matrix.subset(systems=SIM.matrix.systems[:200])
TARGETS = SIM.matrix.subset(systems=SIM.matrix.systems[200:])
SRS = [{"kind": "srs"}]
SEED = [{"kind": "bestrand"}]
SEED_AND_RANDOM = [{"kind": "bestrand", "share": 0.5}, {"kind": "srs", "share": 0.5}]


def study(
    selectors: list[dict[str, Any]], predictor: str, n: int = 200, **estimator: Any
) -> tuple[str, BudgetSummary]:
    method = build_method(
        {
            "name": "m",
            "selectors": selectors,
            "predictor": {"kind": predictor},
            "estimator": {"kind": "prediction_powered", "intervals": "t", **estimator},
        }
    )
    out = replay(method, TARGETS, [n], history=HISTORY, replications=200, seed=1)
    (row,) = summarise(out)
    return out.estimator, row


def unbiased(row: BudgetSummary) -> bool:
    return abs(row.bias) < 4 * row.bias_se + 0.001


# setups whose interval should hold its level: (selectors, predictor, options, estimator)
HONEST = [
    (SRS, "item_mean", {}, "difference"),
    (SRS, "item_mean", {"lambda": "estimate"}, "difference"),
    (SRS, "difficulty_curve", {}, "greg"),
    (SRS, "factor_model", {}, "cross_fitted_difference"),  # 16 numbers per system, 200 answers
    (SRS, "score_vector_regression", {}, "cross_fitted_difference"),
    (SEED_AND_RANDOM, "item_mean", {}, "difference"),
    (SEED_AND_RANDOM, "difficulty_curve", {"predictor_fit": "seed"}, "difference"),
    (SEED_AND_RANDOM, "difficulty_curve", {}, "greg"),
    (
        SEED_AND_RANDOM,
        "difficulty_curve",
        {"predictor_fit": "cross_fit"},
        "cross_fitted_difference",
    ),
]


@pytest.mark.parametrize(("selectors", "predictor", "options", "expected"), HONEST)
def test_design_based_setups_are_unbiased_and_cover(
    selectors: list[dict[str, Any]], predictor: str, options: dict[str, Any], expected: str
) -> None:
    estimator, row = study(selectors, predictor, **options)
    assert estimator == expected and row.interval_kind == "design"
    assert unbiased(row)
    assert row.coverage is not None and 0.93 < row.coverage < 0.97


def test_predictions_improve_on_a_plain_random_sample() -> None:
    assert study(SRS, "item_mean")[1].efficiency > 1.05
    assert study(SRS, "item_mean", **{"lambda": "estimate"})[1].efficiency > 1.05
    assert study(SRS, "difficulty_curve")[1].efficiency > 1.05


def test_gregs_interval_fails_with_many_numbers_per_system() -> None:
    """Why such predictors are cross-fitted by default."""
    estimator, row = study(SRS, "score_vector_regression", predictor_fit="observed")
    assert estimator == "greg" and row.coverage is not None and row.coverage < 0.7
    estimator, row = study(SRS, "factor_model", n=60, predictor_fit="observed")
    assert estimator == "greg" and row.coverage is not None and row.coverage < 0.9


def test_a_seed_only_on_a_seed_that_behaves_like_a_random_sample() -> None:
    """BestRand's subset is one: classic PPI and cross-PPI then cover, without a guarantee."""
    estimator, row = study(SEED, "item_mean")
    assert estimator == "classic_ppi" and row.interval_kind == "assumed"
    assert unbiased(row) and row.coverage is not None and 0.93 < row.coverage < 0.975
    estimator, row = study(SEED, "difficulty_curve")
    assert estimator == "cross_ppi" and row.interval_kind == "assumed"
    assert unbiased(row) and row.coverage is not None and 0.93 < row.coverage < 0.975
    # the papers' interval is for another target, and wider than this one needs
    method = build_method(
        {
            "name": "m",
            "selectors": SEED,
            "predictor": {"kind": "item_mean"},
            "estimator": {"kind": "prediction_powered", "intervals": ["t", "ppi_paper"]},
        }
    )
    out = replay(method, TARGETS, [200], history=HISTORY, replications=200, seed=1)
    ours, paper = summarise(out, every_interval=True)
    assert (ours.interval, paper.interval) == ("t", "ppi_paper")
    assert paper.coverage > 0.98 and paper.width > 1.3 * ours.width
