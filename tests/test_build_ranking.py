"""The ranking measures of scripts/build_ranking.py, on made-up scores."""

import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import build_ranking  # noqa: E402

NO_JITTER = np.zeros((1, 10))


def measures(truth: np.ndarray, estimates: np.ndarray) -> dict:
    error = np.atleast_2d(estimates) - truth[None, :]
    return build_ranking.one_split(truth, error, np.zeros(error.shape))


def test_kendall_and_spearman_agree_with_scipy_with_ties() -> None:
    rng = np.random.default_rng(3)
    truth = np.round(rng.uniform(0.6, 0.95, 10), 2)  # some true ties
    estimates = np.round(truth[None, :] + rng.normal(0, 0.03, (50, 10)), 2)  # many tied estimates
    got = measures(truth, estimates)
    tau = np.mean([stats.kendalltau(truth, row).statistic for row in estimates])
    rho = np.mean([stats.spearmanr(truth, row).statistic for row in estimates])
    assert abs(got["tau_b"] - tau) < 1e-12
    assert abs(got["spearman"] - rho) < 1e-12


def test_the_true_order_its_reverse_and_no_order() -> None:
    truth = np.linspace(0.70, 0.97, 10)
    right = measures(truth, truth)
    assert right["tau_b"] == 1 and right["tau_far"] == 1 and right["spearman"] == 1
    assert (
        right["top1"] == 1
        and right["top3"] == 1
        and right["regret"] == 0
        and right["shift_mean"] == 0
    )
    wrong = measures(truth, truth[::-1].copy())
    assert wrong["tau_b"] == -1 and wrong["tau_far"] == -1 and wrong["top1"] == 0
    assert abs(wrong["regret"] - (truth.max() - truth.min())) < 1e-12
    flat = measures(truth, np.full(10, 0.8))  # every estimate tied: a coin toss on every pair
    assert flat["tau_b"] == 0 and flat["tau_far"] == 0 and flat["spearman"] == 0


def test_near_ties_are_left_out_of_tau_far_only() -> None:
    truth = np.array([0.90, 0.902, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10])
    swapped = truth.copy()
    swapped[[0, 1]] = swapped[[1, 0]]  # the one pair closer than NEAR is put the wrong way round
    got = measures(truth, swapped)
    assert got["tau_far"] == 1
    assert got["tau_b"] < 1


def test_a_stretched_scale_keeps_the_order_but_not_the_differences() -> None:
    truth = np.linspace(0.90, 0.98, 10)
    stretched = 0.2 + 6 * (truth - 0.9)  # like the plain mean of anchor points near the ceiling
    got = measures(truth, stretched)
    assert got["tau_b"] == 1 and got["top1"] == 1
    assert got["diff_sq"] > 0


def test_pairs_by_true_gap() -> None:
    truth = np.array([0.95, 0.952, 0.94, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40])
    got = measures(truth, truth)
    assert got["gaps_count"].sum() == 45  # no exact ties among these
    assert np.allclose(got["gaps_right"], got["gaps_count"])  # all in the right order
    assert got["gaps_count"][0] == 1  # the one pair under 0.005


def test_gap_scale_recovers_a_known_spread() -> None:
    rng = np.random.default_rng(0)
    gaps = rng.uniform(0.001, 0.08, 4000)
    right = (rng.uniform(size=gaps.size) < stats.norm.cdf(gaps / 0.02)).astype(float)
    assert abs(build_ranking.gap_scale([(gaps, right, 1)]) - 0.02) < 0.002


def test_equivalent_sample_size() -> None:
    budgets = [30, 80, 100, 150]
    curve = np.array([[0.30], [0.50], [0.55], [0.65]])
    value, flag = build_ranking.equivalent(budgets, curve, np.array([0.50]))
    assert abs(value[0] - 80) < 1e-9 and flag[0] == 0
    value, flag = build_ranking.equivalent(budgets, curve, np.array([0.60]))
    assert 100 < value[0] < 150 and flag[0] == 0
    _, flag = build_ranking.equivalent(budgets, curve, np.array([0.70]))
    assert flag[0] == 1
    _, flag = build_ranking.equivalent(budgets, curve, np.array([0.20]))
    assert flag[0] == -1
