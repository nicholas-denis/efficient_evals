"""Intervals computed after the fact from a saved replay, as if every selection were a simple random sample.

A replay keeps, for every simulated evaluation, the estimate and (when the estimator gives one)
its standard error. That is enough to rebuild the interval a simple random sample of the same
size would have been given, for any interval type and confidence level, without rerunning.

For a method that really is simple random sampling these are its valid intervals. For any
other method (BestRand, anchor points) they are "assumed" intervals: the formulas of a simple
random sample applied to items that were not chosen that way. Comparing their coverage with the
nominal level shows how wrong, and in which direction, that assumption is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from efficient_evals.estimate.srs import IntervalMethod, srs_total_bounds

from .replay import ReplayResult

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Sufficient:
    """What the interval formulas need, for every evaluation of one budget: [replication, target]."""

    n: int
    N: int  # noqa: N815 - the population size is written N throughout
    estimate: FloatArray
    se: FloatArray  # standard error of the estimate, with the finite-population correction
    successes: (
        npt.NDArray[np.int64] | None
    )  # number of right answers in the sample; binary tasks only


def sufficient(result: ReplayResult, budget_index: int) -> Sufficient:
    """Estimate, standard error and (for binary scores) the count of right answers per evaluation.

    Binary scores: the estimate is x / n for a whole number x, so x is recovered from the
    estimate and the standard error follows from it: s^2 = x (n - x) / (n (n - 1)). This works
    for any method whose estimate is the plain mean of the n chosen scores.
    Graded scores, and weighted estimates (anchor points): the standard error stored by the
    estimator is used, so the replay must have been made with an estimator that reports one,
    with the FPC on. Only the t and z intervals can then be rebuilt.
    """
    n, big_n = result.budgets[budget_index], result.N
    estimate = result.truth[None, :] + result.error[budget_index].astype(np.float64)
    counts = estimate * n
    plain_means = result.binary and float(np.abs(counts - np.rint(counts)).max()) <= 1e-3
    if result.binary and not plain_means and result.se is None:
        raise ValueError(
            "the estimates are not plain means of n binary scores and no standard errors were "
            "stored, so no interval can be rebuilt from them"
        )
    if plain_means:
        successes = np.rint(counts).astype(np.int64)
        estimate = successes / n
        if n > 1:
            variance = successes * (n - successes) / (n * (n - 1))
            se = np.sqrt((1 - n / big_n) * variance / n)
        else:
            se = np.full(estimate.shape, np.nan)
        return Sufficient(n, big_n, estimate, se, successes)
    if result.se is None:
        raise ValueError(
            "graded scores need the standard error of each evaluation; replay the method with "
            "an estimator that reports one, such as SRSMean or WeightedMean(assume_srs=True)"
        )
    return Sufficient(n, big_n, estimate, result.se[budget_index].astype(np.float64), None)


def as_if_srs_bounds(
    result: ReplayResult,
    budget_index: int,
    *,
    interval: IntervalMethod = "t",
    level: float = 0.95,
    fpc: bool = True,
) -> tuple[FloatArray, FloatArray]:
    """Lower and upper bounds [replication, target] of the interval a simple random sample gets.

    Same formulas as `SRSMean(interval=..., fpc=...)` for a sample of n of the N items.
    """
    stats = sufficient(result, budget_index)
    se = stats.se if fpc else stats.se / np.sqrt(1 - stats.n / stats.N)
    shape = stats.estimate.shape
    low, high = srs_total_bounds(
        stats.estimate.ravel(),
        se.ravel(),
        stats.n,
        stats.N,
        interval=interval,
        level=level,
        fpc=fpc,
        successes=None if stats.successes is None else stats.successes.ravel(),
    )
    return (low / stats.N).reshape(shape), (high / stats.N).reshape(shape)


@dataclass(frozen=True)
class Coverage:
    """How an interval did at one budget, over all replications and target systems."""

    n: int
    interval: str
    level: float
    coverage: float  # share of evaluations whose interval contains the truth
    coverage_se: float  # Monte Carlo standard error, from the spread over replications
    per_target: FloatArray  # each target system's own coverage over the replications
    width: float  # mean interval width
    miss_low: float  # share of evaluations where the truth lies below the interval
    miss_high: float  # share where it lies above


def as_if_srs_coverage(
    result: ReplayResult,
    budget_index: int,
    *,
    interval: IntervalMethod = "t",
    level: float = 0.95,
    fpc: bool = True,
) -> Coverage:
    """Coverage of the simple-random-sample interval over every evaluation of one budget."""
    lower, upper = as_if_srs_bounds(result, budget_index, interval=interval, level=level, fpc=fpc)
    truth = result.truth[None, :]
    below, above = truth < lower, truth > upper
    hit = ~(below | above)
    per_replication = hit.mean(axis=1)
    reps = len(per_replication)
    return Coverage(
        n=result.budgets[budget_index],
        interval=interval,
        level=level,
        coverage=float(hit.mean()),
        coverage_se=float(per_replication.std(ddof=1) / np.sqrt(reps))
        if reps > 1
        else float("nan"),
        per_target=hit.mean(axis=0),
        width=float((upper - lower).mean()),
        miss_low=float(below.mean()),
        miss_high=float(above.mean()),
    )


def standardized_errors(result: ReplayResult, budget_index: int) -> FloatArray:
    """(estimate - truth) / standard error for every evaluation: [replication, target].

    The standard error is the one a simple random sample would report. If it describes the
    method's real uncertainty, these values have standard deviation 1. A smaller spread means
    the method is more accurate than its standard error claims. Evaluations with a standard
    error of zero (a sample with no variation) are returned as NaN.
    """
    stats = sufficient(result, budget_index)
    error = stats.estimate - result.truth[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(stats.se > 0, error / stats.se, np.nan)
    return np.asarray(z, dtype=np.float64)
