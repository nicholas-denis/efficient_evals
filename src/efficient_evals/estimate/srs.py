"""The estimator for a simple random sample, with design-based confidence intervals.

Everything here is about ONE system: its scores on the sampled items give an estimate of its
mean score over all items, with its own interval. When several systems are evaluated on the
same sample, each row of scores is treated separately; nothing is averaged across systems.

Notation, all counts of items. The frame has N items and the sample has n. For an ordinary
simple random sample:

    estimate   the sample mean of the system's scores
    variance   (1 - n / N) * s^2 / n                    s^2: sample variance, divisor n - 1

The factor (1 - n / N) is the finite-population correction (FPC).

Optionally, c items were taken with certainty first (take-all items) and the n sampled items
were drawn from the other N - c. The take-all scores are known exactly, so they enter as they
are and only the sampled part is uncertain:

    estimate   ( sum of the take-all scores + (N - c) * sample mean ) / N
    variance   ((N - c) / N)^2 * (1 - n / (N - c)) * s^2 / n

With c = 0 this is the ordinary case above. In the code, `pool` is N - c.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np
import numpy.typing as npt
from scipy import stats

from efficient_evals.data.frame import ItemFrame
from efficient_evals.select.base import Selection
from efficient_evals.select.srs import SRS_DESIGN

from .base import (
    FloatArray,
    IntervalKind,
    Result,
    Results,
    ScoreTypeError,
    check_score_matrix,
    check_scores,
)
from .intervals import clopper_pearson, hypergeometric_bounds, wilson

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix

IntervalMethod = Literal["t", "z", "exact", "wilson"]
INTERVALS: tuple[IntervalMethod, ...] = ("t", "z", "exact", "wilson")


def srs_total_bounds(
    mean: FloatArray,
    se: FloatArray,
    n: int,
    pool: int,
    *,
    interval: IntervalMethod,
    level: float = 0.95,
    fpc: bool = True,
    successes: npt.NDArray[np.int64] | None = None,
    cap: float | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Confidence bounds on the total score of a pool, from a simple random sample of n of it.

    mean       sample mean, one entry per system
    se         standard error of the sample mean (already with or without the FPC); used by
               the "t" and "z" intervals
    successes  number of right answers in the sample; needed by "exact" and "wilson", which
               are for binary scores
    cap        the largest total the pool can have, when that is not `pool` (weighted
               scores); used by the "t" and "z" intervals
    Returns (low, high) for the pool total, each between 0 and `pool`. Divide by the pool size
    for bounds on the mean. Bounds of the "exact" interval with the FPC are whole numbers.
    """
    if interval in ("t", "z"):
        if interval == "t":
            quantile = float(stats.t.ppf(0.5 + level / 2, n - 1))
        else:
            quantile = float(stats.norm.ppf(0.5 + level / 2))
        half = quantile * se
        top = pool if cap is None else cap
        return np.clip(pool * (mean - half), 0.0, top), np.clip(pool * (mean + half), 0.0, top)
    if successes is None:
        raise ScoreTypeError(f"the '{interval}' interval needs binary scores; use interval='t'")
    if interval == "exact" and fpc:
        k_low, k_high = hypergeometric_bounds(pool, n, level)
        return k_low[successes].astype(np.float64), k_high[successes].astype(np.float64)
    if interval == "exact":
        p_low, p_high = clopper_pearson(successes, n, level)
    elif interval == "wilson":
        p_low, p_high = wilson(successes, n, level, pool=pool if fpc else None)
    else:
        raise ValueError(f"unknown interval '{interval}'; use 't', 'z', 'exact' or 'wilson'")
    return pool * p_low, pool * p_high


@dataclass(frozen=True)
class _FittedSRSMean:
    selection: Selection
    interval: IntervalMethod
    fpc: bool
    sampled: int  # r: how many of the chosen items are treated as the random sample (the last r)
    pool: int  # how many items that sample is taken to represent
    kind: IntervalKind
    weights: FloatArray | None = None  # item weights of the chosen items, if the frame has any
    cap: float | None = None  # the largest weighted total the pool can have

    def estimate_many(
        self, scores: npt.ArrayLike, *, level: float = 0.95, method: str = ""
    ) -> Results:
        sel = self.selection
        values = check_score_matrix(scores, sel)
        if self.weights is not None:
            # the target is the mean of w_i * y_i over the frame; everything below is unchanged
            values = values * self.weights[None, :]
        r, pool, big_n = self.sampled, self.pool, sel.N
        c = sel.n - r
        fixed_total = values[:, :c].sum(axis=1)
        sample = values[:, c:]
        mean = sample.mean(axis=1)
        estimate = (fixed_total + pool * mean) / big_n

        fraction = r / pool if self.fpc else 0.0
        if r > 1:
            se_sample = np.sqrt((1 - fraction) * sample.var(axis=1, ddof=1) / r)
        else:
            se_sample = np.full(len(values), np.nan)

        successes = None
        if self.interval in ("exact", "wilson"):
            if not np.all((sample == 0) | (sample == 1)):
                raise ScoreTypeError(
                    f"the '{self.interval}' interval needs binary scores; use interval='t'"
                )
            successes = np.rint(sample.sum(axis=1)).astype(np.int64)
        low, high = srs_total_bounds(
            mean,
            se_sample,
            r,
            pool,
            interval=self.interval,
            level=level,
            fpc=self.fpc,
            successes=successes,
            cap=self.cap,
        )

        return Results(
            estimate=estimate,
            n=sel.n,
            N=big_n,
            method=method or "srs",
            lower=(fixed_total + low) / big_n,
            upper=(fixed_total + high) / big_n,
            interval_kind=self.kind,
            level=level,
            se=None if r < 2 else pool / big_n * se_sample,
            details={
                "interval": self.interval,
                "fpc": self.fpc,
                "sampled": r,
                "pool": pool,
                "take_all": c,
                "assumed_srs": self.kind == "assumed",
                "item_weights": self.weights is not None,
            },
        )

    def estimate(self, y: FloatArray, *, level: float = 0.95, method: str = "") -> Result:
        values = check_scores(y, self.selection)
        return self.estimate_many(values[None, :], level=level, method=method).result(0)


@dataclass(frozen=True)
class SRSMean:
    """One system's mean score estimated from a simple random sample, with a design-based interval.

    interval
      "z"       Normal quantile times the sample standard error. Same as "t" but slightly
                narrower: 2.5% at n = 50, 0.6% at n = 200.
      "t"       Student-t on the sample standard error. Works for any scores in [0, 1]. It
                under-covers for small samples and for systems scoring near 0 or 1; a sample
                with no variation gives a zero-width interval.
      "exact"   Binary scores only. Inverts the hypergeometric distribution, so coverage is at
                least the stated level for every system (Clopper-Pearson when fpc is off).
      "wilson"  Binary scores only. The Wilson score interval; close to the stated level on
                average, without the guarantee.
    fpc
      Apply the finite-population correction. Keep it on when the target is the score on
      these N items; turn it off when the items stand for a larger population of questions.
    assume_srs
      Apply the same formulas to a selection that was NOT a simple random sample (anchor
      points, BestRand, a fixed list), as if it had been one of n items from the whole frame.
      The result is labelled `interval_kind = "assumed"`: nothing guarantees its coverage. It
      exists to measure, in replay, how such an interval behaves. Single-part selections only.

    Without `assume_srs` it handles a simple random sample of the whole frame, and a simple
    random sample of what take-all parts left: take-all items count with their exact scores.

    Item weights. When the frame has weights, the target is the mean of w_i * y_i, and the
    same formulas are applied to the weighted scores: the estimate stays unbiased and the
    "t" and "z" intervals keep their meaning. "exact" and "wilson" are refused, because a
    weighted score is not binary.
    """

    handles_item_weights: ClassVar[bool] = True

    interval: IntervalMethod = "t"
    fpc: bool = True
    assume_srs: bool = False

    def __post_init__(self) -> None:
        if self.interval not in INTERVALS:
            raise ValueError(
                f"unknown interval '{self.interval}'; use 't', 'z', 'exact' or 'wilson'"
            )

    def supports(self, selection: Selection) -> bool:
        if self.assume_srs:
            return len(selection.parts) == 1
        *fixed, sample = selection.parts
        return (
            all(part.kind == "take_all" for part in fixed)
            and sample.kind == "probability"
            and sample.design == SRS_DESIGN
            and sample.pool_size == selection.N - sum(part.n for part in fixed)
            and bool(np.allclose(sample.pi, sample.n / sample.pool_size))
        )

    def fit(
        self, selection: Selection, frame: ItemFrame, *, history: ScoreMatrix | None
    ) -> _FittedSRSMean:
        kind: IntervalKind = "assumed" if self.assume_srs else "design"
        if self.assume_srs:
            sampled, pool = selection.n, selection.N
        else:
            sampled, pool = selection.parts[-1].n, selection.parts[-1].pool_size
        if self.interval in ("t", "z") and sampled < 2:
            raise ValueError(f"the {self.interval} interval needs a sample of at least 2 items")
        if frame.weights is None:
            return _FittedSRSMean(selection, self.interval, self.fpc, sampled, pool, kind)
        if self.interval in ("exact", "wilson"):
            raise ScoreTypeError(
                f"the '{self.interval}' interval needs binary scores, and a score with item "
                "weights is not binary; use interval='t'"
            )
        weights = frame.weights[frame.positions(selection.item_ids)]
        # all weights sum to N, so what the take-all items do not hold is left for the pool
        cap = float(frame.N - weights[: selection.n - sampled].sum())
        return _FittedSRSMean(selection, self.interval, self.fpc, sampled, pool, kind, weights, cap)
