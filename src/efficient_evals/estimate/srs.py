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
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
from scipy import stats

from efficient_evals.data.frame import ItemFrame
from efficient_evals.select.base import Selection
from efficient_evals.select.srs import SRS_DESIGN

from .base import (
    FloatArray,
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


@dataclass(frozen=True)
class _FittedSRSMean:
    selection: Selection
    interval: IntervalMethod
    fpc: bool

    def estimate_many(
        self, scores: npt.ArrayLike, *, level: float = 0.95, method: str = ""
    ) -> Results:
        sel = self.selection
        values = check_score_matrix(scores, sel)
        sample_part = sel.parts[-1]
        r, pool, big_n = sample_part.n, sample_part.pool_size, sel.N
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

        # bounds on the total score of the pool the sample was drawn from
        if self.interval in ("t", "z"):
            if self.interval == "t":
                quantile = float(stats.t.ppf(0.5 + level / 2, r - 1))
            else:
                quantile = float(stats.norm.ppf(0.5 + level / 2))
            half = quantile * se_sample
            low = np.clip(pool * (mean - half), 0.0, pool)
            high = np.clip(pool * (mean + half), 0.0, pool)
        else:
            if not np.all((sample == 0) | (sample == 1)):
                raise ScoreTypeError(
                    f"the '{self.interval}' interval needs binary scores; use interval='t'"
                )
            x = np.rint(sample.sum(axis=1)).astype(np.int64)
            if self.interval == "exact" and self.fpc:
                k_low, k_high = hypergeometric_bounds(pool, r, level)
                low, high = k_low[x].astype(np.float64), k_high[x].astype(np.float64)
            elif self.interval == "exact":
                p_low, p_high = clopper_pearson(x, r, level)
                low, high = pool * p_low, pool * p_high
            else:
                p_low, p_high = wilson(x, r, level, pool=pool if self.fpc else None)
                low, high = pool * p_low, pool * p_high

        return Results(
            estimate=estimate,
            n=sel.n,
            N=big_n,
            method=method or "srs",
            lower=(fixed_total + low) / big_n,
            upper=(fixed_total + high) / big_n,
            interval_kind="design",
            level=level,
            se=None if r < 2 else pool / big_n * se_sample,
            details={
                "interval": self.interval,
                "fpc": self.fpc,
                "sampled": r,
                "pool": pool,
                "take_all": c,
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

    Handles a simple random sample of the whole frame, and a simple random sample of what
    take-all parts left: take-all items count with their exact scores.
    """

    interval: IntervalMethod = "t"
    fpc: bool = True

    def __post_init__(self) -> None:
        if self.interval not in ("t", "z", "exact", "wilson"):
            raise ValueError(
                f"unknown interval '{self.interval}'; use 't', 'z', 'exact' or 'wilson'"
            )

    def supports(self, selection: Selection) -> bool:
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
        if self.interval in ("t", "z") and selection.parts[-1].n < 2:
            raise ValueError(f"the {self.interval} interval needs a sample of at least 2 items")
        return _FittedSRSMean(selection, self.interval, self.fpc)
