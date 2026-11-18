"""The weighted mean of the chosen items' scores, for selections that carry a weight per item."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
from scipy import stats

from efficient_evals.data.frame import ItemFrame
from efficient_evals.select.base import Selection

from .base import FloatArray, Result, Results, check_score_matrix, check_scores

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix


@dataclass(frozen=True)
class _FittedWeightedMean:
    selection: Selection
    weights: FloatArray
    assume_srs: bool
    interval: Literal["t", "z"]
    fpc: bool

    def estimate_many(
        self, scores: npt.ArrayLike, *, level: float = 0.95, method: str = ""
    ) -> Results:
        sel = self.selection
        values = check_score_matrix(scores, sel)
        w = self.weights
        estimate = values @ w
        details = {
            "design": sel.parts[0].design,
            "effective_n": float(1.0 / (w**2).sum()),
            "assumed_srs": self.assume_srs,
        }
        if not self.assume_srs:
            return Results(
                estimate=estimate,
                n=sel.n,
                N=sel.N,
                method=method or "weighted_mean",
                details=details,
            )
        n, big_n = sel.n, sel.N
        spread = (((values - estimate[:, None]) ** 2) @ w) * n / (n - 1)  # weighted variance
        fraction = n / big_n if self.fpc else 0.0
        se = np.sqrt((1 - fraction) * spread * (w**2).sum())
        if self.interval == "t":
            quantile = float(stats.t.ppf(0.5 + level / 2, n - 1))
        else:
            quantile = float(stats.norm.ppf(0.5 + level / 2))
        return Results(
            estimate=estimate,
            n=n,
            N=big_n,
            method=method or "weighted_mean",
            lower=np.clip(estimate - quantile * se, 0.0, 1.0),
            upper=np.clip(estimate + quantile * se, 0.0, 1.0),
            interval_kind="assumed",
            level=level,
            se=se,
            details={**details, "interval": self.interval, "fpc": self.fpc},
        )

    def estimate(self, y: FloatArray, *, level: float = 0.95, method: str = "") -> Result:
        values = check_scores(y, self.selection)
        return self.estimate_many(values[None, :], level=level, method=method).result(0)


@dataclass(frozen=True)
class WeightedMean:
    """Sum over the chosen items of weight x score, with the weights the selector recorded.

    For anchor points the weight of an item is the share of the task it stands for, so the
    estimate is the score the system would get if every item scored like its anchor.

    By default this is a point estimate: the items were chosen by clustering, and no interval
    follows from that.

    assume_srs  Attach an interval anyway, as if the chosen items were independent random draws
                with unequal weights. It is labelled `interval_kind = "assumed"`: nothing
                guarantees its coverage. It exists so that replay can measure how it behaves.

                    estimate    sum_i w_i y_i
                    variance    s_w^2 * sum_i w_i^2 * (1 - n/N)
                    s_w^2       n / (n - 1) * sum_i w_i (y_i - estimate)^2

                With equal weights (w_i = 1/n) this is exactly the interval of a simple random
                sample. `1 / sum_i w_i^2` is reported as the effective sample size.
    interval    "t" (Student-t with n - 1 degrees of freedom) or "z" (normal); used only with
                `assume_srs`. The exact and Wilson intervals need a count of right answers,
                which a weighted estimate does not have.
    fpc         Apply the finite-population correction (1 - n/N).
    """

    assume_srs: bool = False
    interval: Literal["t", "z"] = "t"
    fpc: bool = True

    def __post_init__(self) -> None:
        if self.interval not in ("t", "z"):
            raise ValueError(
                f"unknown interval '{self.interval}'; a weighted mean takes 't' or 'z'"
            )

    def supports(self, selection: Selection) -> bool:
        if len(selection.parts) != 1:
            return False
        weights = selection.parts[0].meta.get("weights")
        return weights is not None and np.shape(weights) == (selection.n,)

    def fit(
        self, selection: Selection, frame: ItemFrame, *, history: ScoreMatrix | None
    ) -> _FittedWeightedMean:
        weights = np.asarray(selection.parts[0].meta["weights"], dtype=np.float64)
        if (weights < 0).any() or not np.isclose(weights.sum(), 1.0, atol=1e-9):
            raise ValueError("weights must be non-negative and sum to 1")
        if self.assume_srs and selection.n < 2:
            raise ValueError("an interval needs at least 2 items")
        return _FittedWeightedMean(selection, weights, self.assume_srs, self.interval, self.fpc)
