"""The plain mean of the chosen items' scores, with no interval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from efficient_evals.data.frame import ItemFrame
from efficient_evals.select.base import Selection

from .base import FloatArray, Result, check_scores

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix


@dataclass(frozen=True)
class _FittedMean:
    selection: Selection

    def estimate(self, y: FloatArray, *, level: float = 0.95, method: str = "") -> Result:
        values = check_scores(y, self.selection)
        return Result(
            estimate=float(values.mean()),
            n=self.selection.n,
            N=self.selection.N,
            method=method or "mean",
            details={"design": self.selection.parts[0].design},
        )


@dataclass(frozen=True)
class Mean:
    """Unweighted mean of the scores, reported as a point estimate.

    It handles selections with a single part. For a mixed selection (take-all items plus a
    random sample) an unweighted mean would weight the two groups wrongly, so it refuses.
    """

    def supports(self, selection: Selection) -> bool:
        return len(selection.parts) == 1

    def fit(
        self, selection: Selection, frame: ItemFrame, *, history: ScoreMatrix | None
    ) -> _FittedMean:
        return _FittedMean(selection)
