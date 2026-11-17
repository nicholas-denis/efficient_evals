"""What an estimator returns, and the interfaces estimators implement."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from efficient_evals.data.frame import ItemFrame
from efficient_evals.select.base import Selection

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix

IntervalKind = Literal["design", "model", "none"]
FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Result:
    """An estimate of a system's mean score over the whole frame.

    interval_kind says what the interval rests on:
      design  valid over the random choice of items, with no modelling assumptions
      model   valid only if a fitted model is right
      none    no interval
    """

    estimate: float
    n: int
    N: int  # noqa: N815 - the population size is written N throughout
    method: str
    interval: tuple[float, float] | None = None
    interval_kind: IntervalKind = "none"
    level: float | None = None
    se: float | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.interval is None) != (self.interval_kind == "none"):
            raise ValueError("interval and interval_kind must agree: both absent, or both given")
        if self.interval is not None:
            if self.level is None or not 0 < self.level < 1:
                raise ValueError("an interval needs a level between 0 and 1")
            if self.interval[0] > self.interval[1]:
                raise ValueError("interval bounds are out of order")


@runtime_checkable
class FittedEstimator(Protocol):
    """An estimator bound to one selection: turns scores on the chosen items into a result."""

    def estimate(self, y: FloatArray, *, level: float = 0.95, method: str = "") -> Result:
        """`y` holds the scores of the chosen items, aligned with the selection's item ids."""
        ...


@runtime_checkable
class Estimator(Protocol):
    """Decides whether it can handle a selection, and prepares to estimate from it."""

    def supports(self, selection: Selection) -> bool:
        """Whether this estimator is valid for the selection. Return False rather than guess."""
        ...

    def fit(
        self, selection: Selection, frame: ItemFrame, *, history: ScoreMatrix | None
    ) -> FittedEstimator:
        """Learn whatever maps scores on the chosen items to the full-frame score."""
        ...


def check_scores(y: npt.ArrayLike, selection: Selection) -> FloatArray:
    """Scores as a float array, checked against the selection: right length, all in [0, 1]."""
    values = np.asarray(y, dtype=np.float64)
    if values.shape != (selection.n,):
        raise ValueError(f"expected {selection.n} scores, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("a chosen item has no score; fill or rerun it before estimating")
    if values.min() < 0 or values.max() > 1:
        raise ValueError("scores must lie in [0, 1]")
    return values
