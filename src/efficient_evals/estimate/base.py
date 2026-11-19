"""What an estimator returns, and the interfaces estimators implement."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, runtime_checkable

import numpy as np
import numpy.typing as npt

from efficient_evals.data.frame import ItemFrame
from efficient_evals.select.base import Selection

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix

IntervalKind = Literal["design", "model", "assumed", "none"]
FloatArray = npt.NDArray[np.float64]

# Scores computed as averages can leave [0, 1] by rounding (1.0000000000000004 occurs in real
# data). Anything within this distance of the range is accepted as it is.
SCORE_TOLERANCE = 1e-9


class ScoreTypeError(ValueError):
    """The scores are of a type the estimator cannot use, e.g. graded scores where binary are needed."""


class ItemWeightsError(ValueError):
    """A method was asked to estimate a weighted score (a frame with item weights) and cannot."""


@dataclass(frozen=True)
class Interval:
    """One interval for one system, and what it rests on."""

    lower: float
    upper: float
    kind: IntervalKind


@dataclass(frozen=True)
class Bounds:
    """One interval per system: `lower` and `upper` hold one entry each."""

    lower: FloatArray
    upper: FloatArray
    kind: IntervalKind


def interval_names(
    asked: str | Sequence[str] | None, known: Sequence[str]
) -> tuple[tuple[str, ...], bool]:
    """The intervals to compute, and whether they were asked for by name.

    asked  one name (only that interval is computed), several names, or None for every
           interval in `known`
    When the names were asked for, one that cannot be computed is an error. When they were not
    (None), an interval that does not apply to the scores at hand is left out.
    """
    if asked is None:
        return tuple(known), False
    names = (asked,) if isinstance(asked, str) else tuple(asked)
    if not names:
        raise ValueError("name at least one interval, or leave the option out for all of them")
    for name in names:
        if name not in known:
            choices = ", ".join(f"'{k}'" for k in known)
            raise ValueError(f"unknown interval '{name}'; use one or several of {choices}")
    return tuple(dict.fromkeys(names)), True


@dataclass(frozen=True)
class Result:
    """An estimate of a system's mean score over the whole frame.

    interval_kind says what the interval rests on:
      design   valid over the random choice of items, with no modelling assumptions
      model    valid only if a fitted model is right
      assumed  computed as if the items were a simple random sample when they were not;
               nothing guarantees its coverage
      none     no interval

    An estimator may compute several intervals. `interval` is then the first one asked for
    and `intervals` holds all of them by name, each with its own kind.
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
    # every interval the estimator computed, by name; `interval` is the first of them
    intervals: Mapping[str, Interval] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.interval is None) != (self.interval_kind == "none"):
            raise ValueError("interval and interval_kind must agree: both absent, or both given")
        if self.interval is not None:
            if self.level is None or not 0 < self.level < 1:
                raise ValueError("an interval needs a level between 0 and 1")
            if self.interval[0] > self.interval[1]:
                raise ValueError("interval bounds are out of order")


@dataclass(frozen=True)
class Results:
    """Estimates for several systems evaluated on the same selection: one array entry per system.

    Entry i is system i's own estimate, interval and standard error, computed from its scores
    alone. Nothing here is pooled across systems.
    """

    estimate: FloatArray
    n: int
    N: int  # noqa: N815
    method: str
    lower: FloatArray | None = None
    upper: FloatArray | None = None
    interval_kind: IntervalKind = "none"
    level: float | None = None
    se: FloatArray | None = None
    details: Mapping[str, Any] = field(default_factory=dict)
    # every interval the estimator computed, by name; `lower` and `upper` are the first
    intervals: Mapping[str, Bounds] = field(default_factory=dict)

    def __post_init__(self) -> None:
        has_interval = self.lower is not None and self.upper is not None
        if (self.lower is None) != (self.upper is None):
            raise ValueError("give both interval bounds or neither")
        if has_interval != (self.interval_kind != "none"):
            raise ValueError("interval bounds and interval_kind must agree")
        for name in ("lower", "upper", "se"):
            values = getattr(self, name)
            if values is not None and values.shape != self.estimate.shape:
                raise ValueError(f"{name} must have one value per system")
        for name, bounds in self.intervals.items():
            if (
                bounds.lower.shape != self.estimate.shape
                or bounds.upper.shape != self.estimate.shape
            ):
                raise ValueError(f"interval '{name}' must have one value per system")

    def __len__(self) -> int:
        return len(self.estimate)

    def result(self, i: int) -> Result:
        """The result of system i as a single `Result`."""
        interval = None
        if self.lower is not None and self.upper is not None:
            interval = (float(self.lower[i]), float(self.upper[i]))
        se = None if self.se is None or np.isnan(self.se[i]) else float(self.se[i])
        return Result(
            estimate=float(self.estimate[i]),
            n=self.n,
            N=self.N,
            method=self.method,
            interval=interval,
            interval_kind=self.interval_kind,
            level=self.level if interval is not None else None,
            se=se,
            details=self.details,
            intervals={
                name: Interval(float(b.lower[i]), float(b.upper[i]), b.kind)
                for name, b in self.intervals.items()
            },
        )

    @classmethod
    def stack(cls, results: Sequence[Result]) -> Results:
        """Combine single results that came from the same selection and estimator."""
        if not results:
            raise ValueError("nothing to stack")
        first = results[0]
        if any((r.interval is None) != (first.interval is None) for r in results):
            raise ValueError("cannot stack results with and without intervals")
        intervals = [r.interval for r in results if r.interval is not None]
        ses = [np.nan if r.se is None else r.se for r in results]
        return cls(
            estimate=np.array([r.estimate for r in results], dtype=np.float64),
            n=first.n,
            N=first.N,
            method=first.method,
            lower=np.array([lo for lo, _ in intervals]) if intervals else None,
            upper=np.array([hi for _, hi in intervals]) if intervals else None,
            interval_kind=first.interval_kind,
            level=first.level,
            se=None if all(r.se is None for r in results) else np.array(ses, dtype=np.float64),
            details=first.details,
            intervals={
                name: Bounds(
                    np.array([r.intervals[name].lower for r in results], dtype=np.float64),
                    np.array([r.intervals[name].upper for r in results], dtype=np.float64),
                    one.kind,
                )
                for name, one in first.intervals.items()
            },
        )


@runtime_checkable
class FittedEstimator(Protocol):
    """An estimator bound to one selection: turns scores on the chosen items into a result.

    An implementation may also offer `estimate_many(scores, *, level, method) -> Results` for a
    matrix of scores [system, chosen item]. `estimate_many` below uses it when present.
    """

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


def estimate_many(
    fitted: FittedEstimator,
    scores: npt.ArrayLike,
    *,
    level: float = 0.95,
    method: str = "",
    known: Mapping[str, Any] | None = None,
) -> Results:
    """Estimates for several systems at once; `scores` is [system, chosen item].

    Uses the estimator's own `estimate_many` when it has one, and loops over systems otherwise.

    known  the same systems' scores on other benchmarks, {task: (positions, scores)}. It is
           handed to an estimator that says it uses it (`takes_known = True`: one whose
           predictor learns across benchmarks) and ignored by the others.
    """
    matrix = np.asarray(scores, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"expected scores [system, item], got shape {matrix.shape}")
    batch = getattr(fitted, "estimate_many", None)
    if batch is not None:
        if known is not None and getattr(fitted, "takes_known", False):
            return cast(Results, batch(matrix, level=level, method=method, known=known))
        return cast(Results, batch(matrix, level=level, method=method))
    return Results.stack([fitted.estimate(row, level=level, method=method) for row in matrix])


def check_score_matrix(scores: npt.ArrayLike, selection: Selection) -> FloatArray:
    """Scores [system, chosen item] as floats, checked: right width, no gaps, all in [0, 1]."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != selection.n:
        raise ValueError(f"expected {selection.n} scores per system, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("a chosen item has no score; fill or rerun it before estimating")
    if values.size and (values.min() < -SCORE_TOLERANCE or values.max() > 1 + SCORE_TOLERANCE):
        raise ValueError("scores must lie in [0, 1]")
    return values


def check_scores(y: npt.ArrayLike, selection: Selection) -> FloatArray:
    """Scores of one system as a float array, checked against the selection."""
    values = np.asarray(y, dtype=np.float64)
    if values.shape != (selection.n,):
        raise ValueError(f"expected {selection.n} scores, got shape {values.shape}")
    checked: FloatArray = check_score_matrix(values[None, :], selection)[0]
    return checked
