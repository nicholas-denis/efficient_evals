"""Predictors: a system's expected score on every item of a benchmark.

A predictor is not an estimator. It does not say what the system scores on the benchmark, and
it gives no interval. It answers a narrower question: given the results of past systems, and
optionally this system's scores on a few items, what score do we expect from it on each item?
Estimators that combine such predictions with a sample (imputation, PPI and its relatives)
are built on top, and any of them can use any predictor.

Two steps, like an estimator:

    Predictor.fit(frame, history)                -> FittedPredictor     once per history
    FittedPredictor.predict(positions, scores)   -> predictions [system, N]

    positions   the items whose scores the predictor may look at, as positions in the frame
    scores      [system, len(positions)]: each system's scores on those items
    returns     one row per system, one column per item of the frame, each in [0, 1]

The predictions cover every item, the observed ones included. For an observed item the
prediction is the model's fitted value, not the observed score: an estimator that corrects
predictions with residuals needs both.

A third, optional input is `known`: the system's scores on other benchmarks. A predictor that
learns across benchmarks uses it; the others ignore it.

`adaptive` says whether the predictions depend on the system's own scores on this benchmark. A predictor that
is not adaptive (the item mean) gives the same row for every system. For an adaptive one, the
predictions on the items it was shown are fitted to those very scores, which matters to any
estimator that wants an honest residual: either the predictor is shown other items than the
ones being corrected, or the correction is cross-fitted.

A fitted predictor also says how many numbers it fits to one system's answers,
`numbers_per_system`: 2 for the difficulty curve, the number of ability dimensions for IRT,
the rank for the factor model, one coefficient per history system for the score-vector
regressions, 0 for a predictor that is not adaptive. The more numbers, the closer the
predictions on the fitted items are to the scores compared with predictions on new items.
An estimator that fits and corrects on the same answers uses it to decide when to cross-fit.
Absent means 0.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol

import numpy as np
import numpy.typing as npt

from efficient_evals.data.frame import ItemFrame

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]
# what a system is already known to score on other benchmarks: task name -> (positions in
# that task's frame, scores [system, len(positions)]), the systems in the same order
Known = Mapping[str, tuple[npt.ArrayLike, npt.ArrayLike]]


class FittedPredictor(Protocol):
    """A predictor ready to be applied to systems; see the module docstring."""

    @property
    def adaptive(self) -> bool:
        """Whether the predictions use the system's own scores."""
        ...

    def predict(
        self, positions: npt.ArrayLike, scores: npt.ArrayLike, known: Known | None = None
    ) -> FloatArray:
        """Predicted score on every item of the frame, for each system: [system, N].

        `known`, when given, holds the same systems' scores on other benchmarks. Most
        predictors ignore it; one that learns across benchmarks needs it.
        """
        ...


class Predictor(Protocol):
    """Learns from the history whatever it needs to predict a system's item scores."""

    def fit(self, frame: ItemFrame, *, history: ScoreMatrix | None) -> FittedPredictor:
        """Prepare everything that does not depend on the system to be predicted."""
        ...


def check_observed(
    positions: npt.ArrayLike, scores: npt.ArrayLike, n_items: int
) -> tuple[IntArray, FloatArray]:
    """The observed items and scores, checked: positions [n], scores [system, n] in [0, 1]."""
    where = np.asarray(positions, dtype=np.intp).reshape(-1)
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != len(where):
        raise ValueError("scores must be [system, item], one column per position")
    if len(where) and (where.min() < 0 or where.max() >= n_items):
        raise ValueError("a position is outside the frame")
    if len(set(where.tolist())) != len(where):
        raise ValueError("positions must not repeat")
    if not np.isfinite(values).all():
        raise ValueError("an observed item has no score")
    return where, values


def need_history(history: ScoreMatrix | None, frame: ItemFrame, name: str) -> ScoreMatrix:
    """The history, checked to be there, complete and over the frame."""
    if history is None:
        raise ValueError(f"{name} needs the results of past systems (history)")
    if history.frame.item_ids != frame.item_ids:
        raise ValueError("history must be over the same item frame")
    if not history.complete:
        raise ValueError(f"{name} needs history systems with a score on every item")
    return history


def imputed_score(
    predictions: npt.ArrayLike, positions: npt.ArrayLike, scores: npt.ArrayLike
) -> FloatArray:
    """What predictions imply for the benchmark score when the observed items keep their scores.

    (sum of the observed scores + sum of the predictions on the other items) / N, per system.
    This is the simplest use of a predictor, and what p-IRT does with the IRT predictor. It is
    as good as the predictions and has no protection if they are off.
    """
    predicted = np.asarray(predictions, dtype=np.float64)
    where, values = check_observed(positions, scores, predicted.shape[1])
    unseen = np.ones(predicted.shape[1], dtype=bool)
    unseen[where] = False
    total = values.sum(axis=1) + predicted[:, unseen].sum(axis=1)
    return np.asarray(total / predicted.shape[1], dtype=np.float64)
