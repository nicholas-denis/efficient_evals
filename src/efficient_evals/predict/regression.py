"""Score-vector regression: predict a system's item scores from past systems' scores on the item.

Each item is described by the vector of the history systems' scores on it. For a new system
that has been run on n items, a ridge regression is fitted on those n items (features: the
history systems' scores on the item; response: the new system's score on it) and then applied
to every item. One small regression per system; nothing is trained ahead of time.

This is the predictor behind the "AIPW" method of Zhang, Dorner and Hardt, "How Benchmark
Prediction from Fewer Data Misses the Mark" (NeurIPS 2025): `Ridge(alpha=10)` with an intercept.

In survey terms the items are the units, the history scores are auxiliary variables known for
every unit, and the model is fitted on the sample: a regression (GREG-type) working model. Two
consequences, both from the intercept not being penalised:

- on the items it was fitted to, the mean prediction equals the mean observed score, so the
  residuals of the fit sum to zero and tell nothing about the error elsewhere;
- with more history systems than observed items the fit can follow the sample closely. The
  penalty `alpha` is what keeps it from doing so.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from efficient_evals.data.focus import Focus
from efficient_evals.data.frame import ItemFrame
from efficient_evals.data.matrix import draw_systems

from .base import FloatArray, check_observed, need_history

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix


@dataclass(frozen=True)
class _FittedScoreVector:
    features: FloatArray  # [item, source system]
    alpha: float
    clip: bool
    adaptive: bool = True

    def predict(self, positions: npt.ArrayLike, scores: npt.ArrayLike) -> FloatArray:
        where, values = check_observed(positions, scores, len(self.features))
        if len(where) == 0:
            raise ValueError("score-vector regression needs at least one observed item")
        seen = self.features[where]  # [n, M]
        centre = seen.mean(axis=0)
        level = values.mean(axis=1)  # [system]
        seen_c = seen - centre
        # ridge with an unpenalised intercept, in its dual form: an n x n system whatever the
        # number of history systems
        kernel = seen_c @ seen_c.T
        kernel[np.diag_indices_from(kernel)] += self.alpha
        dual = np.linalg.solve(kernel, (values - level[:, None]).T)  # [n, system]
        predictions = ((self.features - centre) @ seen_c.T @ dual).T + level[:, None]
        return np.clip(predictions, 0.0, 1.0) if self.clip else np.asarray(predictions)


@dataclass(frozen=True)
class ScoreVectorRegression:
    """Ridge regression of the system's observed scores on the history systems' scores.

    alpha    the ridge penalty on the coefficients (the intercept is not penalised); 10 in the
             paper. It matters: when the number of sources is near the number of observed
             items, a small penalty lets the fit follow the sample and single items are
             predicted badly. Raise it, or lower `sources`, in that case
    sources  how many history systems to use as features, drawn with `seed`; None uses all
    focus    draw the sources mostly from one part of the history's ranking (see `Focus`)
    clip     keep predictions inside [0, 1] (a linear fit can leave it)
    """

    alpha: float = 10.0
    sources: int | None = None
    focus: Focus | Mapping[str, Any] | None = None
    seed: int = 0
    clip: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "focus", Focus.of(self.focus))
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        if self.sources is not None and self.sources < 1:
            raise ValueError("sources must be at least 1")

    def fit(self, frame: ItemFrame, *, history: ScoreMatrix | None) -> _FittedScoreVector:
        past = need_history(history, frame, "ScoreVectorRegression")
        assert self.focus is None or isinstance(self.focus, Focus)
        rows = draw_systems(past, self.sources, np.random.default_rng(self.seed), focus=self.focus)
        features = np.asarray(past.scores[rows], dtype=np.float64).T
        return _FittedScoreVector(np.ascontiguousarray(features), self.alpha, self.clip)
