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
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

from efficient_evals.data.focus import Focus
from efficient_evals.data.frame import ItemFrame
from efficient_evals.data.matrix import draw_systems

from .base import FloatArray, Known, check_observed, need_history
from .logistic import LogisticFit, choose_alpha, fit_logistic

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix


@dataclass(frozen=True)
class _FittedScoreVector:
    features: FloatArray  # [item, source system]
    alpha: float
    clip: bool
    adaptive: bool = True

    @property
    def numbers_per_system(self) -> int:
        return int(self.features.shape[1])  # one coefficient per history system

    def predict(
        self, positions: npt.ArrayLike, scores: npt.ArrayLike, known: Known | None = None
    ) -> FloatArray:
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


def _source_features(
    history: ScoreMatrix, sources: int | None, focus: Focus | None, seed: int
) -> FloatArray:
    """Each item described by the scores of the drawn history systems on it: [item, source]."""
    rows = draw_systems(history, sources, np.random.default_rng(seed), focus=focus)
    return np.ascontiguousarray(np.asarray(history.scores[rows], dtype=np.float64).T)


@dataclass(frozen=True)
class _FittedLogisticScoreVector:
    features: FloatArray  # [item, source system]
    alpha: float | None  # None: chosen for each system by cross-validation
    alphas: tuple[float, ...]
    l1_ratio: float
    folds: int
    seed: int
    adaptive: bool = True

    @property
    def numbers_per_system(self) -> int:
        return int(self.features.shape[1])  # one coefficient per history system

    def model(self, positions: npt.ArrayLike, scores: npt.ArrayLike) -> LogisticFit:
        """The fitted regressions, one per system."""
        where, values = check_observed(positions, scores, len(self.features))
        if len(where) < 2:
            raise ValueError("logistic score-vector regression needs at least two observed items")
        seen = self.features[where]
        strength: float | FloatArray
        if self.alpha is not None:
            strength = self.alpha
        else:
            folds = min(self.folds, len(where))
            groups = np.random.default_rng(self.seed).permutation(len(where)) % folds
            strength, _ = choose_alpha(seen, values, self.alphas, groups, self.l1_ratio)
        return fit_logistic(seen, values, strength, self.l1_ratio)

    def predict(
        self, positions: npt.ArrayLike, scores: npt.ArrayLike, known: Known | None = None
    ) -> FloatArray:
        return self.model(positions, scores).predict(self.features)


@dataclass(frozen=True)
class LogisticScoreVectorRegression:
    """Logistic regression of the system's observed scores on the history systems' scores.

    The same features as `ScoreVectorRegression`, with a model for the log-odds of a right
    answer:

        P(system answers item i correctly) = sigmoid( b0 + sum_j b_j * x_ij )

    x_ij is history system j's score on item i. Predictions stay inside (0, 1); each history
    system that got the item right multiplies the odds by its own factor. In survey terms it
    is the working model of a logistic regression (GREG-type) estimator.

    penalty   "l2": every history system keeps a small coefficient. "l1" (the lasso): most
              coefficients are exactly zero, so it selects history systems. "elastic_net":
              a mix, set by `l1_ratio`
    alpha     the strength of the penalty, or "cv" (the default) to choose it for each system
              among `alphas` by cross-validation over its observed items. A fixed small value
              over-fits when there are about as many history systems as observed items
    alphas    the strengths tried by "cv"
    folds     folds of the cross-validation
    sources   how many history systems to use as features, drawn with `seed`; None uses all
    focus     draw the sources mostly from one part of the history's ranking (see `Focus`)
    """

    penalty: Literal["l2", "l1", "elastic_net"] = "l2"
    alpha: float | Literal["cv"] = "cv"
    alphas: tuple[float, ...] = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
    l1_ratio: float = 0.5
    folds: int = 5
    sources: int | None = None
    focus: Focus | Mapping[str, Any] | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "focus", Focus.of(self.focus))
        object.__setattr__(self, "alphas", tuple(float(a) for a in self.alphas))
        if self.penalty not in ("l2", "l1", "elastic_net"):
            raise ValueError(f"penalty must be 'l2', 'l1' or 'elastic_net', got '{self.penalty}'")
        if self.alpha != "cv" and (isinstance(self.alpha, str) or self.alpha <= 0):
            raise ValueError("alpha must be a positive number or 'cv'")
        if not self.alphas or min(self.alphas) <= 0:
            raise ValueError("alphas must be positive")
        if not 0 < self.l1_ratio < 1:
            raise ValueError("l1_ratio must lie strictly between 0 and 1")
        if self.folds < 2:
            raise ValueError("folds must be at least 2")
        if self.sources is not None and self.sources < 1:
            raise ValueError("sources must be at least 1")

    @property
    def mix(self) -> float:
        """The share of the penalty that is L1."""
        return {"l2": 0.0, "l1": 1.0, "elastic_net": self.l1_ratio}[self.penalty]

    def fit(self, frame: ItemFrame, *, history: ScoreMatrix | None) -> _FittedLogisticScoreVector:
        past = need_history(history, frame, "LogisticScoreVectorRegression")
        focus = self.focus
        assert focus is None or isinstance(focus, Focus)
        return _FittedLogisticScoreVector(
            _source_features(past, self.sources, focus, self.seed),
            None if self.alpha == "cv" else float(self.alpha),
            self.alphas,
            self.mix,
            self.folds,
            self.seed,
        )
