"""Two predictors that need no fitting to the system: the item mean, and the IRT model."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from efficient_evals.data.frame import ItemFrame
from efficient_evals.models.irt import IRTModel, IRTSettings, irt_for

from .base import FloatArray, Known, check_observed, need_history

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix


@dataclass(frozen=True)
class _FittedItemMean:
    means: FloatArray
    adaptive: bool = False
    numbers_per_system: int = 0

    def predict(
        self, positions: npt.ArrayLike, scores: npt.ArrayLike, known: Known | None = None
    ) -> FloatArray:
        _, values = check_observed(positions, scores, len(self.means))
        return np.tile(self.means, (len(values), 1))


@dataclass(frozen=True)
class ItemMean:
    """Each item's mean score over the history systems: how easy the item has been.

    It ignores the system's own scores, so every system gets the same predictions. That makes
    it a weak predictor and a useful one: its predictions cannot be fitted to the sample, so
    an estimator that corrects them with a random sample is unbiased without further care.
    """

    def fit(self, frame: ItemFrame, *, history: ScoreMatrix | None) -> _FittedItemMean:
        past = need_history(history, frame, "ItemMean")
        return _FittedItemMean(np.asarray(past.scores.mean(axis=0, dtype=np.float64)))


@dataclass(frozen=True)
class _FittedIRT:
    model: IRTModel
    adaptive: bool = True

    @property
    def numbers_per_system(self) -> int:
        return self.model.dims  # the ability, one number per dimension

    def predict(
        self, positions: npt.ArrayLike, scores: npt.ArrayLike, known: Known | None = None
    ) -> FloatArray:
        where, values = check_observed(positions, scores, len(self.model.item_ids))
        threshold = self.model.info.get("threshold")
        responses = values if threshold is None else (values > threshold).astype(np.float64)
        return self.model.probabilities(self.model.abilities(responses, where))


@dataclass(frozen=True)
class IRTPredictor:
    """The IRT model's chance of a right answer on each item, at the system's fitted ability.

    The item parameters come from the history (see `IRTSettings`); the system's ability is
    fitted by maximum likelihood to its scores on the observed items. This is the prediction
    inside p-IRT and gp-IRT.
    """

    irt: IRTSettings | Mapping[str, Any] | None = field(default_factory=IRTSettings)

    def __post_init__(self) -> None:
        object.__setattr__(self, "irt", IRTSettings.of(self.irt))

    def fit(self, frame: ItemFrame, *, history: ScoreMatrix | None) -> _FittedIRT:
        if history is None:
            raise ValueError("IRTPredictor needs the results of past systems (history)")
        model = irt_for(history, self.irt)
        if model.item_ids != frame.item_ids:
            raise ValueError("the IRT model was fitted on a different item frame")
        return _FittedIRT(model)
