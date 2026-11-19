"""The item difficulty curve: a system's chance on an item as a function of how easy the item is.

One feature per item: how easy the history systems found it, as the log-odds of its mean score.
Two numbers per system, fitted to its observed items:

    P(system answers item i correctly) = sigmoid( level + slope * easiness_i )

    easiness_i   log( mean_i / (1 - mean_i) ), mean_i the item's mean score in the history
    level        how much stronger (above 0) or weaker the system is than the average history
                 system
    slope        how closely its successes follow item easiness. 1: like the history, shifted.
                 Below 1: it misses some easy items and gets some hard ones

It is a one-dimensional IRT model whose item difficulties are read off the history instead of
fitted. With two parameters it is stable on a handful of items, and for a system stronger than
everything in the history the whole curve shifts up, which is a sensible way to extrapolate.
Its limit: two items the history found equally easy get the same prediction, so it cannot say
that a system is good at one topic and poor at another.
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

from .base import FloatArray, Known, check_observed, need_history
from .logistic import sigmoid

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix


@dataclass(frozen=True)
class _FittedCurve:
    easiness: FloatArray  # [item]
    slope_penalty: float
    level_penalty: float
    adaptive: bool = True
    numbers_per_system: int = 2  # a level and a slope

    def parameters(self, positions: npt.ArrayLike, scores: npt.ArrayLike) -> FloatArray:
        """Each system's (level, slope): [system, 2]."""
        where, values = check_observed(positions, scores, len(self.easiness))
        x = self.easiness[where]
        design = np.column_stack([np.ones(len(x)), x])  # [n, 2]
        centre = np.array([0.0, 1.0])  # no evidence: the average history system
        penalty = np.diag([self.level_penalty, self.slope_penalty])

        def objective(beta: FloatArray) -> FloatArray:  # penalised log-likelihood, per system
            z = beta @ design.T
            d = beta - centre
            fit = (values * z - np.logaddexp(0.0, z)).sum(axis=1)
            out: FloatArray = fit - 0.5 * np.einsum("si,ij,sj->s", d, penalty, d)
            return out

        # Newton steps. The objective is concave, but a full step can overshoot badly for a
        # system that gets nearly every item right (or wrong), and the iteration then never
        # settles. A step that does not improve the objective is halved until it does.
        beta = np.tile(centre, (len(values), 1))
        best = objective(beta)
        for _ in range(100):
            p = sigmoid(beta @ design.T)  # [system, n]
            gradient = (values - p) @ design - (beta - centre) @ penalty
            hessian = np.einsum("sn,ni,nj->sij", p * (1 - p), design, design) + penalty
            step = np.linalg.solve(hessian, gradient[:, :, None])[:, :, 0]
            scale = np.ones(len(beta))
            for _ in range(40):
                trial = beta + scale[:, None] * step
                value = objective(trial)
                worse = value < best - 1e-12
                if not worse.any():
                    break
                scale = np.where(worse, scale / 2, scale)
            accepted = value >= best - 1e-12
            moved = np.where(accepted[:, None], scale[:, None] * step, 0.0)
            beta = beta + moved
            best = np.where(accepted, value, best)
            if float(np.abs(moved).max(initial=0.0)) < 1e-9:
                break
        return beta

    def predict(
        self, positions: npt.ArrayLike, scores: npt.ArrayLike, known: Known | None = None
    ) -> FloatArray:
        beta = self.parameters(positions, scores)
        return sigmoid(beta[:, :1] + beta[:, 1:] * self.easiness[None, :])


@dataclass(frozen=True)
class DifficultyCurve:
    """A two-parameter logistic curve on item easiness, fitted per system; see the module docstring.

    slope_penalty  pulls the slope towards 1 (a system like the history's). 1.0 by default: it
                   matters only when a few items are observed
    level_penalty  pulls the level towards 0, weakly. It keeps the level finite for a system
                   that got every observed item right, or every one wrong
    sources        how many history systems define an item's easiness, drawn with `seed`;
                   None uses all
    focus          draw them mostly from one part of the history's ranking (see `Focus`)
    """

    slope_penalty: float = 1.0
    level_penalty: float = 0.01
    sources: int | None = None
    focus: Focus | Mapping[str, Any] | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "focus", Focus.of(self.focus))
        if self.slope_penalty < 0 or self.level_penalty <= 0:
            raise ValueError(
                "slope_penalty must not be negative and level_penalty must be positive"
            )
        if self.sources is not None and self.sources < 1:
            raise ValueError("sources must be at least 1")

    def fit(self, frame: ItemFrame, *, history: ScoreMatrix | None) -> _FittedCurve:
        past = need_history(history, frame, "DifficultyCurve")
        focus = self.focus
        assert focus is None or isinstance(focus, Focus)
        rows = draw_systems(past, self.sources, np.random.default_rng(self.seed), focus=focus)
        means = np.asarray(past.scores[rows].mean(axis=0, dtype=np.float64))
        edge = 0.5 / len(rows)  # an item every system got right is very easy, not infinitely so
        means = np.clip(means, edge, 1 - edge)
        return _FittedCurve(np.log(means / (1 - means)), self.slope_penalty, self.level_penalty)
