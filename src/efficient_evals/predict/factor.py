"""A logistic factor model: every system and every item gets a vector; their product predicts.

    P(system m answers item i correctly) = sigmoid( u_m . v_i )

    u_m   the system's vector, k numbers      v_i   the item's vector, k numbers

This is the model of Wu, Nair and Candes, "Efficient Evaluation of LLM Performance with
Statistical Guarantees" (arXiv 2601.20251). It is a multidimensional 2PL IRT model without
intercepts.

Fitting on the history, as in the paper's code: all vectors start at random; the loss is the
mean cross-entropy between the predicted chances and the history's scores; AdamW with weight
decay on both sets of vectors, learning rate 0.01, 2,000 full-batch steps.

A new system: the item vectors are frozen. Its vector gets a Gaussian prior, the mean and
covariance of the history systems' vectors, and is then updated with its answers. Two ways:

    map         the vector that maximises prior x likelihood of all its answers (Newton's
                method). It does not depend on the order of the answers. The default.
    sequential  one answer at a time, each with a single Newton step from the current vector
                and a rank-one update of its covariance, in the order the answers are given.
                This is the paper's update, designed for choosing the next question on the fly.

Needs PyTorch for the fit (the `irt` extra brings it).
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

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix


def _sigmoid(z: FloatArray) -> FloatArray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), dtype=np.float64)


def fit_factors(
    scores: npt.ArrayLike,
    rank: int,
    *,
    weight_decay: float = 1e-2,
    lr: float = 1e-2,
    steps: int = 2000,
    seed: int = 0,
) -> tuple[FloatArray, FloatArray]:
    """Fit the factor model to scores [system, item]: system vectors [system, k], item vectors [item, k]."""
    try:
        import torch
    except ImportError as problem:  # pragma: no cover - depends on the environment
        raise ImportError(
            'the factor model needs PyTorch: install the extra with `pip install -e ".[irt]"`'
        ) from problem

    y = torch.as_tensor(np.asarray(scores, dtype=np.float32))
    generator = torch.Generator().manual_seed(seed)
    systems = torch.randn(y.shape[0], rank, generator=generator, requires_grad=True)
    items = torch.randn(y.shape[1], rank, generator=generator, requires_grad=True)
    optimiser = torch.optim.AdamW([systems, items], lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(systems @ items.T, y)
        loss.backward()  # type: ignore[no-untyped-call]
        optimiser.step()
    return (
        systems.detach().numpy().astype(np.float64),
        items.detach().numpy().astype(np.float64),
    )


@dataclass(frozen=True)
class _FittedFactorModel:
    items: FloatArray  # [item, k]
    prior_mean: FloatArray  # [k]
    prior_covariance: FloatArray  # [k, k]
    inference: str
    adaptive: bool = True

    def vectors(self, positions: npt.ArrayLike, scores: npt.ArrayLike) -> FloatArray:
        """Each system's vector given its answers: [system, k]."""
        where, values = check_observed(positions, scores, len(self.items))
        seen = self.items[where]  # [n, k]
        if self.inference == "sequential":
            return self._sequential(seen, values)
        return self._map(seen, values)

    def _map(self, seen: FloatArray, values: FloatArray) -> FloatArray:
        precision = np.linalg.inv(self.prior_covariance)
        u = np.tile(self.prior_mean, (len(values), 1))  # [system, k]
        for _ in range(50):
            p = _sigmoid(u @ seen.T)  # [system, n]
            gradient = (values - p) @ seen - (u - self.prior_mean) @ precision
            hessian = np.einsum("sn,nk,nl->skl", p * (1 - p), seen, seen) + precision
            step = np.linalg.solve(hessian, gradient[:, :, None])[:, :, 0]
            u = u + step
            if float(np.abs(step).max()) < 1e-8:
                break
        return u

    def _sequential(self, seen: FloatArray, values: FloatArray) -> FloatArray:
        u = np.tile(self.prior_mean, (len(values), 1))
        covariance = np.tile(self.prior_covariance, (len(values), 1, 1))  # [system, k, k]
        for j, v in enumerate(seen):
            p = _sigmoid(u @ v)  # [system]
            w = p * (1 - p)
            cv = covariance @ v  # [system, k]
            covariance = covariance - (w / (1 + w * (cv @ v)))[:, None, None] * (
                cv[:, :, None] * cv[:, None, :]
            )
            u = u + (values[:, j] - p)[:, None] * (covariance @ v)
        return u

    def predict(
        self, positions: npt.ArrayLike, scores: npt.ArrayLike, known: Known | None = None
    ) -> FloatArray:
        return _sigmoid(self.vectors(positions, scores) @ self.items.T)


@dataclass(frozen=True)
class FactorModel:
    """The logistic factor model of Wu, Nair and Candes as a predictor; see the module docstring.

    rank          k, the length of the vectors (the paper chooses among 8, 16, 32, 64)
    weight_decay  AdamW's weight decay, which plays the part of the penalty
    lr, steps     AdamW's learning rate and the number of full-batch steps
    systems       how many history systems to fit on, drawn with `seed`; None uses all
    focus         draw those systems mostly from one part of the history's ranking
    inference     "map" or "sequential": how a new system's vector is updated with its answers
    seed          seed of the fit and of the draw of systems
    """

    rank: int = 16
    weight_decay: float = 1e-2
    lr: float = 1e-2
    steps: int = 2000
    systems: int | None = None
    focus: Focus | Mapping[str, Any] | None = None
    inference: Literal["map", "sequential"] = "map"
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "focus", Focus.of(self.focus))
        if self.rank < 1 or self.steps < 1 or self.lr <= 0 or self.weight_decay < 0:
            raise ValueError(
                "rank and steps must be at least 1, lr positive, weight_decay not negative"
            )
        if self.inference not in ("map", "sequential"):
            raise ValueError(f"inference must be 'map' or 'sequential', got '{self.inference}'")

    def fit(self, frame: ItemFrame, *, history: ScoreMatrix | None) -> _FittedFactorModel:
        past = need_history(history, frame, "FactorModel")
        focus = self.focus
        assert focus is None or isinstance(focus, Focus)
        key = (
            "factor-model",
            self.rank,
            self.weight_decay,
            self.lr,
            self.steps,
            self.systems,
            self.focus,
            self.seed,
        )

        def fit() -> tuple[FloatArray, FloatArray, FloatArray]:
            rows = draw_systems(past, self.systems, np.random.default_rng(self.seed), focus=focus)
            systems, items = fit_factors(
                past.scores[rows],
                self.rank,
                weight_decay=self.weight_decay,
                lr=self.lr,
                steps=self.steps,
                seed=self.seed,
            )
            covariance = np.atleast_2d(np.cov(systems.T)) + 1e-6 * np.eye(self.rank)
            return items, systems.mean(axis=0), covariance

        items, mean, covariance = past.cached(key, fit)  # one fit per history and settings
        return _FittedFactorModel(items, mean, covariance, self.inference)
