"""Penalised logistic regression for many systems at once, on shared features.

The predictors that regress a system's item scores on features of the items all solve the same
problem: one set of rows (items) and features, and one response per system. Solving them
together is much faster than one system at a time.

For each system s, with responses y_si in [0, 1] and features x_i:

    minimise over (b0, b):   sum_i w_i * logloss( y_si, sigmoid(b0 + x_i . b) )
                             + alpha_s * ( (1 - l1_ratio) / 2 * |b|_2^2  +  l1_ratio * |b|_1 )

The intercept b0 is not penalised. `l1_ratio = 0` is ridge, `1` is the lasso (it sets
coefficients exactly to zero), in between is the elastic net. `alpha` is the strength: it
corresponds to 1 / C in scikit-learn's LogisticRegression.

Method: proximal gradient with momentum (FISTA) and restarts, with one step size for the
intercept and one for the coefficients.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


def sigmoid(z: npt.ArrayLike) -> FloatArray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), dtype=np.float64)


def log_loss(
    y: npt.ArrayLike, p: npt.ArrayLike, weights: npt.ArrayLike | None = None
) -> FloatArray:
    """Mean log-loss of predictions p for responses y, per system (rows)."""
    truth = np.asarray(y, dtype=np.float64)
    chance = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    loss = -(truth * np.log(chance) + (1 - truth) * np.log(1 - chance))
    if weights is None:
        return np.asarray(loss.mean(axis=1))
    w = np.asarray(weights, dtype=np.float64)
    return np.asarray(loss @ w / w.sum())


class LogisticFit:
    """Intercepts [system] and coefficients [system, feature] of fitted models, with the centring."""

    def __init__(self, intercept: FloatArray, coefficients: FloatArray, centre: FloatArray) -> None:
        self.intercept = intercept
        self.coefficients = coefficients
        self.centre = centre  # the features were centred at this point before fitting

    def predict(self, features: npt.ArrayLike) -> FloatArray:
        """Chance of a right answer for each system on rows of `features`: [system, row]."""
        x = np.asarray(features, dtype=np.float64) - self.centre
        return sigmoid(self.intercept[:, None] + self.coefficients @ x.T)


def fit_logistic(
    features: npt.ArrayLike,
    responses: npt.ArrayLike,
    alpha: float | npt.ArrayLike,
    l1_ratio: float = 0.0,
    *,
    weights: npt.ArrayLike | None = None,
    allowed: npt.ArrayLike | None = None,
    start: LogisticFit | None = None,
    max_iter: int = 3000,
    tol: float = 1e-7,
) -> LogisticFit:
    """Fit the models of the module docstring.

    features   [row, feature], shared by all systems
    responses  [system, row]
    alpha      penalty strength: one number, or one per system
    weights    one per row (how much each item counts); all 1 if None
    allowed    [system, feature] of booleans: coefficients a system may use; the others stay 0
    start      a previous fit to start from (used along a path of penalties)
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(responses, dtype=np.float64)
    if y.ndim == 1:
        y = y[None, :]
    if x.ndim != 2 or y.shape[1] != x.shape[0]:
        raise ValueError("responses must be [system, row] with one column per row of features")
    if not 0.0 <= l1_ratio <= 1.0:
        raise ValueError("l1_ratio must lie in [0, 1]")
    n, m = x.shape
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (n,) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be one non-negative number per row, not all zero")
    strength = np.broadcast_to(np.asarray(alpha, dtype=np.float64), (len(y),)).copy()
    if (strength < 0).any():
        raise ValueError("alpha must not be negative")
    mask = None if allowed is None else np.asarray(allowed, dtype=bool)

    centre = w @ x / w.sum()
    xc = x - centre
    scaled = xc * np.sqrt(w)[:, None]
    top = float(np.linalg.norm(scaled, 2)) ** 2 if m and n else 0.0
    step_intercept = 1.0 / max(0.25 * w.sum(), 1e-12)
    step = 1.0 / np.maximum(0.25 * top + strength * (1 - l1_ratio), 1e-12)  # [system]
    shrink = (strength * l1_ratio * step)[:, None]

    level = (y @ w) / w.sum()
    b0 = np.log(np.clip(level, 1e-6, 1 - 1e-6) / (1 - np.clip(level, 1e-6, 1 - 1e-6)))
    b = np.zeros((len(y), m))
    if start is not None:
        # same model at a different centre: shift the intercept accordingly
        b = start.coefficients.copy()
        b0 = start.intercept + b @ (centre - start.centre)
    if mask is not None:
        b = np.where(mask, b, 0.0)
    z0, z, momentum = b0.copy(), b.copy(), 1.0
    for _ in range(max_iter):
        residual = (sigmoid(z0[:, None] + z @ xc.T) - y) * w  # [system, row]
        new_b0 = z0 - step_intercept * residual.sum(axis=1)
        moved = z - step[:, None] * (residual @ xc + (strength * (1 - l1_ratio))[:, None] * z)
        new_b = np.sign(moved) * np.maximum(np.abs(moved) - shrink, 0.0)
        if mask is not None:
            new_b = np.where(mask, new_b, 0.0)
        change = max(float(np.abs(new_b - b).max(initial=0.0)), float(np.abs(new_b0 - b0).max()))
        # restart the momentum when it points against the last move
        uphill = (
            float(((z - new_b) * (new_b - b)).sum() + ((z0 - new_b0) * (new_b0 - b0)).sum()) > 0
        )
        next_momentum = 1.0 if uphill else (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        factor = 0.0 if uphill else (momentum - 1) / next_momentum
        z0 = new_b0 + factor * (new_b0 - b0)
        z = new_b + factor * (new_b - b)
        b0, b, momentum = new_b0, new_b, next_momentum
        if change < tol:
            break
    return LogisticFit(b0, b, centre)


def choose_alpha(
    features: npt.ArrayLike,
    responses: npt.ArrayLike,
    alphas: Sequence[float],
    groups: npt.ArrayLike,
    l1_ratio: float = 0.0,
    *,
    weights: npt.ArrayLike | None = None,
    allowed: npt.ArrayLike | None = None,
    max_iter: int = 3000,
    tol: float = 1e-7,
) -> tuple[FloatArray, FloatArray]:
    """For each system, the penalty strength that predicts held-out groups of rows best.

    groups  one label per row; each group in turn is left out, the model is fitted on the
            others for every strength in `alphas`, and scored by its log-loss on the group
    Returns the chosen strength per system, and the held-out log-loss [system, strength],
    averaged over the groups with equal weight.
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(responses, dtype=np.float64)
    if y.ndim == 1:
        y = y[None, :]
    label = np.asarray(groups)
    names = list(dict.fromkeys(label.tolist()))
    if len(names) < 2:
        raise ValueError("choosing a penalty needs at least two groups of rows")
    grid = sorted((float(a) for a in alphas), reverse=True)  # strongest first, each warm-started
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    loss = np.zeros((len(y), len(grid)))
    for name in names:
        held = label == name
        fit = None
        for g, strength in enumerate(grid):
            fit = fit_logistic(
                x[~held],
                y[:, ~held],
                strength,
                l1_ratio,
                weights=None if w is None else w[~held],
                allowed=allowed,
                start=fit,
                max_iter=max_iter,
                tol=tol,
            )
            loss[:, g] += log_loss(y[:, held], fit.predict(x[held])) / len(names)
    chosen = np.asarray(grid)[loss.argmin(axis=1)]
    order = np.argsort(grid)  # report the losses in increasing order of strength
    return chosen, loss[:, order]
