"""Simulated score matrices with a known generating model, for tests and method checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .frame import ItemFrame
from .matrix import ScoreMatrix
from .result_cache import SystemKey


@dataclass(frozen=True)
class Simulated:
    """A simulated matrix and the parameters that produced it."""

    matrix: ScoreMatrix
    ability: npt.NDArray[np.float64]  # [system, dims]
    discrimination: npt.NDArray[np.float64]  # [item, dims]
    difficulty: npt.NDArray[np.float64]  # [item]
    probability: npt.NDArray[np.float64]  # [system, item]: chance of a correct answer


def simulate_irt(
    n_systems: int,
    n_items: int,
    *,
    dims: int = 1,
    seed: int = 0,
    ability_sd: float = 1.0,
    discrimination_sd: float = 0.3,
    clusters: int = 0,
) -> Simulated:
    """Binary scores from a (multidimensional) two-parameter logistic model.

    P(correct) = sigmoid(a_i . theta_s - b_i). With `clusters` > 0, items come in groups that
    share a difficulty and a direction, which gives selectors something to find.
    """
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, ability_sd, size=(n_systems, dims))
    if clusters > 0:
        group = rng.integers(0, clusters, size=n_items)
        centre_b = rng.normal(0.0, 1.5, size=clusters)
        centre_a = np.abs(rng.normal(1.0, 0.5, size=(clusters, dims)))
        b = centre_b[group] + rng.normal(0.0, 0.1, size=n_items)
        a = centre_a[group] * rng.lognormal(0.0, 0.05, size=(n_items, dims))
    else:
        b = rng.normal(0.0, 1.0, size=n_items)
        a = rng.lognormal(0.0, discrimination_sd, size=(n_items, dims)) / np.sqrt(dims)
    p = 1.0 / (1.0 + np.exp(-(theta @ a.T - b)))
    scores = (rng.random((n_systems, n_items)) < p).astype(np.uint8)
    systems = tuple(SystemKey("simulated", f"system-{i:05d}") for i in range(n_systems))
    frame = ItemFrame.of(f"item-{j:06d}" for j in range(n_items))
    return Simulated(ScoreMatrix(systems, frame, scores), theta, a, b, p)
