"""Focus: draw history systems mostly from around where the new system is expected to be.

Several methods work on a subset of the history systems: an IRT fit on 300 of them, anchor
points on some source systems, BestRand on a few probes. By default the subset is spread over
the whole history. When the system to be evaluated is known to sit somewhere in particular
(a new frontier model is above everything; a small model is in the middle), the history
systems near that place say more about it than the ones far away.

A focus gives every history system a weight for being drawn:

    r       the system's percentile in the history, by its full score on the benchmark:
            0 for the lowest-scoring system, 1 for the highest
    weight  floor + (1 - floor) * exp( -0.5 * ((r - at) / width)^2 )

    at     where the new system is expected, as such a percentile; 1.0 means at or above the top
    width  how far from `at` the extra weight reaches (a standard deviation, in percentile units)
    floor  the weight every system keeps, relative to 1 at `at`. Above 0, no system is ever
           excluded. A model needs systems of different strength to tell which items separate
           strong from weak, so the floor should not be 0.

In a config: `focus: {at: 0.95, width: 0.15, floor: 0.1}`. Leaving `focus` out is the default
and changes nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Focus:
    """Where in the history's ranking to draw systems from; see the module docstring."""

    at: float
    width: float = 0.15
    floor: float = 0.1

    def __post_init__(self) -> None:
        if not 0.0 <= self.at <= 1.0:
            raise ValueError("focus `at` is a percentile of the history and must lie in [0, 1]")
        if self.width <= 0:
            raise ValueError("focus `width` must be positive")
        if not 0.0 <= self.floor <= 1.0:
            raise ValueError("focus `floor` must lie in [0, 1]")

    @classmethod
    def of(cls, value: Focus | Mapping[str, Any] | None) -> Focus | None:
        """A focus from a config mapping, an existing focus, or None."""
        if value is None or isinstance(value, Focus):
            return value
        return cls(**dict(value))

    def weights(self, scores: npt.ArrayLike) -> FloatArray:
        """The weight of each system, given every system's full score on the benchmark."""
        values = np.asarray(scores, dtype=np.float64)
        return self.weights_at(percentiles(values))

    def weights_at(self, percentile: npt.ArrayLike) -> FloatArray:
        r = np.asarray(percentile, dtype=np.float64)
        bump = np.exp(-0.5 * ((r - self.at) / self.width) ** 2)
        return np.maximum(self.floor + (1.0 - self.floor) * bump, 1e-12)


def percentiles(scores: npt.ArrayLike) -> FloatArray:
    """Each system's position in the ranking by score: 0 for the lowest, 1 for the highest.

    Ties are ranked in the order given, so that the positions are evenly spaced.
    """
    values = np.asarray(scores, dtype=np.float64)
    n = len(values)
    if n == 1:
        return np.array([1.0])
    rank = np.empty(n, dtype=np.float64)
    rank[np.argsort(values, kind="stable")] = np.arange(n)
    return rank / (n - 1)
