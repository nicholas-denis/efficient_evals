"""IRT-based anchor points: the selection step of tinyBenchmarks.

Maia Polo et al., "tinyBenchmarks: evaluating LLMs with fewer examples" (ICML 2024), following
`get_anchor` in github.com/felipemaiapolo/efficbench (`selection.py`, the "anchor-irt" method):

1. fit a multidimensional 2PL IRT model on the full results of past systems;
2. represent each item by its fitted parameters: its discriminations and its difficulty;
3. run k-means on those vectors (best of 5 runs); the anchor of a cluster is the item nearest
   its centre, and its weight is the cluster's share of the items.

This is the score-vector version of anchor points with the items' IRT parameters in place of
their raw scores. The part it returns carries the weights (for `WeightedMean`, the paper's
"anchor-weighted" estimate) and the fitted model (for `PIRT` and `GPIRT`).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from efficient_evals.data.frame import ItemFrame
from efficient_evals.models.irt import IRTSettings, irt_for

from .anchors import _part, kmeans_anchors
from .base import Part

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix

IRT_DESIGN = "anchor_points_irt"


@dataclass(frozen=True)
class IRTAnchors:
    """Anchor points chosen by k-means on the items' IRT parameters.

    irt     how the IRT model is fitted (see `IRTSettings`): a mapping in a config, e.g.
            `{dims: 10, systems: 300, cache_dir: data/irt}`. The model is fitted once per
            history and reused for every selection.
    trials  how many k-means runs, keeping the one with the lowest inertia (tinyBenchmarks uses 5)
    """

    irt: IRTSettings | Mapping[str, Any] | None = field(default_factory=IRTSettings)
    trials: int = 5
    needs_history: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "irt", IRTSettings.of(self.irt))
        if self.trials < 1:
            raise ValueError("trials must be at least 1")

    def select(
        self,
        frame: ItemFrame,
        n: int | None,
        *,
        history: ScoreMatrix | None,
        rng: np.random.Generator,
        exclude: Collection[str] | None = None,
    ) -> Part:
        if n is None:
            raise ValueError("IRTAnchors needs the number of items to choose")
        if history is None:
            raise ValueError("IRTAnchors needs the results of past systems (history)")
        available = np.ones(frame.N, dtype=bool)
        if exclude:
            available[frame.positions(list(exclude))] = False
        columns = np.flatnonzero(available)
        if not 1 <= n <= len(columns):
            raise ValueError(f"cannot choose {n} items from a pool of {len(columns)}")
        model = irt_for(history, self.irt)
        features = model.item_features()[columns]
        items, weights, inertia, distinct = kmeans_anchors(features, n, rng, self.trials)
        meta = {"irt": model, "dims": model.dims, "inertia": inertia, "distinct_patterns": distinct}
        return _part(frame, columns, items, weights, IRT_DESIGN, meta)
