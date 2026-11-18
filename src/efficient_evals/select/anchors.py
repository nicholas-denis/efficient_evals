"""Anchor points: a few items chosen to stand for clusters of items that behave alike.

Two implementations, selected by name in a config:

AnchorPointsOriginal     kind: anchor_points_original
    Vivek et al., "Anchor Points: Benchmarking Models with Much Fewer Examples" (EACL 2024),
    following the "Anchor Points Weighted" routine of the official code
    (github.com/rvivek3/AnchorPoints, `anchor_points_weighted`):
    1. take a few source systems (10 in the paper);
    2. compute the Pearson correlation between every pair of items across those systems;
    3. run k-medoids on the distance 1 - correlation; the medoids are the anchors;
    4. assign every item to the anchor it is most correlated with; an anchor's weight is its
       cluster's share of the items.

AnchorPointsScoreVector  kind: anchor_points_score_vector
    The "anchor points" baseline of tinyBenchmarks (Maia Polo et al., ICML 2024; function
    `get_anchor_points_weights` in github.com/felipemaiapolo/efficbench):
    1. represent each item by its raw scores on the source systems;
    2. run k-means with Euclidean distance, keeping the best of several runs;
    3. the anchor of a cluster is the item nearest its centre; its weight is the cluster's
       share of the items.

Both give a take-all part with the weights in `meta["weights"]`; pair them with `WeightedMean`.

Differences from the originals, which their data did not force them to face:
- Items with identical scores on the source systems are clustered once, with a count. This
  changes nothing in the result and makes large tasks fast.
- When a budget exceeds the number of distinct score patterns (common with 10 binary source
  systems), every pattern is its own cluster, and the extra anchors are spread over the
  patterns in proportion to their size, sharing the pattern's weight equally.
- The official Anchor Points code solves k-medoids with FasterPAM, which needs the full matrix
  of pairwise distances (1.6 GB for 14,000 items). Here the same objective is minimised by
  alternating assignment and medoid updates (see `clustering.kmedoids_correlation`).
- Items with no variation across the source systems have no correlation with anything. They
  are grouped as described in `clustering.correlation_features`.
- tinyBenchmarks takes the item nearest each centre even if two centres share it. Here a
  second centre takes the next nearest unused item, so that n distinct items are returned.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from efficient_evals.data.focus import Focus
from efficient_evals.data.frame import ItemFrame
from efficient_evals.data.matrix import draw_systems

from .base import Part
from .clustering import correlation_features, kmeans, kmedoids_correlation, unique_rows

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix

ORIGINAL_DESIGN = "anchor_points_original"
SCORE_VECTOR_DESIGN = "anchor_points_score_vector"
FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]


def _source_scores(
    frame: ItemFrame,
    n: int | None,
    history: ScoreMatrix | None,
    sources: int | None,
    rng: np.random.Generator,
    exclude: Collection[str] | None,
    name: str,
    focus: Focus | None = None,
) -> tuple[IntArray, FloatArray, int]:
    """Columns of the items that may be chosen, and their scores [item, source system]."""
    if n is None:
        raise ValueError(f"{name} needs the number of items to choose")
    if history is None:
        raise ValueError(f"{name} needs the results of past systems (history)")
    if not history.complete:
        raise ValueError(f"{name} needs history systems with a score on every item")
    available = np.ones(frame.N, dtype=bool)
    if exclude:
        available[frame.positions(list(exclude))] = False
    columns = np.flatnonzero(available)
    if not 1 <= n <= len(columns):
        raise ValueError(f"cannot choose {n} items from a pool of {len(columns)}")
    # preferred systems are always among them; a focus weights the rest
    rows = draw_systems(history, sources, rng, focus=focus)
    scores = np.asarray(history.scores[np.ix_(rows, columns)], dtype=np.float64).T
    return columns, scores, len(rows)


def _spread(counts: IntArray, n: int) -> IntArray:
    """How many anchors each pattern gets when there are at least as many anchors as patterns.

    Every pattern gets one. The rest go to patterns in proportion to how many further items
    they hold, by the largest-remainder rule, and never more than a pattern has items.
    """
    room = counts - 1
    extra_total = n - len(counts)
    share = extra_total * room / room.sum() if room.sum() > 0 else np.zeros(len(counts))
    extra = np.floor(share).astype(np.intp)
    left = extra_total - int(extra.sum())
    order = np.argsort(-(share - extra), kind="stable")
    order = order[extra[order] < room[order]]
    extra[order[:left]] += 1
    return 1 + extra


def _draw_items(
    anchors_per_pattern: IntArray,
    inverse: IntArray,
    rng: np.random.Generator,
) -> tuple[IntArray, IntArray]:
    """Pick that many distinct items of each pattern at random.

    Returns the items (positions among the available items) and the pattern each came from.
    """
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse, minlength=len(anchors_per_pattern))
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    items: list[int] = []
    patterns: list[int] = []
    for p in np.flatnonzero(anchors_per_pattern):
        members = order[starts[p] : starts[p] + counts[p]]
        take = rng.choice(members, size=int(anchors_per_pattern[p]), replace=False)
        items.extend(int(i) for i in np.sort(take))
        patterns.extend([int(p)] * int(anchors_per_pattern[p]))
    return np.asarray(items, dtype=np.intp), np.asarray(patterns, dtype=np.intp)


def _part(
    frame: ItemFrame,
    columns: IntArray,
    items: IntArray,
    weights: FloatArray,
    design: str,
    meta: dict[str, Any],
) -> Part:
    weights = np.asarray(weights, dtype=np.float64)
    weights.setflags(write=False)
    return Part.take_all(
        [frame.item_ids[j] for j in columns[items]],
        design=design,
        pool_size=len(columns),
        meta={"weights": weights, **meta},
    )


def kmeans_anchors(
    features: FloatArray, n: int, rng: np.random.Generator, trials: int
) -> tuple[IntArray, FloatArray, float, int]:
    """Anchors by k-means on item features, as tinyBenchmarks does for both of its variants.

    Cluster the items into n groups (best of `trials` runs), take the item nearest each
    centre as its anchor, and weight it by its cluster's share of the items. Returns the
    anchors (positions among the rows of `features`), their weights, the mean squared distance
    of an item to its centre, and the number of distinct feature rows.
    """
    total = len(features)
    patterns, inverse, counts = unique_rows(features)
    if n >= len(patterns):  # every distinct row is its own cluster
        per_pattern = _spread(counts, n)
        items, pattern_of = _draw_items(per_pattern, inverse, rng)
        weights = counts[pattern_of] / total / per_pattern[pattern_of]
        return items, weights, 0.0, len(patterns)
    centres, labels, inertia = kmeans(
        patterns, n, rng, weights=counts.astype(np.float64), trials=trials
    )
    cluster_items = np.bincount(labels, weights=counts, minlength=n)
    # the row nearest each centre; a row already used up passes to the next nearest
    room = counts.copy()
    per_pattern = np.zeros(len(patterns), dtype=np.intp)
    cluster_of_slot: list[tuple[int, int]] = []
    patterns_sq = (patterns**2).sum(axis=1)
    for c in range(n):
        distance = patterns_sq - 2.0 * (patterns @ centres[c])
        distance[room == 0] = np.inf
        nearest = int(np.argmin(distance))
        room[nearest] -= 1
        per_pattern[nearest] += 1
        cluster_of_slot.append((nearest, c))
    items, pattern_of = _draw_items(per_pattern, inverse, rng)
    # items come grouped by row; give each the weight of a cluster that chose it
    clusters_by_pattern: dict[int, list[int]] = {}
    for pattern, c in cluster_of_slot:
        clusters_by_pattern.setdefault(pattern, []).append(c)
    weights = (
        np.array([cluster_items[clusters_by_pattern[int(p)].pop(0)] for p in pattern_of]) / total
    )
    return items, weights, inertia / total, len(patterns)


@dataclass(frozen=True)
class AnchorPointsOriginal:
    """Anchor points as in Vivek et al. (2024): k-medoids on 1 - correlation between items.

    sources  how many history systems the correlations are computed over, drawn at random for
             each selection (the paper uses 10); None uses all of them
    trials   how many random starts of the clustering to run, keeping the best (the official
             code uses one)
    focus    draw the source systems mostly from around a place in the history's ranking,
             e.g. `{at: 0.95, width: 0.15, floor: 0.1}`; None draws them evenly
    """

    sources: int | None = 10
    trials: int = 1
    focus: Focus | Mapping[str, Any] | None = None
    needs_history: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "focus", Focus.of(self.focus))
        if self.sources is not None and self.sources < 2:
            raise ValueError("a correlation needs at least 2 source systems")
        if self.trials < 1:
            raise ValueError("trials must be at least 1")

    def _focus(self) -> Focus | None:
        assert self.focus is None or isinstance(self.focus, Focus)
        return self.focus

    def select(
        self,
        frame: ItemFrame,
        n: int | None,
        *,
        history: ScoreMatrix | None,
        rng: np.random.Generator,
        exclude: Collection[str] | None = None,
    ) -> Part:
        columns, scores, used = _source_scores(
            frame, n, history, self.sources, rng, exclude, "AnchorPointsOriginal", self._focus()
        )
        assert n is not None
        if used < 2:
            raise ValueError("a correlation needs at least 2 source systems")
        patterns, inverse, counts = unique_rows(scores)
        meta: dict[str, Any] = {"sources": used, "distinct_patterns": len(patterns)}
        if n >= len(patterns):  # every pattern is its own cluster
            per_pattern = _spread(counts, n)
            items, pattern_of = _draw_items(per_pattern, inverse, rng)
            weights = counts[pattern_of] / len(columns) / per_pattern[pattern_of]
            meta["loss"] = 0.0
        else:
            features = correlation_features(patterns)
            medoids, labels, loss = kmedoids_correlation(
                features, n, rng, weights=counts.astype(np.float64), trials=self.trials
            )
            cluster_items = np.bincount(labels, weights=counts, minlength=n)
            per_pattern = np.zeros(len(patterns), dtype=np.intp)
            per_pattern[medoids] = 1
            items, pattern_of = _draw_items(per_pattern, inverse, rng)
            cluster_of_pattern = np.full(len(patterns), -1, dtype=np.intp)
            cluster_of_pattern[medoids] = np.arange(n)
            weights = cluster_items[cluster_of_pattern[pattern_of]] / len(columns)
            meta["loss"] = loss
        return _part(frame, columns, items, weights, ORIGINAL_DESIGN, meta)


@dataclass(frozen=True)
class AnchorPointsScoreVector:
    """Anchor points as in tinyBenchmarks' baseline: k-means on the items' raw score vectors.

    sources  how many history systems make up each item's score vector, drawn at random for
             each selection; None uses all of them (tinyBenchmarks used all its training
             systems, a few hundred)
    trials   how many k-means runs, keeping the one with the lowest inertia (tinyBenchmarks
             uses 5)
    focus    draw the source systems mostly from around a place in the history's ranking,
             e.g. `{at: 0.95, width: 0.15, floor: 0.1}`; None draws them evenly
    """

    sources: int | None = 300
    trials: int = 5
    focus: Focus | Mapping[str, Any] | None = None
    needs_history: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "focus", Focus.of(self.focus))
        if self.sources is not None and self.sources < 1:
            raise ValueError("sources must be at least 1")
        if self.trials < 1:
            raise ValueError("trials must be at least 1")

    def _focus(self) -> Focus | None:
        assert self.focus is None or isinstance(self.focus, Focus)
        return self.focus

    def select(
        self,
        frame: ItemFrame,
        n: int | None,
        *,
        history: ScoreMatrix | None,
        rng: np.random.Generator,
        exclude: Collection[str] | None = None,
    ) -> Part:
        columns, scores, used = _source_scores(
            frame, n, history, self.sources, rng, exclude, "AnchorPointsScoreVector", self._focus()
        )
        assert n is not None
        items, weights, inertia, distinct = kmeans_anchors(scores, n, rng, self.trials)
        meta = {"sources": used, "distinct_patterns": distinct, "inertia": inertia}
        return _part(frame, columns, items, weights, SCORE_VECTOR_DESIGN, meta)
