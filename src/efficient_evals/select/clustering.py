"""Clustering of items for anchor-point selection: weighted k-means and correlation k-medoids.

Both work on *distinct* rows with a weight per row (how many items share that row), which is
equivalent to clustering every item and much faster when many items look alike.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy import sparse

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]


def unique_rows(rows: npt.ArrayLike) -> tuple[FloatArray, IntArray, IntArray]:
    """Distinct rows of a matrix, which distinct row each row is, and how often each occurs."""
    matrix = np.ascontiguousarray(np.asarray(rows, dtype=np.float64))
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("need a non-empty matrix with one row per item")
    patterns, inverse, counts = np.unique(matrix, axis=0, return_inverse=True, return_counts=True)
    return patterns, np.asarray(inverse, dtype=np.intp).ravel(), np.asarray(counts, dtype=np.intp)


def _group_sums(labels: IntArray, weights: FloatArray, points: FloatArray, k: int) -> FloatArray:
    """Weighted sum of the points of each group: [k, d]."""
    membership = sparse.csr_matrix(
        (weights, (labels, np.arange(len(labels)))), shape=(k, len(labels))
    )
    return np.asarray(membership @ points, dtype=np.float64)


# ---------------------------------------------------------------------------- k-means


def _squared_distances(
    points: FloatArray, centres: FloatArray, points_sq: FloatArray
) -> FloatArray:
    d = points_sq[:, None] - 2.0 * (points @ centres.T) + (centres**2).sum(axis=1)[None, :]
    np.maximum(d, 0.0, out=d)
    return d


def _seed_centres(
    points: FloatArray,
    k: int,
    weights: FloatArray,
    rng: np.random.Generator,
    points_sq: FloatArray,
) -> FloatArray:
    """k-means++ seeding: each new centre is drawn with chance proportional to weight x distance^2."""
    total = weights.sum()

    def distance_to(centre: FloatArray) -> FloatArray:
        d = points_sq - 2.0 * (points @ centre) + float(centre @ centre)
        return np.asarray(np.maximum(d, 0.0), dtype=np.float64)

    centres = np.empty((k, points.shape[1]), dtype=np.float64)
    centres[0] = points[rng.choice(len(points), p=weights / total)]
    nearest = distance_to(centres[0])
    for j in range(1, k):
        chance = weights * nearest
        mass = chance.sum()
        pick = rng.choice(len(points), p=chance / mass if mass > 0 else weights / total)
        centres[j] = points[pick]
        nearest = np.minimum(nearest, distance_to(centres[j]))
    return centres


def kmeans(
    points: npt.ArrayLike,
    k: int,
    rng: np.random.Generator,
    *,
    weights: npt.ArrayLike | None = None,
    trials: int = 1,
    max_iter: int = 100,
    tol: float = 1e-4,
) -> tuple[FloatArray, IntArray, float]:
    """Weighted k-means (k-means++ seeding, Lloyd iterations); the best of `trials` runs.

    A run stops when no point changes cluster, when the inertia improves by less than `tol`
    (relative), or after `max_iter` iterations. Returns the centres [k, d], each point's
    cluster, and the inertia: the weighted sum of squared distances from each point to its
    centre.
    """
    x = np.ascontiguousarray(np.asarray(points, dtype=np.float64))
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=np.float64)
    if not 1 <= k <= len(x):
        raise ValueError(f"cannot form {k} clusters from {len(x)} distinct points")
    if trials < 1:
        raise ValueError("trials must be at least 1")
    everyone = np.arange(len(x))
    x_sq = (x**2).sum(axis=1)
    best: tuple[FloatArray, IntArray, float] | None = None
    for _ in range(trials):
        centres = _seed_centres(x, k, w, rng, x_sq)
        labels = np.full(len(x), -1, dtype=np.intp)
        previous = np.inf
        for _ in range(max_iter):
            distances = _squared_distances(x, centres, x_sq)
            new_labels = distances.argmin(axis=1)
            nearest = distances[everyone, new_labels]
            size = np.bincount(new_labels, minlength=k)
            while (size == 0).any():  # give an empty cluster the worst-served point that can move
                empty = int(np.flatnonzero(size == 0)[0])
                movable = np.where(size[new_labels] > 1, w * nearest, -1.0)
                far = int(np.argmax(movable))
                size[new_labels[far]] -= 1
                new_labels[far], nearest[far] = empty, 0.0
                size[empty] = 1
            inertia = float((w * nearest).sum())
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            centres = (
                _group_sums(labels, w, x, k) / np.bincount(labels, weights=w, minlength=k)[:, None]
            )
            if previous - inertia <= tol * max(inertia, 1e-300):
                break
            previous = inertia
        distances = _squared_distances(x, centres, x_sq)
        labels = distances.argmin(axis=1)
        inertia = float((w * distances[everyone, labels]).sum())
        if best is None or inertia < best[2]:
            best = (centres, labels.astype(np.intp), inertia)
    assert best is not None
    return best


# ---------------------------------------------------------------------------- correlation


def correlation_features(rows: npt.ArrayLike) -> FloatArray:
    """Rows rescaled so that the inner product of two rows is their Pearson correlation.

    Each row is centred and scaled to unit length, so row_i . row_j = corr(i, j) and the
    squared Euclidean distance between two rows is 2 (1 - corr).

    A row with no variation has no correlation with anything. Such rows are given two extra
    coordinates: rows that are constant and high (mean >= 0.5) count as perfectly correlated
    with each other, likewise rows that are constant and low, and both kinds as uncorrelated
    with every other row. For binary scores these are the items every source system got right,
    and the items every source system got wrong.
    """
    x = np.asarray(rows, dtype=np.float64)
    means = x.mean(axis=1)
    centred = x - means[:, None]
    norms = np.sqrt((centred**2).sum(axis=1))
    varying = norms > 1e-12
    out = np.zeros((len(x), x.shape[1] + 2), dtype=np.float64)
    out[varying, : x.shape[1]] = centred[varying] / norms[varying, None]
    out[~varying & (means >= 0.5), x.shape[1]] = 1.0
    out[~varying & (means < 0.5), x.shape[1] + 1] = 1.0
    return out


_BEYOND = 4.0  # larger than any distance 1 - correlation, which is at most 2


def _two_nearest(distances: FloatArray) -> tuple[FloatArray, IntArray, FloatArray, IntArray]:
    """For each row: distance to and index of the nearest column, and of the second nearest."""
    rows = np.arange(len(distances))
    if distances.shape[1] == 1:
        nearest = np.zeros(len(distances), dtype=np.intp)
        far = np.full(len(distances), _BEYOND)  # no second medoid: further than any point
        return distances[:, 0].copy(), nearest, far, nearest.copy()
    two = np.argpartition(distances, 1, axis=1)[:, :2]
    first, second = distances[rows, two[:, 0]], distances[rows, two[:, 1]]
    swap = second < first
    nearest = np.where(swap, two[:, 1], two[:, 0]).astype(np.intp)
    other = np.where(swap, two[:, 0], two[:, 1]).astype(np.intp)
    return np.minimum(first, second), nearest, np.maximum(first, second), other


def kmedoids_correlation(
    features: npt.ArrayLike,
    k: int,
    rng: np.random.Generator,
    *,
    weights: npt.ArrayLike | None = None,
    trials: int = 1,
    max_passes: int = 200,
    chunk: int = 64,
) -> tuple[IntArray, IntArray, float]:
    """k-medoids on the distance 1 - correlation, for rows prepared by `correlation_features`.

    Minimises the weighted sum over points of (1 - correlation with the nearest medoid), by
    the swap search of PAM: starting from k random points, it repeatedly replaces a medoid by
    a non-medoid whenever that lowers the objective, until no single swap helps. The change
    in the objective for every (medoid, candidate) pair is computed with the bookkeeping of
    FasterPAM (Schubert and Rousseeuw, 2021), which needs each point's nearest and second
    nearest medoid. Candidates are scored `chunk` at a time and the best swap of a chunk is
    applied at once.

    The distances are computed from the feature rows as they are needed (1 - row_i . row_j),
    so the full matrix of pairwise distances is never stored.

    Returns the medoids (row indices), each point's cluster (the medoid it is most correlated
    with), and the mean distance to the nearest medoid. The best of `trials` runs is kept.
    """
    z = np.ascontiguousarray(np.asarray(features, dtype=np.float64))
    w = np.ones(len(z)) if weights is None else np.asarray(weights, dtype=np.float64)
    n_points = len(z)
    if not 1 <= k <= n_points:
        raise ValueError(f"cannot choose {k} medoids from {n_points} distinct points")
    if trials < 1:
        raise ValueError("trials must be at least 1")
    everyone = np.arange(n_points)
    best: tuple[IntArray, IntArray, float] | None = None
    for _ in range(trials):
        medoids = rng.choice(n_points, size=k, replace=False, p=w / w.sum()).astype(np.intp)
        is_medoid = np.zeros(n_points, dtype=bool)
        is_medoid[medoids] = True
        near, near_at, second, second_at = _two_nearest(1.0 - z @ z[medoids].T)
        for _ in range(max_passes if k < n_points else 0):
            swapped = False
            for start in range(0, n_points, chunk):
                candidates = everyone[start : start + chunk]
                candidates = candidates[~is_medoid[candidates]]
                if len(candidates) == 0:
                    continue
                to_candidate = 1.0 - z @ z[candidates].T  # [point, candidate]
                closer = to_candidate < near[:, None]
                # change if the candidate is added and nothing removed
                gain = (w[:, None] * np.where(closer, to_candidate - near[:, None], 0.0)).sum(
                    axis=0
                )
                # change if a medoid is removed: its points fall back to their second nearest
                removal = np.bincount(near_at, weights=w * (second - near), minlength=k)
                # correction for points whose own medoid is the one removed
                fix = np.where(
                    closer,
                    (near - second)[:, None],
                    np.where(to_candidate < second[:, None], to_candidate - second[:, None], 0.0),
                )
                change = removal[:, None] + _group_sums(near_at, w, fix, k) + gain[None, :]
                which = np.unravel_index(int(np.argmin(change)), change.shape)
                if change[which] >= -1e-12:
                    continue
                out, new = int(which[0]), int(candidates[which[1]])
                is_medoid[medoids[out]], is_medoid[new] = False, True
                medoids[out] = new
                swapped = True
                to_new = to_candidate[:, which[1]]
                redo = (near_at == out) | (second_at == out)
                keep = ~redo
                # points that keep both their medoids: the new one may slot in first or second
                first = keep & (to_new < near)
                middle = keep & ~first & (to_new < second)
                second[first], second_at[first] = near[first], near_at[first]
                near[first], near_at[first] = to_new[first], out
                second[middle], second_at[middle] = to_new[middle], out
                # points that lost their nearest or second nearest medoid: look again
                if redo.any():
                    near[redo], near_at[redo], second[redo], second_at[redo] = _two_nearest(
                        1.0 - z[redo] @ z[medoids].T
                    )
            if not swapped:
                break
        similarity = z @ z[medoids].T
        labels = similarity.argmax(axis=1)
        labels[medoids] = np.arange(k)  # a medoid always belongs to its own cluster
        loss = float((w * (1.0 - similarity[everyone, labels])).sum() / w.sum())
        if best is None or loss < best[2]:
            best = (medoids.copy(), labels.astype(np.intp), loss)
    assert best is not None
    return best
