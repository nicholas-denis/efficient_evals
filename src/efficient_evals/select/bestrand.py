"""BestRand: keep the random subset that best reproduces the scores of a few probe systems.

Ling et al., "Random Is Almost Enough? Stable and Low-Cost Benchmark Compression via BestRand",
arXiv 2611.00883. Reference code (MIT): https://github.com/George-Ling3/BestRand

The procedure, for a budget of n items:

1. Draw a pool of min(4n, N) items by simple random sampling.
2. For each probe system, compute its mean score on the pool.
3. Draw 128 candidate subsets of n items from the pool, each a simple random sample.
4. Keep the candidate whose probe means are closest to the pool's probe means, by the sum over
   probes of squared differences.

The estimate for a new system is then the plain mean of its scores on the kept subset.

`draw_pool` and `best_of_candidates` follow the reference implementation step for step, so that
with the same random streams they select the same items (see tests/test_bestrand.py).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

from efficient_evals.data.focus import Focus
from efficient_evals.data.frame import ItemFrame

from .base import Part

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix

BESTRAND_DESIGN = "bestrand"
ProbeChoice = Literal["score", "rank", "random"]
IntArray = npt.NDArray[np.intp]
FloatArray = npt.NDArray[np.float64]
_CHUNK_BYTES = 64_000_000  # cap on the temporary [probe, candidate, item] array


def draw_pool(n_items: int, n: int, rng: np.random.Generator, pool_multiplier: int = 4) -> IntArray:
    """Positions of a simple random pool of min(pool_multiplier * n, n_items) items."""
    if not 1 <= n <= n_items:
        raise ValueError(f"cannot choose {n} items from {n_items}")
    if pool_multiplier < 1:
        raise ValueError("pool_multiplier must be at least 1")
    size = min(pool_multiplier * n, n_items)
    return np.asarray(rng.choice(n_items, size, replace=False), dtype=np.intp)


def _means_by_gather(scores: FloatArray, drawn: IntArray) -> FloatArray:
    """Mean score of each probe on each candidate, [probe, candidate], as the reference computes it."""
    n_probes, (count, n) = scores.shape[0], drawn.shape
    out = np.empty((n_probes, count), dtype=np.float64)
    step = max(1, _CHUNK_BYTES // (8 * count * n))
    for start in range(0, n_probes, step):  # probes in chunks, to bound memory
        out[start : start + step] = scores[start : start + step][:, drawn].mean(axis=2)
    return out


def _means_by_product(scores: FloatArray, drawn: IntArray) -> FloatArray:
    """The same means from one matrix product with a 0/1 membership matrix. Much faster."""
    count, n = drawn.shape
    member = np.zeros((count, scores.shape[1]), dtype=np.float64)
    member[np.arange(count)[:, None], drawn] = 1.0
    return np.asarray((scores @ member.T) / n, dtype=np.float64)


def _candidate_means(scores: FloatArray, drawn: IntArray) -> FloatArray:
    """Probe means per candidate, [probe, candidate].

    For whole-number scores (binary correctness) every sum is exact whatever the order of
    additions, so the fast matrix product gives bit-for-bit the reference's result. For graded
    scores the order matters in the last digit, so the reference's own computation is used.
    """
    if np.array_equal(scores, np.rint(scores)):
        return _means_by_product(scores, drawn)
    return _means_by_gather(scores, drawn)


def best_of_candidates(
    pool_scores: npt.ArrayLike,
    n: int,
    rng: np.random.Generator,
    candidates: int = 128,
    *,
    labels: npt.ArrayLike | None = None,
) -> tuple[IntArray, dict[str, Any]]:
    """Choose n columns of `pool_scores` [probe, pool item] whose probe means match the pool's.

    Draws `candidates` simple random subsets of n columns and returns the one with the smallest
    sum over probes of (subset mean - pool mean)^2, as positions within the pool, in the order
    drawn. When the pool has exactly n items there is only one possible subset, so one
    candidate is drawn.

    Exact ties are common at small n. They go to the candidate whose sorted labels come first,
    where `labels` gives one integer per pool item (its position in the frame, as in the
    reference implementation) and defaults to the position within the pool.
    """
    scores = np.asarray(pool_scores, dtype=np.float64)
    if scores.ndim != 2 or min(scores.shape) < 1 or not np.isfinite(scores).all():
        raise ValueError("pool_scores must be a non-empty finite [probe, item] matrix")
    n_probes, pool_size = scores.shape
    if not 1 <= n <= pool_size:
        raise ValueError(f"cannot choose {n} items from a pool of {pool_size}")
    if candidates < 1:
        raise ValueError("candidates must be at least 1")
    count = 1 if pool_size == n else candidates

    target = scores.mean(axis=1)
    drawn = np.stack([rng.choice(pool_size, n, replace=False) for _ in range(count)])
    by_probe = _candidate_means(scores, drawn)
    # Transposing a [probe, candidate] array, as the reference does, keeps the additions in the
    # sum below in the reference's order, so near-ties are resolved the same way.
    means = by_probe.T
    distances = np.square(means - target[None, :]).sum(axis=1)

    tied = np.flatnonzero(distances == distances.min())
    names = np.arange(pool_size) if labels is None else np.asarray(labels)
    if names.shape != (pool_size,):
        raise ValueError("labels must have one entry per pool item")
    winner = min(
        (int(i) for i in tied), key=lambda i: tuple(sorted(int(x) for x in names[drawn[i]]))
    )
    info = {
        "candidates": count,
        "distance": float(distances[winner]),
        "median_distance": float(np.median(distances)),
        "ties": int(len(tied)),
    }
    return np.asarray(drawn[winner], dtype=np.intp), info


def choose_probes(
    history: ScoreMatrix,
    probes: int | None,
    choice: ProbeChoice,
    rng: np.random.Generator,
    focus: Focus | None = None,
) -> IntArray:
    """Rows of the history systems to use as probes.

    score   evenly spaced over the range of full-task scores: the system nearest each of the
            midpoints of `probes` equal-width score bands (what the BestRand paper's data uses)
    rank    evenly spaced over the ranking by full-task score
    random  drawn at random with `rng`
    With `probes` None, or at least as large as the history, every history system is a probe.

    With a `focus`, `choice` is not used: the probes are spaced over the ranking so that each
    stands for an equal share of the focus weight, which puts most of them around the place
    the focus names. With equal weights that is the same as "rank".
    """
    n_systems = history.n_systems
    if probes is None or probes >= n_systems:
        return np.arange(n_systems, dtype=np.intp)
    if probes < 1:
        raise ValueError("probes must be at least 1")
    if focus is not None:
        return history.cached(
            ("bestrand-probes", probes, focus), lambda: _focused(history, probes, focus)
        )
    if choice == "random":
        return np.sort(rng.choice(n_systems, probes, replace=False)).astype(np.intp)
    if choice not in ("score", "rank"):
        raise ValueError(f"unknown probe choice '{choice}'; use 'score', 'rank' or 'random'")
    # these two depend only on the history, so they are worked out once per history
    return history.cached(
        ("bestrand-probes", probes, choice), lambda: _spread(history, probes, choice)
    )


def _focused(history: ScoreMatrix, probes: int, focus: Focus) -> IntArray:
    """Probe rows at the middles of `probes` equal shares of the focus weight along the ranking."""
    n_systems = history.n_systems
    order = np.argsort(history.truth(), kind="stable")
    weights = focus.weights_at(np.arange(n_systems) / max(n_systems - 1, 1))
    reached = np.cumsum(weights) / weights.sum()
    chosen: list[int] = []
    free = np.ones(n_systems, dtype=bool)
    for k in range(probes):
        position = min(int(np.searchsorted(reached, (k + 0.5) / probes)), n_systems - 1)
        while not free[position]:  # never the same system twice
            position = position + 1 if position + 1 < n_systems else int(np.flatnonzero(free)[-1])
        free[position] = False
        chosen.append(int(order[position]))
    return np.asarray(chosen, dtype=np.intp)


def _spread(history: ScoreMatrix, probes: int, choice: ProbeChoice) -> IntArray:
    """Probe rows evenly spaced over the scores ("score") or over the ranking ("rank")."""
    n_systems = history.n_systems
    truth = history.truth()
    order = np.argsort(truth, kind="stable")
    if choice == "rank":
        return order[((np.arange(probes) + 0.5) / probes * n_systems).astype(np.intp)]
    # "score": the system nearest the midpoint of each of `probes` equal-width score bands,
    # never the same system twice
    low, high = float(truth[order[0]]), float(truth[order[-1]])
    chosen: list[int] = []
    free = np.ones(n_systems, dtype=bool)
    for k in range(probes):
        wanted = low + (k + 0.5) / probes * (high - low)
        gaps = np.where(free, np.abs(truth - wanted), np.inf)
        pick = int(np.argmin(gaps))
        free[pick] = False
        chosen.append(pick)
    return np.asarray(chosen, dtype=np.intp)


@dataclass(frozen=True)
class BestRand:
    """Pick the random subset on which a few probe systems score closest to a larger random pool.

    probes           how many history systems to use as probes; None uses them all
    probe_choice     how the probes are picked from the history: "score", "rank" or "random"
    focus            place the probes mostly around a place in the history's ranking, e.g.
                     `{at: 0.95, width: 0.15, floor: 0.1}`; it replaces `probe_choice`
    pool_multiplier  the pool holds this many times n items (at most the whole frame)
    candidates       how many random subsets of the pool are compared

    The chosen items form a take-all part. The choice depends on the random draws and on the
    probes, but the chance of an individual item being chosen is not known, so no design-based
    interval follows from it. Pair it with `Mean` for a point estimate.
    """

    probes: int | None = 5
    probe_choice: ProbeChoice = "score"
    pool_multiplier: int = 4
    candidates: int = 128
    focus: Focus | Mapping[str, Any] | None = None
    needs_history: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "focus", Focus.of(self.focus))
        if self.probe_choice not in ("score", "rank", "random"):
            raise ValueError(
                f"unknown probe choice '{self.probe_choice}'; use 'score', 'rank' or 'random'"
            )
        if self.probes is not None and self.probes < 1:
            raise ValueError("probes must be at least 1")
        if self.pool_multiplier < 1 or self.candidates < 1:
            raise ValueError("pool_multiplier and candidates must be at least 1")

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
            raise ValueError("BestRand needs the number of items to choose")
        if history is None:
            raise ValueError("BestRand needs the results of past systems (history)")
        if not history.complete:
            raise ValueError("BestRand needs history systems with a score on every item")
        available = np.ones(frame.N, dtype=bool)
        if exclude:
            available[frame.positions(list(exclude))] = False
        columns = np.flatnonzero(available)
        if not 1 <= n <= len(columns):
            raise ValueError(f"cannot choose {n} items from a pool of {len(columns)}")

        assert self.focus is None or isinstance(self.focus, Focus)
        rows = choose_probes(history, self.probes, self.probe_choice, rng, self.focus)
        pool = columns[draw_pool(len(columns), n, rng, self.pool_multiplier)]
        pool_scores = np.asarray(history.scores[np.ix_(rows, pool)], dtype=np.float64)
        within, info = best_of_candidates(pool_scores, n, rng, self.candidates, labels=pool)
        chosen = pool[within]
        return Part.take_all(
            [frame.item_ids[j] for j in chosen],
            design=BESTRAND_DESIGN,
            pool_size=len(columns),
            meta={
                **info,
                "candidate_pool": int(len(pool)),
                "probes": [
                    f"{history.systems[i].provider}/{history.systems[i].model}" for i in rows
                ]
                if len(rows) <= 20
                else int(len(rows)),
            },
        )
