"""Split systems into history (what a method may learn from) and targets (held out)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from .result_cache import SystemKey

SplitKind = Literal["random", "chronological", "top_score"]


@dataclass(frozen=True)
class Split:
    """History and target systems. They never overlap, and together cover what was split."""

    kind: str
    history: tuple[SystemKey, ...]
    targets: tuple[SystemKey, ...]
    dropped: tuple[SystemKey, ...] = ()  # systems that could not be placed (e.g. no date)


def _n_targets(n: int, targets: int | float) -> int:
    k = int(round(targets * n)) if isinstance(targets, float) else int(targets)
    if not 0 < k < n:
        raise ValueError(f"need between 1 and {n - 1} targets, got {k}")
    return k


def split_systems(
    systems: Sequence[SystemKey],
    *,
    kind: SplitKind = "random",
    targets: int | float = 0.3,
    seed: int = 0,
    meta: Mapping[SystemKey, Mapping[str, Any]] | None = None,
    date_field: str = "date",
    truth: npt.NDArray[np.float64] | None = None,
) -> Split:
    """Choose target systems; the rest are history.

    targets        a count, or a fraction of the systems
    random         targets drawn at random (seeded)
    chronological  the newest systems are targets; needs `meta` with a sortable `date_field`.
                   Systems without a date are dropped.
    top_score      the highest-scoring systems are targets (extrapolation); needs `truth`,
                   aligned with `systems`
    """
    if len(set(systems)) != len(systems):
        raise ValueError("systems must be unique")
    if kind == "random":
        k = _n_targets(len(systems), targets)
        order = np.random.default_rng(seed).permutation(len(systems))
        chosen = set(order[:k].tolist())
        return Split(
            kind,
            tuple(s for i, s in enumerate(systems) if i not in chosen),
            tuple(s for i, s in enumerate(systems) if i in chosen),
        )
    if kind == "chronological":
        if meta is None:
            raise ValueError("a chronological split needs system metadata")
        dated = [s for s in systems if meta.get(s, {}).get(date_field) is not None]
        undated = tuple(s for s in systems if meta.get(s, {}).get(date_field) is None)
        k = _n_targets(len(dated), targets)
        ordered = sorted(dated, key=lambda s: (str(meta[s][date_field]), s.provider, s.model))
        return Split(kind, tuple(ordered[:-k]), tuple(ordered[-k:]), undated)
    if kind == "top_score":
        if truth is None or len(truth) != len(systems):
            raise ValueError("a top_score split needs `truth` aligned with the systems")
        k = _n_targets(len(systems), targets)
        ranked = np.argsort(truth, kind="stable")
        top = set(ranked[-k:].tolist())
        return Split(
            kind,
            tuple(s for i, s in enumerate(systems) if i not in top),
            tuple(s for i, s in enumerate(systems) if i in top),
        )
    raise ValueError(f"unknown split kind {kind!r}")
