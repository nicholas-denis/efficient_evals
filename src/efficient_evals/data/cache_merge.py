"""Merge several sources of results for one (task, context) into a single block.

Rule, decided per system:
  - if two sources agree on every item they both observed, they are one run: keep one row;
  - otherwise they are different runs: keep both, as repeat 0 and repeat 1 (and so on).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from .result_cache import BlockRow, SystemKey


@dataclass(frozen=True)
class SourceBlock:
    """Results from one source: scores[system, item], with an optional mask of observed cells."""

    name: str
    systems: Sequence[SystemKey]
    item_ids: Sequence[str]
    scores: npt.NDArray[Any]
    mask: npt.NDArray[Any] | None = None


@dataclass
class MergeReport:
    systems: int = 0
    single_source: int = 0  # systems seen in one source only
    identical: int = 0  # systems whose sources agreed everywhere they overlapped
    with_repeats: int = 0  # systems whose sources disagreed, stored as repeats
    disagreement: list[tuple[str, float]] = field(default_factory=list)  # (model, share differing)


@dataclass(frozen=True)
class Merged:
    rows: list[BlockRow]
    item_ids: list[str]
    scores: npt.NDArray[Any]
    mask: npt.NDArray[np.bool_]
    report: MergeReport


def merge_sources(sources: Sequence[SourceBlock]) -> Merged:
    """Combine sources over the union of their items and systems, applying the rule above."""
    item_ids: list[str] = []
    col: dict[str, int] = {}
    for src in sources:
        for item in src.item_ids:
            if item not in col:
                col[item] = len(item_ids)
                item_ids.append(item)
    n_items = len(item_ids)

    # per system: a list of repeats, each (values, observed, source names)
    runs: dict[
        SystemKey, list[tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_], list[str]]]
    ] = {}
    n_sources: dict[SystemKey, int] = {}
    report = MergeReport()
    for src in sources:
        if len(set(src.systems)) != len(src.systems):
            raise ValueError(f"{src.name}: a system appears twice")
        cols = np.array([col[i] for i in src.item_ids], dtype=np.intp)
        for r, system in enumerate(src.systems):
            vals = np.zeros(n_items, dtype=np.float32)
            seen = np.zeros(n_items, dtype=bool)
            vals[cols] = src.scores[r]
            seen[cols] = True if src.mask is None else src.mask[r].astype(bool)
            n_sources[system] = n_sources.get(system, 0) + 1
            existing = runs.setdefault(system, [])
            for run_vals, run_seen, names in existing:
                both = run_seen & seen
                if not both.any() or np.array_equal(run_vals[both], vals[both]):
                    new = seen & ~run_seen  # same run: add whatever this source observed extra
                    run_vals[new] = vals[new]
                    run_seen |= seen
                    names.append(src.name)
                    break
            else:
                if existing:
                    first_vals, first_seen, _ = existing[0]
                    both = first_seen & seen
                    share = float((first_vals[both] != vals[both]).mean())
                    report.disagreement.append((system.model, share))
                existing.append((vals, seen, [src.name]))

    rows: list[BlockRow] = []
    all_vals: list[npt.NDArray[np.float32]] = []
    all_seen: list[npt.NDArray[np.bool_]] = []
    for system, system_runs in runs.items():
        report.systems += 1
        if len(system_runs) > 1:
            report.with_repeats += 1
        elif n_sources[system] > 1:
            report.identical += 1
        else:
            report.single_source += 1
        for repeat, (vals, seen, names) in enumerate(system_runs):
            rows.append(BlockRow(system, repeat, "+".join(names)))
            all_vals.append(vals)
            all_seen.append(seen)

    scores = np.vstack(all_vals) if all_vals else np.zeros((0, n_items), dtype=np.float32)
    mask = np.vstack(all_seen) if all_seen else np.zeros((0, n_items), dtype=bool)
    observed = scores[mask]
    if observed.size and bool(np.isin(observed, (0.0, 1.0)).all()):
        scores = scores.astype(np.uint8)
    return Merged(rows, item_ids, scores, mask, report)
