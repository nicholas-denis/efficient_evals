"""Item weights: when a task's score is a weighted mean of its items.

By default a system's score on a task is the plain mean over the items. Some benchmarks define
it otherwise. MMLU is often reported as the mean over its 57 subjects of the subject's
accuracy, which gives an item of a small subject more weight than an item of a large one.
tinyBenchmarks calls these balance weights.

Weights are a property of the item frame (`ItemFrame.weights`): they define what is being
estimated. This module builds them from a config entry:

    item_weights: {kind: balance, groups: id_prefix}             # sub-task = id up to the last "/"
    item_weights: {kind: balance, groups: path/to/groups.csv}    # columns: item_id, group
    item_weights: {kind: file, path: path/to/weights.csv}        # columns: item_id, weight
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def balance_weights(groups: Sequence[str]) -> FloatArray:
    """Weights that make every group count equally: N / (number of groups * size of the group).

    With them, the weighted mean over items equals the plain mean of the groups' means.
    They average to 1.
    """
    if len(groups) == 0:
        raise ValueError("no items")
    sizes = Counter(groups)
    scale = len(groups) / len(sizes)
    return np.array([scale / sizes[group] for group in groups], dtype=np.float64)


def groups_from_ids(item_ids: Sequence[str], separator: str = "/") -> list[str]:
    """The sub-task of each item, read from its id: everything before the last separator."""
    groups = []
    for item in item_ids:
        group, found, _ = item.rpartition(separator)
        if not found or not group:
            raise ValueError(
                f"item id {item!r} has no sub-task before '{separator}'; give the groups in a file"
            )
        groups.append(group)
    return groups


def _column(path: Path, item_ids: Sequence[str], column: str) -> list[str]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "item_id" not in rows[0] or column not in rows[0]:
        raise ValueError(f"{path} must be a CSV with the columns item_id and {column}")
    found = {row["item_id"]: row[column] for row in rows}
    missing = [item for item in item_ids if item not in found]
    if missing:
        raise ValueError(f"{path} has no row for {len(missing)} items, e.g. {missing[0]!r}")
    return [found[item] for item in item_ids]


def item_weights(spec: Mapping[str, Any], item_ids: Sequence[str]) -> FloatArray:
    """Weights for the given items from a config entry (see the module docstring)."""
    options = dict(spec)
    kind = options.pop("kind", None)
    if kind == "balance":
        groups = options.pop("groups", "id_prefix")
        separator = options.pop("separator", "/")
        if options:
            raise ValueError(f"unknown keys in item_weights: {sorted(options)}")
        if groups == "id_prefix":
            return balance_weights(groups_from_ids(item_ids, separator))
        return balance_weights(_column(Path(groups), item_ids, "group"))
    if kind == "file":
        path = options.pop("path", None)
        if path is None or options:
            raise ValueError("item_weights of kind 'file' takes exactly one more key: path")
        return np.array([float(value) for value in _column(Path(path), item_ids, "weight")])
    raise ValueError(f"unknown item_weights kind {kind!r}; use 'balance' or 'file'")
