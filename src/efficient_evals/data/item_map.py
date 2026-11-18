"""Item maps: which item of another benchmark definition is the same question as one of ours.

Two definitions of a benchmark (the same dataset run by two harnesses, say) usually name
their items differently. An item map translates this benchmark's item ids into the other
definition's ids, so that results stored under the other definition can be lined up with ours.

    {kind: identity}                         the same ids
    {kind: prefix, prefix: "id"}             theirs = prefix + ours          ("8603" -> "id8603")
    {kind: position, start: 0}               theirs = the position of ours in the benchmark's
                                             own order, counted from `start`  (3rd item -> "2")
    {kind: file, path: map.csv}              a CSV with columns item_id, source_item_id

A map is a claim that two ids are the same question. Check it against the questions' text
wherever the text is available.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def map_items(spec: Mapping[str, Any], item_ids: Sequence[str]) -> list[str | None]:
    """The other definition's id for each of `item_ids`, in order; None where there is none.

    `item_ids` must be the benchmark's full item list in its own order when the map is of
    kind `position`.
    """
    options = dict(spec)
    kind = options.pop("kind", "identity")
    if kind == "identity":
        _no_more(options)
        return list(item_ids)
    if kind == "prefix":
        prefix = str(options.pop("prefix", ""))
        _no_more(options)
        return [prefix + item for item in item_ids]
    if kind == "position":
        start = int(options.pop("start", 0))
        _no_more(options)
        return [str(start + j) for j in range(len(item_ids))]
    if kind == "file":
        path = options.pop("path", None)
        _no_more(options)
        if path is None:
            raise ValueError("an item map of kind 'file' needs a path")
        with Path(path).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or "item_id" not in rows[0] or "source_item_id" not in rows[0]:
            raise ValueError(f"{path} must be a CSV with the columns item_id and source_item_id")
        found = {row["item_id"]: row["source_item_id"] for row in rows}
        return [found.get(item) or None for item in item_ids]
    raise ValueError(f"unknown item map kind {kind!r}; use identity, prefix, position or file")


def _no_more(options: Mapping[str, Any]) -> None:
    if options:
        raise ValueError(f"unknown keys in item map: {sorted(options)}")
