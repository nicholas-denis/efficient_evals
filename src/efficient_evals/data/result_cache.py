"""A cache of item-level evaluation results, with two kinds of storage behind one lookup.

Blocks   dense matrices [system, item] for one (task, context), memory-mapped from disk.
         Imported datasets and completed full runs live here.
Rows     single results in a SQLite table. Live runs append here.

`get` looks in the blocks first, then in the rows. Nothing here imports Inspect: a "runner"
passed to `get_or_run` is any function that evaluates the missing items.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .cache_keys import canonical, scope_hash

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
Runner = Callable[[Sequence[str]], Mapping[str, float]]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scopes (
    scope TEXT PRIMARY KEY, task TEXT NOT NULL, context TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS blocks (
    block TEXT PRIMARY KEY, scope TEXT NOT NULL, n_systems INTEGER NOT NULL,
    n_items INTEGER NOT NULL, has_mask INTEGER NOT NULL, provenance TEXT, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS block_rows (
    scope TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, repeat INTEGER NOT NULL,
    block TEXT NOT NULL, row INTEGER NOT NULL, source TEXT,
    PRIMARY KEY (scope, provider, model, repeat)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS results (
    scope TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, repeat INTEGER NOT NULL,
    item_id TEXT NOT NULL, score REAL NOT NULL, source TEXT, log TEXT, created TEXT NOT NULL,
    PRIMARY KEY (scope, provider, model, repeat, item_id)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS system_meta (
    provider TEXT NOT NULL, model TEXT NOT NULL, meta TEXT NOT NULL,
    PRIMARY KEY (provider, model)) WITHOUT ROWID;
"""


@dataclass(frozen=True)
class SystemKey:
    """The system that was evaluated: who served it, and which model."""

    provider: str
    model: str


@dataclass(frozen=True)
class BlockRow:
    """One row of a block: a system, a repeat index, and where the row came from."""

    system: SystemKey
    repeat: int = 0
    source: str | None = None


@dataclass(frozen=True)
class Lookup:
    """Scores for the requested items, in request order; NaN where the cache has no result."""

    item_ids: tuple[str, ...]
    scores: FloatArray

    @property
    def found(self) -> BoolArray:
        return ~np.isnan(self.scores)

    @property
    def missing(self) -> list[str]:
        return [i for i, ok in zip(self.item_ids, self.found, strict=True) if not ok]

    @property
    def complete(self) -> bool:
        return bool(self.found.all())


class _Block:
    def __init__(self, path: Path, has_mask: bool) -> None:
        self.scores: npt.NDArray[Any] = np.load(path / "scores.npy", mmap_mode="r")
        self.mask: npt.NDArray[Any] | None = (
            np.load(path / "mask.npy", mmap_mode="r") if has_mask else None
        )
        items: list[str] = json.loads((path / "items.json").read_text(encoding="utf-8"))
        self.col = {item: j for j, item in enumerate(items)}

    def read(self, rows: npt.NDArray[np.intp], cols: npt.NDArray[np.intp]) -> FloatArray:
        """Scores for rows x cols as float64, NaN where unobserved."""
        order = np.argsort(rows)  # sorted row access is kinder to a memory map
        out = np.empty((len(rows), len(cols)), dtype=np.float64)
        out[order] = np.asarray(self.scores[rows[order]][:, cols], dtype=np.float64)
        if self.mask is not None:
            seen = np.empty(out.shape, dtype=bool)
            seen[order] = np.asarray(self.mask[rows[order]][:, cols], dtype=bool)
            out[~seen] = np.nan
        return out


class ResultCache:
    """Item-level results on disk under `root`: `cache.db` plus a `blocks/` directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        (self.root / "blocks").mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.root / "cache.db")
        self._db.executescript(_SCHEMA)
        self._db.commit()
        self._open: dict[str, _Block] = {}

    def close(self) -> None:
        self._open.clear()
        self._db.close()

    # ------------------------------------------------------------------ scopes

    def _scope(self, task: str, context: Mapping[str, Any] | None, create: bool = False) -> str:
        scope = scope_hash(task, context)
        if create:
            self._db.execute(
                "INSERT OR IGNORE INTO scopes VALUES (?, ?, ?)", (scope, task, canonical(context))
            )
        return scope

    def scopes(self) -> list[tuple[str, dict[str, Any]]]:
        """Every (task, context) the cache holds results for."""
        rows = self._db.execute("SELECT task, context FROM scopes ORDER BY task, context")
        return [(task, json.loads(ctx)) for task, ctx in rows]

    def systems(self, task: str, context: Mapping[str, Any] | None = None) -> list[SystemKey]:
        """Systems with at least one result for (task, context)."""
        scope = self._scope(task, context)
        rows = self._db.execute(
            "SELECT provider, model FROM block_rows WHERE scope = ? "
            "UNION SELECT provider, model FROM results WHERE scope = ? ORDER BY 1, 2",
            (scope, scope),
        )
        return [SystemKey(p, m) for p, m in rows]

    def items(self, task: str, context: Mapping[str, Any] | None = None) -> list[str]:
        """Every item id with a result for (task, context): block order first, then the rest."""
        scope = self._scope(task, context)
        seen: dict[str, None] = {}
        for (block,) in self._db.execute(
            "SELECT block FROM blocks WHERE scope = ? ORDER BY block", (scope,)
        ):
            seen.update(dict.fromkeys(self._block(block).col))
        for (item,) in self._db.execute(
            "SELECT DISTINCT item_id FROM results WHERE scope = ? ORDER BY item_id", (scope,)
        ):
            seen.setdefault(item, None)
        return list(seen)

    def read_scope(
        self, task: str, context: Mapping[str, Any] | None = None, *, repeat: int = 0
    ) -> tuple[list[SystemKey], list[str], npt.NDArray[Any], BoolArray | None]:
        """All results of (task, context) at one repeat, as a dense matrix.

        Returns systems, item ids, scores [system, item] and a mask of observed cells
        (None when everything is observed). When the scope is one block, scores keep the
        block's own dtype (uint8 for binary data), which matters for large tasks.
        """
        scope = self._scope(task, context)
        blocks = [
            b
            for (b,) in self._db.execute(
                "SELECT block FROM blocks WHERE scope = ? ORDER BY block", (scope,)
            )
        ]
        if len(blocks) == 1 and not self._has_rows(scope, repeat):
            found = self._db.execute(
                "SELECT provider, model, row FROM block_rows "
                "WHERE scope = ? AND repeat = ? ORDER BY row",
                (scope, repeat),
            ).fetchall()
            b = self._block(blocks[0])
            rows = np.array([r[2] for r in found], dtype=np.intp)
            scores: npt.NDArray[Any] = np.asarray(b.scores[rows])
            mask: BoolArray | None = None
            if b.mask is not None:
                mask = np.asarray(b.mask[rows], dtype=bool)
                if bool(mask.all()):
                    mask = None
            return [SystemKey(p, m) for p, m, _ in found], list(b.col), scores, mask

        systems = [
            SystemKey(p, m)
            for p, m in self._db.execute(
                "SELECT provider, model FROM block_rows WHERE scope = ? AND repeat = ? "
                "UNION SELECT provider, model FROM results WHERE scope = ? AND repeat = ? "
                "ORDER BY 1, 2",
                (scope, repeat, scope, repeat),
            )
        ]
        item_ids = self.items(task, context)
        dense = self.get_matrix(task, systems, item_ids, context, repeat=repeat)
        observed = ~np.isnan(dense)
        return (
            systems,
            item_ids,
            np.nan_to_num(dense).astype(np.float32),
            None if bool(observed.all()) else observed,
        )

    # ------------------------------------------------------------------ system metadata

    def set_system_meta(self, meta: Mapping[SystemKey, Mapping[str, Any]]) -> None:
        """Attach descriptive fields (date, family, ...) to systems; new fields are merged in.

        Metadata describes a system for splits and reports. It is not part of any cache key.
        """
        current = self.system_meta(list(meta))
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO system_meta VALUES (?, ?, ?)",
                [
                    (s.provider, s.model, json.dumps({**current.get(s, {}), **dict(fields)}))
                    for s, fields in meta.items()
                ],
            )

    def system_meta(
        self, systems: Sequence[SystemKey] | None = None
    ) -> dict[SystemKey, dict[str, Any]]:
        """Metadata of the given systems (all systems when None); absent systems are left out."""
        rows = self._db.execute("SELECT provider, model, meta FROM system_meta").fetchall()
        everything = {SystemKey(p, m): json.loads(meta) for p, m, meta in rows}
        if systems is None:
            return everything
        return {s: everything[s] for s in systems if s in everything}

    def repeats(
        self, task: str, system: SystemKey, context: Mapping[str, Any] | None = None
    ) -> list[int]:
        """Repeat indices stored for this system under (task, context)."""
        scope = self._scope(task, context)
        args = (scope, system.provider, system.model)
        rows = self._db.execute(
            "SELECT repeat FROM block_rows WHERE scope = ? AND provider = ? AND model = ? "
            "UNION SELECT repeat FROM results WHERE scope = ? AND provider = ? AND model = ? "
            "ORDER BY 1",
            args + args,
        )
        return [int(r[0]) for r in rows]

    # ------------------------------------------------------------------ blocks

    def add_block(
        self,
        task: str,
        context: Mapping[str, Any] | None,
        rows: Sequence[BlockRow],
        item_ids: Sequence[str],
        scores: npt.NDArray[Any],
        mask: npt.NDArray[Any] | None = None,
        *,
        provenance: Mapping[str, Any] | None = None,
        replace_scope: bool = False,
    ) -> str:
        """Store a dense matrix of results for one (task, context). Returns the block id.

        `scores[r, j]` is the score of `rows[r]` on `item_ids[j]`; `mask` marks observed cells.
        With `replace_scope`, existing blocks of this (task, context) are removed first.
        """
        if scores.shape != (len(rows), len(item_ids)):
            raise ValueError(
                f"scores {scores.shape} do not match {len(rows)} rows x {len(item_ids)} items"
            )
        if len(set(item_ids)) != len(item_ids):
            raise ValueError("item ids must be unique")
        keys = [(r.system.provider, r.system.model, r.repeat) for r in rows]
        if len(set(keys)) != len(keys):
            raise ValueError("each (provider, model, repeat) may appear once per block")
        if mask is not None:
            if mask.shape != scores.shape:
                raise ValueError("mask must have the shape of scores")
            if bool(mask.all()):
                mask = None
        seen = scores if mask is None else scores[mask.astype(bool)]
        if seen.size and (not np.isfinite(seen).all() or seen.min() < 0 or seen.max() > 1):
            raise ValueError("observed scores must be finite and in [0, 1]")

        scope = self._scope(task, context, create=True)
        if replace_scope:
            self.remove_scope_blocks(task, context)
        n = self._db.execute("SELECT COUNT(*) FROM blocks WHERE scope = ?", (scope,)).fetchone()[0]
        block = f"{scope}-{int(n):03d}"
        path = self.root / "blocks" / block
        path.mkdir(parents=True, exist_ok=False)
        try:
            np.save(path / "scores.npy", np.ascontiguousarray(scores))
            if mask is not None:
                np.save(path / "mask.npy", np.ascontiguousarray(mask.astype(bool)))
            (path / "items.json").write_text(json.dumps(list(item_ids)), encoding="utf-8")
            with self._db:
                self._db.execute(
                    "INSERT INTO blocks VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        block,
                        scope,
                        len(rows),
                        len(item_ids),
                        int(mask is not None),
                        json.dumps(dict(provenance or {})),
                        _now(),
                    ),
                )
                self._db.executemany(
                    "INSERT INTO block_rows VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (scope, r.system.provider, r.system.model, r.repeat, block, i, r.source)
                        for i, r in enumerate(rows)
                    ],
                )
        except Exception:
            shutil.rmtree(path, ignore_errors=True)
            raise
        return block

    def remove_scope_blocks(self, task: str, context: Mapping[str, Any] | None = None) -> int:
        """Delete every block of (task, context). Row-level results are kept."""
        scope = self._scope(task, context)
        blocks = [
            b for (b,) in self._db.execute("SELECT block FROM blocks WHERE scope = ?", (scope,))
        ]
        with self._db:
            self._db.execute("DELETE FROM block_rows WHERE scope = ?", (scope,))
            self._db.execute("DELETE FROM blocks WHERE scope = ?", (scope,))
        for b in blocks:
            self._open.pop(b, None)
            shutil.rmtree(self.root / "blocks" / b, ignore_errors=True)
        return len(blocks)

    def _block(self, block: str) -> _Block:
        if block not in self._open:
            (has_mask,) = self._db.execute(
                "SELECT has_mask FROM blocks WHERE block = ?", (block,)
            ).fetchone()
            self._open[block] = _Block(self.root / "blocks" / block, bool(has_mask))
        return self._open[block]

    # ------------------------------------------------------------------ lookups

    def get_matrix(
        self,
        task: str,
        systems: Sequence[SystemKey],
        item_ids: Sequence[str],
        context: Mapping[str, Any] | None = None,
        *,
        repeat: int = 0,
    ) -> FloatArray:
        """Scores [system, item] in request order; NaN where the cache has no result."""
        scope = self._scope(task, context)
        out = np.full((len(systems), len(item_ids)), np.nan, dtype=np.float64)
        if not len(systems) or not len(item_ids):
            return out
        where = {s: i for i, s in enumerate(systems)}
        if len(where) != len(systems):
            raise ValueError("systems must be unique")

        by_block: dict[str, list[tuple[int, int]]] = {}
        for provider, model, block, row in self._db.execute(
            "SELECT provider, model, block, row FROM block_rows WHERE scope = ? AND repeat = ?",
            (scope, repeat),
        ):
            i = where.get(SystemKey(provider, model))
            if i is not None:
                by_block.setdefault(block, []).append((i, int(row)))
        for block, pairs in by_block.items():
            b = self._block(block)
            cols = [(j, b.col[item]) for j, item in enumerate(item_ids) if item in b.col]
            if not cols:
                continue
            out_rows = np.array([p[0] for p in pairs], dtype=np.intp)
            blk_rows = np.array([p[1] for p in pairs], dtype=np.intp)
            out_cols = np.array([c[0] for c in cols], dtype=np.intp)
            blk_cols = np.array([c[1] for c in cols], dtype=np.intp)
            out[np.ix_(out_rows, out_cols)] = b.read(blk_rows, blk_cols)

        if np.isnan(out).any() and self._has_rows(scope, repeat):
            col = {item: j for j, item in enumerate(item_ids)}
            for system, i in where.items():
                if not np.isnan(out[i]).any():
                    continue
                for item, score in self._db.execute(
                    "SELECT item_id, score FROM results "
                    "WHERE scope = ? AND provider = ? AND model = ? AND repeat = ?",
                    (scope, system.provider, system.model, repeat),
                ):
                    j = col.get(item)
                    if j is not None and np.isnan(out[i, j]):
                        out[i, j] = float(score)
        return out

    def _has_rows(self, scope: str, repeat: int) -> bool:
        hit = self._db.execute(
            "SELECT 1 FROM results WHERE scope = ? AND repeat = ? LIMIT 1", (scope, repeat)
        ).fetchone()
        return hit is not None

    def get(
        self,
        task: str,
        system: SystemKey,
        item_ids: Sequence[str],
        context: Mapping[str, Any] | None = None,
        *,
        repeat: int = 0,
    ) -> Lookup:
        """Scores of one system on the requested items; see `Lookup.missing` for the gaps."""
        scores = self.get_matrix(task, [system], item_ids, context, repeat=repeat)[0]
        return Lookup(tuple(item_ids), scores)

    # ------------------------------------------------------------------ writes

    def put(
        self,
        task: str,
        system: SystemKey,
        scores: Mapping[str, float],
        context: Mapping[str, Any] | None = None,
        *,
        repeat: int = 0,
        source: str | None = None,
        log: str | None = None,
    ) -> None:
        """Store single results (item id -> score). `log` can point to an Inspect log."""
        for item, score in scores.items():
            if not (0.0 <= float(score) <= 1.0):
                raise ValueError(f"score for {item!r} must be in [0, 1], got {score!r}")
        scope = self._scope(task, context, create=True)
        now = _now()
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (scope, system.provider, system.model, repeat, item, float(s), source, log, now)
                    for item, s in scores.items()
                ],
            )

    def get_or_run(
        self,
        task: str,
        system: SystemKey,
        item_ids: Sequence[str],
        runner: Runner | None,
        context: Mapping[str, Any] | None = None,
        *,
        repeat: int = 0,
        source: str | None = None,
        log: str | None = None,
    ) -> Lookup:
        """Scores for the requested items, calling `runner` only for those not cached.

        `runner` gets the missing item ids and returns their scores, which are stored. If it
        returns scores for only some of them, those are stored and an error is raised.
        Pass `runner=None` for systems that cannot be run (imported results): a miss is an error.
        """
        hit = self.get(task, system, item_ids, context, repeat=repeat)
        if hit.complete:
            return hit
        missing = hit.missing
        if runner is None:
            raise KeyError(
                f"{len(missing)} of {len(item_ids)} items are not cached for "
                f"{system.provider}/{system.model} on {task!r}, and no runner was given"
            )
        new = dict(runner(missing))
        scored = {i: new[i] for i in missing if i in new}
        if scored:  # stored first: a run that fails part-way keeps what it obtained
            self.put(task, system, scored, context, repeat=repeat, source=source, log=log)
        absent = [i for i in missing if i not in new]
        if absent:
            raise RuntimeError(
                f"runner returned no score for {len(absent)} of {len(missing)} items, e.g. "
                f"{absent[:3]}; the {len(scored)} it did return are stored"
            )
        return self.get(task, system, item_ids, context, repeat=repeat)


def _now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
