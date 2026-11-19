"""Shared helpers for the fetch scripts: downloads, hashing, and the on-disk format v0.

Format v0, one directory per benchmark:
    scores.npz        array `scores` [system, item]: uint8 if every score is 0 or 1, else float32;
                      optional boolean array `mask` (True = observed) when some cells are missing
    items.parquet     item_id (unique, order = matrix columns) plus optional columns
    systems.parquet   system_id (unique, order = matrix rows) plus optional columns
    meta.json         benchmark, source, sizes, score type and meaning, licence, checksums
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FORMAT = "v0"
USER_AGENT = {"User-Agent": "efficient-evals-fetch"}


def data_root(arg: str | None = None) -> Path:
    """Where data lives: --out, else $EFFICIENT_EVALS_DATA, else <repo>/data."""
    if arg:
        return Path(arg)
    env = os.environ.get("EFFICIENT_EVALS_DATA")
    return Path(env) if env else Path(__file__).resolve().parents[1] / "data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_hash(text: str) -> str:
    """Stable id for an item's text: sha256 of the whitespace-normalised text, first 16 hex digits."""
    return hashlib.sha256(re.sub(r"\s+", " ", text).strip().encode("utf-8")).hexdigest()[:16]


def http_get(url: str, timeout: int = 180, retries: int = 4) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=USER_AGENT)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as ex:  # noqa: BLE001 - retried, then re-raised
            last = ex
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {last}")


def download(url: str, dest: Path, sha256: str | None = None) -> Path:
    """Download to dest unless it is already there (and matches sha256, when given)."""
    if dest.exists() and (sha256 is None or sha256_file(dest) == sha256):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(http_get(url))
    if sha256 is not None and sha256_file(part) != sha256:
        part.unlink()
        raise RuntimeError(f"checksum mismatch for {url}")
    part.replace(dest)
    return dest


def write_v0(
    out_dir: Path,
    scores: np.ndarray,
    items: pd.DataFrame,
    systems: pd.DataFrame,
    meta: dict[str, Any],
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Validate and write one benchmark in format v0. Returns the meta that was written."""
    n_sys, n_items = scores.shape
    if len(systems) != n_sys or len(items) != n_items:
        raise ValueError(
            f"shape mismatch: scores {scores.shape}, systems {len(systems)}, items {len(items)}"
        )
    for frame, col in ((items, "item_id"), (systems, "system_id")):
        if frame[col].isna().any() or frame[col].duplicated().any():
            raise ValueError(f"{col} must be present and unique")
    items = items.assign(item_id=items["item_id"].astype(str))
    systems = systems.assign(system_id=systems["system_id"].astype(str))

    observed = np.ones(scores.shape, dtype=bool) if mask is None else mask.astype(bool)
    vals = np.asarray(scores, dtype=np.float64)
    seen = vals[observed]
    tol = 1e-9  # some sources carry floating-point rounding, e.g. 1.0000000000000004
    if not np.isfinite(seen).all() or seen.min() < -tol or seen.max() > 1 + tol:
        raise ValueError("observed scores must be finite and in [0, 1]")
    vals = np.clip(vals, 0.0, 1.0)
    seen = vals[observed]
    binary = bool(np.isin(seen, (0.0, 1.0)).all())
    stored = np.where(observed, vals, 0).astype(np.uint8 if binary else np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {"scores": stored}
    if not observed.all():
        arrays["mask"] = observed
    np.savez_compressed(out_dir / "scores.npz", **arrays)
    items.to_parquet(out_dir / "items.parquet", index=False)
    systems.to_parquet(out_dir / "systems.parquet", index=False)

    row_means = np.where(observed, vals, np.nan)
    with np.errstate(invalid="ignore"):
        sys_mean = np.nanmean(row_means, axis=1)
    full = {
        "format": FORMAT,
        **meta,
        "n_systems": int(n_sys),
        "n_items": int(n_items),
        "score_type": "binary" if binary else "continuous",
        "dtype": str(stored.dtype),
        "observed_fraction": float(observed.mean()),
        "system_mean_min": float(np.nanmin(sys_mean)),
        "system_mean_median": float(np.nanmedian(sys_mean)),
        "system_mean_max": float(np.nanmax(sys_mean)),
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": {
            f: sha256_file(out_dir / f) for f in ("scores.npz", "items.parquet", "systems.parquet")
        },
    }
    (out_dir / "meta.json").write_text(
        json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return full


def read_v0(
    path: Path,
) -> tuple[np.ndarray, np.ndarray | None, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Read one benchmark in format v0: scores, mask (or None), items, systems, meta."""
    with np.load(path / "scores.npz") as z:
        scores = z["scores"]
        mask = z["mask"] if "mask" in z.files else None
    items = pd.read_parquet(path / "items.parquet")
    systems = pd.read_parquet(path / "systems.parquet")
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    return scores, mask, items, systems, meta


def report(meta: dict[str, Any]) -> str:
    return (
        f"{meta['source']}/{meta['benchmark']}: {meta['n_systems']:,} systems x {meta['n_items']:,} items, "
        f"{meta['score_type']}, observed {meta['observed_fraction']:.3f}, "
        f"system means {meta['system_mean_min']:.3f}..{meta['system_mean_max']:.3f}"
    )
