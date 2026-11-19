# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow"]
# ///
"""List every converted dataset under <data>/v0, re-check its files, and print its size.

uv run scripts/summarize_v0.py [--out DATA_DIR]
"""

from __future__ import annotations

import argparse

import numpy as np
from _common import data_root, read_v0, sha256_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="data directory (default: <repo>/data)")
    args = ap.parse_args()
    root = data_root(args.out) / "v0"

    print(
        f"{'dataset':38s} {'systems':>7s} {'items':>7s} {'type':10s} {'observed':>8s} {'mean':>6s} {'min':>6s} {'max':>6s}  files"
    )
    cells = 0
    for meta_path in sorted(root.glob("*/*/meta.json")):
        d = meta_path.parent
        scores, mask, items, systems, meta = read_v0(d)
        ok = all(sha256_file(d / f) == h for f, h in meta["files"].items())
        ok = ok and scores.shape == (len(systems), len(items)) == (
            meta["n_systems"],
            meta["n_items"],
        )
        ok = ok and items["item_id"].is_unique and systems["system_id"].is_unique
        vals = scores.astype(np.float64)
        if mask is not None:
            vals = np.where(mask, vals, np.nan)
        sys_mean = np.nanmean(vals, axis=1)
        cells += scores.size
        print(
            f"{d.parent.name + '/' + d.name:38s} {scores.shape[0]:7,d} {scores.shape[1]:7,d} {meta['score_type']:10s} "
            f"{meta['observed_fraction']:8.3f} {np.nanmean(sys_mean):6.3f} {np.nanmin(sys_mean):6.3f} {np.nanmax(sys_mean):6.3f}  "
            f"{'ok' if ok else 'MISMATCH'}"
        )
    print(f"\ntotal cells: {cells:,}")


if __name__ == "__main__":
    main()
