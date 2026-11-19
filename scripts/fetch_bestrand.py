# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow"]
# ///
"""Fetch BestRand-Data at a pinned commit, verify its checksums, and convert it to format v0.

    uv run scripts/fetch_bestrand.py [--out DATA_DIR] [--benchmarks gpqa ifeval ...]

Source: https://github.com/George-Ling3/BestRand (code MIT; data derived from RouterEval, MIT;
each benchmark keeps its own licence, see THIRD_PARTY_NOTICES.md there).
Raw files go to <data>/raw/bestrand/, converted data to <data>/v0/bestrand/<benchmark>/.
"""

from __future__ import annotations

import argparse
import gzip
import json

import numpy as np
import pandas as pd
from _common import data_root, download, report, text_hash, write_v0

COMMIT = "bed4eaad90ab561e65d999b51cb94f7fcac0a60d"  # 2026-11-06
BASE = f"https://raw.githubusercontent.com/George-Ling3/BestRand/{COMMIT}"
FILES = ("scores.npz", "models.json", "items.jsonl.gz", "split.json")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default=None, help="data directory (default: <repo>/data)")
    ap.add_argument(
        "--benchmarks", nargs="*", default=None, help="subset of benchmark ids (default: all)"
    )
    args = ap.parse_args()

    root = data_root(args.out)
    raw = root / "raw" / "bestrand"
    manifest = json.loads(
        download(f"{BASE}/BestRand-Data/manifest.json", raw / "manifest.json").read_text("utf-8")
    )
    download(f"{BASE}/THIRD_PARTY_NOTICES.md", raw / "THIRD_PARTY_NOTICES.md")
    benchmarks = manifest["benchmarks"]
    if isinstance(benchmarks, list):  # tolerate either layout
        benchmarks = {b.get("id") or b["benchmark_id"]: b for b in benchmarks}

    for name, info in benchmarks.items():
        if args.benchmarks and name not in args.benchmarks:
            continue
        for f in FILES:
            download(
                f"{BASE}/BestRand-Data/{name}/{f}",
                raw / name / f,
                sha256=info["files"][f]["sha256"],
            )

        with np.load(raw / name / "scores.npz") as z:
            scores = z["scores"]
        models = json.loads((raw / name / "models.json").read_text("utf-8"))
        with gzip.open(raw / name / "items.jsonl.gz", "rt", encoding="utf-8") as fh:
            item_rows = [json.loads(line) for line in fh if line.strip()]
        split = json.loads((raw / name / "split.json").read_text("utf-8"))

        systems = pd.DataFrame(
            {
                "system_id": [m["model_id"] for m in models],
                "source_id": [m.get("source_model_id") for m in models],
            }
        )
        items = pd.DataFrame(
            {
                "item_id": [str(r["item_id"]) for r in item_rows],
                "source_item_id": [
                    None if r.get("source_item_id") is None else str(r["source_item_id"])
                    for r in item_rows
                ],
                "source_task": [r.get("source_task") for r in item_rows],
                "source_index": [r.get("source_index") for r in item_rows],
                "subset": [r.get("subset") for r in item_rows],
                "text_hash": [text_hash(r["prompt"]) for r in item_rows],
                "text": [r["prompt"] for r in item_rows],
            }
        )
        meta = write_v0(
            root / "v0" / "bestrand" / name,
            scores,
            items,
            systems,
            {
                "source": "bestrand",
                "benchmark": name,
                "score_meaning": info.get("metric", "correctness"),
                "provenance": {
                    "repo": "https://github.com/George-Ling3/BestRand",
                    "commit": COMMIT,
                    "upstream": manifest.get("source"),
                    "source_tasks": info.get("source_tasks"),
                    "harness": "Open LLM Leaderboard (lm-evaluation-harness), via RouterEval",
                },
                "licence": "see data/raw/bestrand/THIRD_PARTY_NOTICES.md (per-benchmark terms)",
                "bestrand_split": split,
            },
        )
        if (meta["n_systems"], meta["n_items"]) != (info["model_count"], info["item_count"]):
            raise RuntimeError(f"{name}: size differs from the manifest")
        print(report(meta))


if __name__ == "__main__":
    main()
