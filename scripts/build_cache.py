"""Register the downloaded datasets in the result cache, as listed in configs/cache_imports.yaml.

    uv run --no-sync python scripts/build_cache.py [--out DATA_DIR] [--config configs/cache_imports.yaml]

Needs the project environment (it imports efficient_evals). Rebuilding replaces the blocks of
each listed (task, context); single results written by live runs are left alone.

How the two kinds of source are read:
  leaderboard  provider "open-llm-leaderboard"; model "org/name" from the leaderboard's dataset name;
               item id "<subset>/<index>" (or "<index>"), which is the same in both sources
  helm         provider = who served the model (first part of HELM's model_deployment);
               model = HELM's model name; item id = HELM's instance id
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from _common import data_root, read_v0

from efficient_evals.data.cache_merge import SourceBlock, merge_sources
from efficient_evals.data.result_cache import ResultCache, SystemKey


def leaderboard_model(name: str) -> str:
    name = name.removeprefix("open-llm-leaderboard-old/details_").removesuffix("-details")
    return name.replace("__", "/", 1)


def leaderboard_item(subset: object, index: object) -> str:
    missing = subset is None or (isinstance(subset, float) and np.isnan(subset))
    return str(int(index)) if missing else f"{str(subset).replace('-', '_')}/{int(index)}"  # type: ignore[call-overload]


def load_source(path: Path, kind: str) -> tuple[SourceBlock, dict[str, object]]:
    scores, mask, items, systems, meta = read_v0(path)
    name = f"{meta['source']}/{meta['benchmark']}"
    if kind == "leaderboard":
        names = systems["source_id"] if "source_id" in systems else systems["system_id"]
        keys = [SystemKey("open-llm-leaderboard", leaderboard_model(n)) for n in names]
        item_ids = [leaderboard_item(s, i) for s, i in zip(items["subset"], items["source_index"])]
    elif kind == "helm":
        keys = [
            SystemKey(dep.split("/")[0], model)
            for dep, model in zip(systems["model_deployment"], systems["system_id"])
        ]
        item_ids = list(items["item_id"])
    else:
        raise ValueError(f"unknown source kind '{kind}'")
    return SourceBlock(name, keys, item_ids, scores, mask), {name: meta.get("provenance")}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default=None, help="data directory (default: <repo>/data)")
    ap.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "configs" / "cache_imports.yaml"),
    )
    args = ap.parse_args()

    root = data_root(args.out)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cache = ResultCache(root / config.get("cache_dir", "cache"))

    print(
        f"{'task':14s} {'harness':24s} {'rows':>6s} {'systems':>7s} {'items':>7s} {'one source':>10s} {'identical':>9s} {'repeats':>7s}"
    )
    for entry in config["imports"]:
        loaded = [load_source(root / s, entry["kind"]) for s in entry["sources"]]
        merged = merge_sources([block for block, _ in loaded])
        provenance = {k: v for _, prov in loaded for k, v in prov.items()}
        cache.add_block(
            entry["task"],
            entry["context"],
            merged.rows,
            merged.item_ids,
            merged.scores,
            merged.mask,
            provenance=provenance,
            replace_scope=True,
        )
        r = merged.report
        print(
            f"{entry['task']:14s} {entry['context']['harness']:24s} {len(merged.rows):6,d} {r.systems:7,d} "
            f"{len(merged.item_ids):7,d} {r.single_source:10,d} {r.identical:9,d} {r.with_repeats:7,d}"
        )
    cache.close()


if __name__ == "__main__":
    main()
