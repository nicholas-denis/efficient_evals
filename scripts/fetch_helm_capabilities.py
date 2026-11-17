# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow"]
# ///
"""Fetch per-item results of HELM Capabilities (Stanford CRFM) for one release and convert them to format v0.

    uv run scripts/fetch_helm_capabilities.py [--out DATA_DIR] [--release v1.15.0] [--workers 8]

Source: the public bucket https://storage.googleapis.com/crfm-helm-public/capabilities/ (no login needed).
A release lists runs named `<scenario>:<args>,model=<model>`; each run's files sit under the release ("suite")
in which the run was made. We read `per_instance_stats.json` for every run and `instances.json` once per scenario.

Raw files go to <data>/raw/helm_capabilities/, converted data to <data>/v0/helm_capabilities/<scenario>/.
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from _common import data_root, download, http_get, report, text_hash, write_v0

BUCKET = "crfm-helm-public"
PROJECT = "capabilities"
BASE = f"https://storage.googleapis.com/{BUCKET}/{PROJECT}/benchmark_output"
LIST_API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"

# The per-item statistic used as the score of each scenario, and what it means.
SCORE_STAT = {
    "mmlu_pro": (
        "chain_of_thought_correctness",
        "1 if the answer extracted from a chain-of-thought response is correct",
    ),
    "gpqa": (
        "chain_of_thought_correctness",
        "1 if the answer extracted from a chain-of-thought response is correct",
    ),
    "ifeval": ("ifeval_strict_accuracy", "fraction of the prompt's instructions followed (strict)"),
    "omni_math": ("omni_math_accuracy", "judge-assessed correctness; 0, 0.5 or 1"),
    "wildbench": ("wildbench_score_rescaled", "judge score, rescaled to [0, 1]"),
}


def version_key(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.lstrip("v").split("."))


def list_runs(suite: str) -> list[str]:
    """Names of the run folders stored under one suite."""
    names: list[str] = []
    token = None
    prefix = f"{PROJECT}/benchmark_output/runs/{suite}/"
    while True:
        q = {"prefix": prefix, "delimiter": "/", "fields": "prefixes,nextPageToken"}
        if token:
            q["pageToken"] = token
        page = json.loads(http_get(f"{LIST_API}?{urllib.parse.urlencode(q)}"))
        names += [p[len(prefix) :].rstrip("/") for p in page.get("prefixes", [])]
        token = page.get("nextPageToken")
        if not token:
            return names


def safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in name)


def run_url(suite: str, run: str, file: str) -> str:
    return f"{BASE}/runs/{suite}/{urllib.parse.quote(run, safe='')}/{file}"


def item_scores(path: Path, stat: str) -> dict[str, float]:
    """instance id -> score, from one run's per_instance_stats.json."""
    out: dict[str, float] = {}
    for rec in json.loads(path.read_text(encoding="utf-8")):
        for st in rec["stats"]:
            name = st["name"]
            if name["name"] != stat or "perturbation" in name:
                continue
            if rec["instance_id"] in out:
                raise RuntimeError(f"{path.name}: two '{stat}' values for {rec['instance_id']}")
            out[rec["instance_id"]] = float(st["mean"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default=None, help="data directory (default: <repo>/data)")
    ap.add_argument("--release", default="v1.15.0")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    root = data_root(args.out)
    raw = root / "raw" / "helm_capabilities"
    rel = f"{BASE}/releases/{args.release}"
    summary = json.loads(
        download(f"{rel}/summary.json", raw / f"summary_{args.release}.json").read_text("utf-8")
    )
    specs = json.loads(
        download(f"{rel}/run_specs.json", raw / f"run_specs_{args.release}.json").read_text("utf-8")
    )

    # where each run lives: the newest suite of this release that holds a folder with its name
    where: dict[str, str] = {}
    for suite in sorted(summary["suites"], key=version_key):
        for run in list_runs(suite):
            where[run] = suite
    missing = [s["name"] for s in specs if s["name"] not in where]
    if missing:
        raise RuntimeError(
            f"{len(missing)} runs of the release were not found in the bucket, e.g. {missing[:3]}"
        )

    by_scenario: dict[str, list[dict]] = {}
    for s in specs:
        by_scenario.setdefault(s["name"].split(":")[0], []).append(s)

    def fetch(spec: dict) -> Path:
        scenario = spec["name"].split(":")[0]
        model = spec["adapter_spec"]["model"]
        dest = raw / scenario / f"{safe(model)}.per_instance_stats.json"
        return download(run_url(where[spec["name"]], spec["name"], "per_instance_stats.json"), dest)

    for scenario, runs in sorted(by_scenario.items()):
        if scenario not in SCORE_STAT:
            raise RuntimeError(f"no score statistic configured for scenario '{scenario}'")
        stat, meaning = SCORE_STAT[scenario]
        runs = sorted(runs, key=lambda s: s["adapter_spec"]["model"])
        with ThreadPoolExecutor(args.workers) as pool:
            paths = list(pool.map(fetch, runs))

        ref = runs[0]
        inst_path = download(
            run_url(where[ref["name"]], ref["name"], "instances.json"),
            raw / scenario / "instances.json",
        )
        instances = json.loads(inst_path.read_text(encoding="utf-8"))
        item_ids = [i["id"] for i in instances]
        col = {iid: j for j, iid in enumerate(item_ids)}

        scores = np.zeros((len(runs), len(item_ids)), dtype=np.float64)
        mask = np.zeros(scores.shape, dtype=bool)
        unknown = 0
        for r, path in enumerate(paths):
            for iid, val in item_scores(path, stat).items():
                if iid in col:
                    scores[r, col[iid]] = val
                    mask[r, col[iid]] = True
                else:
                    unknown += 1
        if unknown:
            print(
                f"  warning: {scenario}: {unknown} scores for items not in the reference run's item list"
            )

        systems = pd.DataFrame(
            {
                "system_id": [s["adapter_spec"]["model"] for s in runs],
                "provider": [s["adapter_spec"]["model"].split("/")[0] for s in runs],
                "model_deployment": [s["adapter_spec"].get("model_deployment") for s in runs],
                "helm_run": [s["name"] for s in runs],
                "helm_suite": [where[s["name"]] for s in runs],
            }
        )
        items = pd.DataFrame(
            {
                "item_id": item_ids,
                "split": [i.get("split") for i in instances],
                "text_hash": [text_hash(i["input"]["text"]) for i in instances],
                "text": [i["input"]["text"] for i in instances],
            }
        )
        meta = write_v0(
            root / "v0" / "helm_capabilities" / scenario,
            scores,
            items,
            systems,
            {
                "source": "helm_capabilities",
                "benchmark": scenario,
                "score_meaning": f"{stat}: {meaning}",
                "provenance": {
                    "bucket": f"https://storage.googleapis.com/{BUCKET}/{PROJECT}/",
                    "release": args.release,
                    "release_date": summary.get("date"),
                    "run_args": ref["name"].split(",model=")[0],
                    "harness": "HELM (Stanford CRFM)",
                },
                "licence": "HELM code is Apache-2.0; no separate statement found for result files; benchmark content keeps its own terms",
            },
            mask=None if mask.all() else mask,
        )
        print(report(meta))


if __name__ == "__main__":
    main()
