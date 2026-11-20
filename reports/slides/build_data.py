"""Gather every number the slides show into one file, `data/slides_data.js`.

    uv run --no-sync python reports/slides/build_data.py        # from the repository root
    npm run data                                                 # the same, from reports/slides

The slides never compute a result. They read this file, which is built from:

- the four summaries of the history experiment, `reports/models_run_here_<arm>.csv`, read
  through `scripts/build_analysis.py` (the same reader as `reports/analysis.html`);
- the result cache (`data/cache/`), for the pool of models run here, their full scores,
  the borrowed history's full scores and a few facts about the cache itself;
- the ranking study of the own arm, `reports/ranking_own.csv` and `reports/ranking_own_gaps.csv`
  (written by `scripts/build_ranking.py`, which `reports/ranking.html` shows).

The output is a JavaScript file (`window.SLIDE_DATA = {...}`) rather than JSON so that the
deck also works when opened straight from disk, where a browser refuses to fetch files.
The file is committed, so the slides can be built on a machine without the cache.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import build_analysis  # noqa: E402  (scripts/build_analysis.py)
import build_ranking  # noqa: E402  (scripts/build_ranking.py: its constants)

BENCHMARKS = {"gsm8k": "GSM8K", "mmlu_pro": "MMLU-Pro"}
BORROWED_SOURCE = {"gsm8k": "Open LLM Leaderboard v1", "mmlu_pro": "HELM Capabilities"}
# fields of a summary row the slides use, with shorter names
ROW_FIELDS = {
    "arm": "arm",
    "task": "task",
    "method": "method",
    "n": "n",
    "n_used": "used",
    "replications": "reps",
    "interval": "interval",
    "kind": "kind",
    "estimator": "estimator",
    "main": "main",
    "bias": "bias",
    "mae": "mae",
    "rmse": "rmse",
    "efficiency": "eff",
    "coverage": "cov",
    "width": "width",
    "tau": "tau",
}


def short_name(model: str) -> str:
    """A readable model name: the last path part, without vendor prefixes and dates."""
    name = model.split("/")[-1]
    name = re.sub(r"^(us\.)?(openai|xai|moonshotai|zai|nvidia|qwen)\.", "", name)
    name = re.sub(r"-v\d+:\d+$", "", name)
    name = re.sub(r"-20\d\d-\d\d-\d\d$", "", name)
    name = name.replace("NVIDIA-Nemotron", "Nemotron").replace("-A55B", "")
    return name


def rounded(value: Any, digits: int = 5) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return float(f"{value:.{digits}g}")
    return value


def experiment_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = build_analysis.build(REPO, demo=False)
    rows = []
    for row in data["rows"]:
        what = build_analysis.parse_method(row["method"])
        slim = {short: rounded(row.get(key)) for key, short in ROW_FIELDS.items()}
        slim.update(
            selector=what["selector"], extra=what["extra"], predictor=what["predictor"],
            how=what["how"],
        )  # fmt: skip
        rows.append(slim)
    meta = {
        "arms": [{"key": a["key"], "label": a["label"], "status": a["status"]} for a in data["arms"]],
        "design": data["design"],
        "facts": data["facts"],
        "generated_from": "reports/models_run_here_<arm>.csv",
    }
    return rows, meta


RANKING_FIELDS = ("task", "method", "n_used", "tau_far", "tau_far_lo", "tau_far_hi", "top1", "gap90")
GAP_FIELDS = ("task", "method", "n_used", "bin", "gap", "pairs", "right", "right_lo", "right_hi")


def ranking_numbers(arm: str = "own") -> dict[str, Any]:
    """The ranking study of one arm, column-wise: one row per method, benchmark and budget, and
    the share of pairs put in the right order by true gap."""
    import csv

    def table(path: Path, fields: tuple[str, ...]) -> dict[str, Any]:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        def cell(field: str, text: str) -> Any:
            if field in ("task", "method", "gap"):
                return text
            if text == "":
                return None
            value = float(text)
            return int(value) if field in ("n_used", "bin", "pairs") else rounded(value)

        return {"columns": list(fields), "values": [[cell(f, r[f]) for f in fields] for r in rows]}

    reports = REPO / "reports"
    return {
        "arm": arm,
        "near": build_ranking.NEAR,
        "reference": build_ranking.REFERENCE,
        "gap_labels": list(build_ranking.GAP_LABELS),
        "rows": table(reports / f"ranking_{arm}.csv", RANKING_FIELDS),
        "gaps": table(reports / f"ranking_{arm}_gaps.csv", GAP_FIELDS),
        "generated_from": f"reports/ranking_{arm}.csv, reports/ranking_{arm}_gaps.csv",
    }


def cache_numbers() -> dict[str, Any]:
    """The pool, its full scores, the borrowed history's full scores, and cache facts."""
    from efficient_evals.data.result_cache import ResultCache
    from efficient_evals.evaluate.study import benchmark_results
    from efficient_evals.run.config import load_definitions
    from efficient_evals.run.history import borrowed_history

    config = build_analysis.config_of(REPO, "mixed")
    excluded = set(config.get("exclude_models", []))
    cache_dir = REPO / "data" / "cache"
    store = ResultCache(cache_dir)
    definitions = load_definitions(REPO / "configs" / "benchmarks.yaml")

    full: dict[str, dict[str, float]] = {}
    matrices = {}
    history: dict[str, Any] = {}
    for benchmark in BENCHMARKS:
        spec = definitions[benchmark]
        _, all_items, frame, own = benchmark_results(store, cache_dir, spec, benchmark)
        matrices[benchmark] = own
        full[benchmark] = {
            f"{s.provider}/{s.model}": float(v) for s, v in zip(own.systems, own.truth())
        }
        old = borrowed_history(store, spec, frame, all_items)
        scores = np.sort(old.truth())
        history[benchmark] = {
            "label": BENCHMARKS[benchmark],
            "source": BORROWED_SOURCE[benchmark],
            "systems": len(scores),
            "items": frame.N,
            "scores": [round(float(v), 4) for v in scores],
        }

    pool = sorted(
        m for m in set(full["gsm8k"]) & set(full["mmlu_pro"]) if m not in excluded
    )
    models = [
        {
            "model": m,
            "provider": m.split("/")[0],
            "short": short_name(m),
            "gsm8k": round(full["gsm8k"][m], 4),
            "mmlu_pro": round(full["mmlu_pro"][m], 4),
        }
        for m in pool
    ]

    facts: dict[str, Any] = {}
    for benchmark, own in matrices.items():
        keep = [i for i, s in enumerate(own.systems) if f"{s.provider}/{s.model}" in set(pool)]
        scores = own.scores[keep]
        targets = np.array([full[benchmark][m] for m in pool])
        old = np.array(history[benchmark]["scores"])
        facts[benchmark] = {
            "items": int(own.frame.N),
            "pool": len(keep),
            "all_right_share": round(float((scores.min(axis=0) == 1).mean()), 4),
            "all_wrong_share": round(float((scores.max(axis=0) == 0).mean()), 4),
            "pool_min": round(float(targets.min()), 4),
            "pool_median": round(float(np.median(targets)), 4),
            "pool_max": round(float(targets.max()), 4),
            "history_min": round(float(old.min()), 4),
            "history_max": round(float(old.max()), 4),
            "pool_above_all_history": int((targets > old.max()).sum()),
        }

    db = sqlite3.connect(f"file:{cache_dir / 'cache.db'}?mode=ro", uri=True)
    try:
        live = db.execute("select count(*) from results").fetchone()[0]
        live_models = db.execute(
            "select count(*) from (select distinct provider, model from results)"
        ).fetchone()[0]
        blocks = db.execute("select count(*), sum(n_systems * n_items) from blocks").fetchone()
        scopes = db.execute("select count(*) from scopes").fetchone()[0]
    finally:
        db.close()
    cache = {
        "live_results": int(live),
        "live_models": int(live_models),
        "blocks": int(blocks[0]),
        "downloaded_cells": int(blocks[1]),
        "scopes": int(scopes),
    }
    return {"pool": models, "history": history, "facts": facts, "cache": cache}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "data" / "slides_data.js"))
    args = ap.parse_args()

    rows, meta = experiment_rows()
    numbers = cache_numbers()
    columns = list(rows[0])
    payload = {
        "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "experiment": meta,
        # column-wise, to keep the file small; assets/charts.js turns it back into objects
        "rows": {"columns": columns, "values": [[row[c] for c in columns] for row in rows]},
        "ranking": ranking_numbers("own"),
        **numbers,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    out.write_text(
        "// Built by reports/slides/build_data.py. Do not edit by hand.\n"
        f"window.SLIDE_DATA = {text};\n",
        encoding="utf-8",
    )
    print(f"{len(rows)} result rows, {len(numbers['pool'])} pool models -> {out} "
          f"({out.stat().st_size / 1e3:.0f} kB)")  # fmt: skip
    for benchmark, fact in numbers["facts"].items():
        print(f"  {benchmark}: {fact}")
    print(f"  cache: {numbers['cache']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
