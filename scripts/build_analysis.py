"""Build one HTML report of the history experiment from its results.

    uv run --no-sync python scripts/build_analysis.py
    uv run --no-sync python scripts/build_analysis.py --out reports/analysis.html
    uv run --no-sync python scripts/build_analysis.py --demo --out reports/analysis_demo.html

The history experiment is the four studies `configs/replay_models_run_here_<arm>.yaml`
(arms: borrowed, own, mixed, mixed_focus; see docs/planned_experiments.md). Each writes a
summary CSV to `reports/models_run_here_<arm>.csv` when a benchmark finishes, and every
finished method to `data/replays/models_run_here_<arm>/`.

This script reads, for each arm and benchmark, the CSV rows when they exist and otherwise
whatever methods have been saved so far, so the report can be built while the studies are
still running; it says which parts are complete. It writes a single self-contained HTML file
(no network, no other files) from `scripts/analysis_template.html`.

`--demo` fills the report with made-up numbers for every arm and method, to check the page
itself. Such a report says so in a banner on every screen. Never present it as results.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import yaml

ARMS = {
    "borrowed": "Borrowed: H_old only",
    "own": "Own: H_new only",
    "mixed": "Mixed: H_old + H_new",
    "mixed_focus": "Mixed, focused draw",
}
BENCHMARKS = {"gsm8k": "GSM8K", "mmlu_pro": "MMLU-Pro"}
SELECTORS = {
    "srs": "Random sample",
    "bestrand": "BestRand",
    "tiny": "IRT anchors (tinyBenchmarks)",
    "anchors": "Anchor points (score vectors)",
}
PREDICTORS = {
    "none": "No predictor",
    "irt": "IRT",
    "factor": "Factor model",
    "ridge": "Score-vector regression",
    "curve": "Difficulty curve",
}
NUMBERS = (
    "bias", "bias_se", "mae", "mae_se", "mae_p95", "rmse", "rmse_se", "srs_rmse", "efficiency",
    "tau", "coverage", "coverage_se", "coverage_p05", "width",
)  # fmt: skip


def parse_method(name: str) -> dict[str, Any]:
    """What a method name of the history experiment says: selector, extra sample, predictor, estimator."""
    head, _, rest = name.partition("-")
    extra = head.endswith("+50")
    selector = head[:-3] if extra else head
    if rest in ("", "mean"):
        predictor, how = "none", "mean"
    elif rest == "p-irt":
        predictor, how = "irt", "p-IRT"
    elif rest == "gp-irt":
        predictor, how = "irt", "gp-IRT"
    elif rest.endswith("-plug-in"):
        predictor, how = rest[: -len("-plug-in")], "plug-in"
    elif rest.endswith("-seed"):
        predictor, how = rest[: -len("-seed")], "corrected, fitted on seed"
    else:
        predictor, how = rest, "corrected"
    return {"selector": selector, "extra": extra, "predictor": predictor, "how": how}


def number(text: Any) -> float | None:
    if text is None or text == "":
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def config_of(repo: Path, arm: str) -> dict[str, Any]:
    path = repo / "configs" / f"replay_models_run_here_{arm}.yaml"
    loaded: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return loaded


def rows_from_csv(path: Path, arm: str) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = {
                "arm": arm,
                "task": raw["task"],
                "method": raw["method"],
                "n": int(raw["n"]),
                "n_used": int(raw.get("n_used") or 0) or int(raw["n"]),
                "replications": int(raw["replications"]),
                "interval": raw.get("interval") or "",
                "kind": raw.get("interval_kind") or "",
                "estimator": raw.get("estimator") or "",
                "items": int(raw["items"]),
                "history": int(raw["history"]),
                "pool": int(raw["targets"]),
                "source": "summary",
            }
            row.update({key: number(raw.get(key)) for key in NUMBERS})
            rows.append(row)
    return rows


def rows_from_replays(folder: Path, arm: str, benchmark: str) -> list[dict[str, Any]]:
    """Summary rows of the methods saved so far for one benchmark (a study still running)."""
    from efficient_evals.evaluate import ReplayResult, summarise

    rows = []
    for path in sorted(folder.glob(f"{benchmark}-*.npz"), key=lambda p: p.stat().st_mtime):
        if not Path(f"{path}.json").exists():  # the signature is written last: not finished
            continue
        result = ReplayResult.load(path)
        for found in summarise(result, every_interval=True):
            row: dict[str, Any] = {
                "arm": arm,
                "task": benchmark,
                "method": found.method,
                "n": found.n,
                "n_used": found.n_used or found.n,
                "replications": found.replications,
                "interval": found.interval,
                "kind": found.interval_kind,
                "estimator": found.estimator,
                "items": result.N,
                "history": None,
                "pool": len(set(result.targets)),
                "source": "saved methods",
            }
            row.update({key: getattr(found, key) for key in NUMBERS})
            for key in NUMBERS:
                value = row[key]
                row[key] = value if value is None or math.isfinite(value) else None
            rows.append(row)
    return rows


def load_arm(repo: Path, arm: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config = config_of(repo, arm)
    expected = [entry["name"] for entry in config["methods"]]
    summary = repo / "reports" / f"models_run_here_{arm}.csv"
    replays = repo / "data" / "replays" / f"models_run_here_{arm}"
    from_csv = rows_from_csv(summary, arm) if summary.exists() else []
    rows: list[dict[str, Any]] = []
    status = {}
    for benchmark in config["benchmarks"]:
        mine = [row for row in from_csv if row["task"] == benchmark]
        if not mine and replays.exists():
            mine = rows_from_replays(replays, arm, benchmark)
        done = len({row["method"] for row in mine})
        status[benchmark] = {
            "done": done,
            "expected": len(expected),
            "source": mine[0]["source"] if mine else "nothing yet",
        }
        rows.extend(mine)
    design = {
        "splits": config["own_split"]["splits"],
        "targets": config["own_split"]["targets"],
        "level": config["level"],
        "budgets": config["budgets"],
        "replications": config["replications"],
        "benchmarks": config["benchmarks"],
    }
    return rows, {"status": status, "design": design, "methods": expected}


# ------------------------------------------------------------------ made-up numbers, for testing


def demo_rows(repo: Path, arm: str, rng: random.Random) -> list[dict[str, Any]]:
    """Made-up rows with the shape of real ones, for every method of an arm's config."""
    config = config_of(repo, arm)
    rows = []
    items = {"gsm8k": 1319, "mmlu_pro": 1000}
    mean = {"gsm8k": 0.96, "mmlu_pro": 0.85}
    history = {"borrowed": 4618, "own": 19, "mixed": 4637, "mixed_focus": 4637}[arm]
    arm_gain = {"borrowed": 1.0, "own": 0.9, "mixed": 1.1, "mixed_focus": 1.15}[arm]
    for benchmark in config["benchmarks"]:
        big_n, p = items[benchmark], mean[benchmark]
        for entry in config["methods"]:
            what = parse_method(entry["name"])
            kind = entry["estimator"]["kind"]
            for n in entry.get("budgets", config["budgets"]):
                extra = sum(s.get("n", 0) for s in entry["selectors"])
                used = n + extra
                srs_rmse = math.sqrt((1 - used / big_n) * p * (1 - p) / used)
                gain = {"none": 1.0, "irt": 1.5, "factor": 1.2, "ridge": 0.9, "curve": 1.3}[
                    what["predictor"]
                ]
                gain *= {"srs": 1.0, "bestrand": 1.15, "tiny": 1.1, "anchors": 0.95}[
                    what["selector"]
                ]
                if what["extra"] and what["how"] != "corrected":
                    gain *= 0.7
                efficiency = max(0.15, gain * arm_gain * rng.uniform(0.85, 1.15))
                if what["selector"] == "srs" and what["predictor"] == "none":
                    efficiency = rng.uniform(0.97, 1.03)
                rmse = srs_rmse / math.sqrt(efficiency)
                random_part = what["selector"] == "srs" or what["extra"]
                if kind == "plug_in":
                    intervals: list[tuple[str, str]] = []
                elif kind == "srs_mean":
                    intervals = [
                        (name, "design" if random_part else "assumed")
                        for name in ("t", "z", "exact", "wilson")
                    ]
                elif kind in ("p_irt", "gp_irt"):
                    intervals = [("t", "assumed")]
                else:
                    intervals = [
                        (name, "design" if random_part else "assumed") for name in ("t", "z")
                    ]
                estimator = ""
                if kind == "prediction_powered":
                    if not random_part:
                        estimator = "cross_ppi"
                    elif what["how"].endswith("seed"):
                        estimator = "difference"
                    else:
                        estimator = (
                            "greg"
                            if what["predictor"] == "curve" and used >= 40
                            else "cross_fitted_difference"
                        )
                elif kind == "plug_in":
                    estimator = "plug_in"
                base: dict[str, Any] = {
                    "arm": arm,
                    "task": benchmark,
                    "method": entry["name"],
                    "n": n,
                    "n_used": used,
                    "replications": entry.get("replications", config["replications"]),
                    "estimator": estimator,
                    "items": big_n,
                    "history": history,
                    "pool": 29,
                    "source": "MADE UP",
                    "bias": rng.gauss(0, rmse / 6),
                    "bias_se": rmse / 25,
                    "mae": rmse * 0.8,
                    "mae_se": rmse * 0.8 / 30,
                    "mae_p95": rmse * 1.2,
                    "rmse": rmse,
                    "rmse_se": rmse / 30,
                    "srs_rmse": srs_rmse,
                    "efficiency": efficiency,
                    "tau": rng.uniform(0.2, 0.8),
                }
                if not intervals:
                    rows.append({**base, "interval": "", "kind": "", "coverage": None,
                                 "coverage_se": None, "coverage_p05": None, "width": None})  # fmt: skip
                for name, basis in intervals:
                    low = 0.75 if n <= 30 and benchmark == "gsm8k" and name in ("t", "z") else 0.9
                    coverage = min(1.0, rng.uniform(low, 0.99) + (0.02 if name == "exact" else 0))
                    rows.append({**base, "interval": name, "kind": basis, "coverage": coverage,
                                 "coverage_se": 0.008, "coverage_p05": coverage - 0.12,
                                 "width": 3.9 * rmse * rng.uniform(0.9, 1.3)})  # fmt: skip
    return rows


def build(repo: Path, demo: bool) -> dict[str, Any]:
    rng = random.Random(7)
    rows: list[dict[str, Any]] = []
    arms = []
    design: dict[str, Any] = {}
    names: set[str] = set()
    for arm, label in ARMS.items():
        try:
            if demo:
                found = demo_rows(repo, arm, rng)
                config = config_of(repo, arm)
                info = {
                    "status": {
                        b: {
                            "done": len(config["methods"]),
                            "expected": len(config["methods"]),
                            "source": "MADE UP",
                        }
                        for b in config["benchmarks"]
                    },  # fmt: skip
                    "design": {
                        "splits": config["own_split"]["splits"],
                        "targets": config["own_split"]["targets"],
                        "level": config["level"],
                        "budgets": config["budgets"],
                        "replications": config["replications"],
                        "benchmarks": config["benchmarks"],
                    },
                    "methods": [entry["name"] for entry in config["methods"]],
                }
            else:
                found, info = load_arm(repo, arm)
        except FileNotFoundError as problem:
            print(f"arm '{arm}': left out ({problem})", file=sys.stderr)
            continue
        rows.extend(found)
        names.update(info["methods"])
        design = design or info["design"]
        arms.append(
            {"key": arm, "label": label, "status": info["status"], "methods": len(info["methods"])}
        )
    # the first interval listed for a method is its main one
    seen: set[tuple[str, str, str, int]] = set()
    for row in rows:
        key = (row["arm"], row["task"], row["method"], row["n"])
        row["main"] = key not in seen
        seen.add(key)
    facts = {}
    for benchmark in BENCHMARKS:
        mine = [row for row in rows if row["task"] == benchmark]
        if mine:
            facts[benchmark] = {
                "items": mine[0]["items"],
                "pool": max(row["pool"] for row in mine),
                "history": {
                    arm["key"]: next(
                        (r["history"] for r in mine if r["arm"] == arm["key"] and r["history"]),
                        None,
                    )
                    for arm in arms
                },
            }
    return {
        "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "demo": demo,
        "arms": arms,
        "benchmarks": [
            {"key": key, "label": label} for key, label in BENCHMARKS.items() if key in facts
        ],
        "facts": facts,
        "design": design,
        "selectors": SELECTORS,
        "predictors": PREDICTORS,
        "methods": {
            name: parse_method(name) for name in sorted(names | {r["method"] for r in rows})
        },
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--repo", default=".", help="the repository root (default: the current folder)")
    ap.add_argument("--out", default="reports/analysis.html", help="where to write the report")
    ap.add_argument("--demo", action="store_true", help="made-up numbers, to test the page")
    args = ap.parse_args()

    repo = Path(args.repo)
    data = build(repo, args.demo)
    if not data["rows"]:
        print("no results found: nothing to report", file=sys.stderr)
        return 1
    template = (Path(__file__).parent / "analysis_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("/*__DATA__*/null", payload), encoding="utf-8")
    for arm in data["arms"]:
        parts = ", ".join(
            f"{benchmark} {s['done']}/{s['expected']} ({s['source']})"
            for benchmark, s in arm["status"].items()
        )
        print(f"{arm['key']:12s} {parts}")
    print(f"{len(data['rows'])} rows -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
