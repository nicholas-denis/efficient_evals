"""Rank the target models by each method's estimates, and compare with their true ranking.

    uv run --no-sync python scripts/build_ranking.py
    uv run --no-sync python scripts/build_ranking.py --arm own --out reports/ranking.html

Reads the saved replications of one arm of the history experiment
(`data/replays/models_run_here_<arm>/`; default arm: own) and its summary CSV. In each of the
10 splits, the 10 target models are scored on the same items in every replication, so a
replication gives one estimated ranking of 10 models; their scores on the full benchmark give
the true ranking. For every method, benchmark and budget this measures how well the two agree:
averaged over the replications of a split, then over the 10 splits, with 95% intervals from
resampling the splits.

Writes
    reports/ranking_<arm>.csv          one row per method, benchmark and budget
    reports/ranking_<arm>_gaps.csv     share of pairs put in the right order, by true gap
    reports/ranking_<arm>_models.csv   how far each model's estimated rank is from its true one
    reports/ranking.html               the page, from scripts/ranking_template.html

The measures are defined in docs/ranking_results.md. In short:

    tau_b         Kendall's tau-b between estimated and true scores of the 10 models
    tau_far       the same over pairs at least NEAR apart in true score (near-ties dropped):
                  2 x (share of those pairs in the right order) - 1, a tie counting as half
    spearman      Spearman's rank correlation
    top1, top3    the model ranked first is a true best; share of the true top 3 in the top 3
    regret        true score of the true best minus that of the model ranked first
    shift_mean    mean over the 10 models of |estimated rank - true rank|; shift_worst: the largest
    gap90         the true gap ordered right 90% of the time, from P(right) = Phi(gap / s)
    equiv_n       the number of items whose plain mean (random sample) gives the same tau_far
    diff_efficiency  (mean squared error of the difference between two models' estimates, for the
                  plain mean of a random sample of the same number of items) / (the method's)
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).parent))
from build_analysis import BENCHMARKS, PREDICTORS, SELECTORS, parse_method  # noqa: E402

NEAR = 0.005  # true scores closer than this are a near-tie
GAP_EDGES = (0.0, 0.005, 0.01, 0.02, 0.05, math.inf)
GAP_LABELS = ("under 0.005", "0.005 to 0.01", "0.01 to 0.02", "0.02 to 0.05", "0.05 or more")
ROUND = 6  # estimates equal to 6 decimals are tied (errors are saved as float32)
DRAWS = 2000  # resamples of the splits for the intervals
REFERENCE = "srs"  # the plain mean of a random sample: the yardstick
Z90 = float(stats.norm.ppf(0.9))


def load(path: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        meta = json.loads(str(z["meta"]))
        return (
            meta,
            np.asarray(z["truth"], dtype=np.float64),
            np.asarray(z["error"], dtype=np.float64),
        )


def summary_rows(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    """The main row (first interval) of each method, benchmark and budget in a summary CSV."""
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            key = (raw["task"], raw["method"], int(raw["n"]))
            if key not in out:
                out[key] = raw
    return out


def one_split(truth: np.ndarray, error: np.ndarray, jitter: np.ndarray) -> dict[str, Any]:
    """Every measure for the targets of one split. truth: [model]; error: [replication, model]."""
    t = np.round(truth, 9)
    e = np.round(truth[None, :] + error, ROUND)
    reps, k = e.shape
    i, j = np.triu_indices(k, 1)
    dt = t[i] - t[j]
    st = np.sign(dt)
    se = np.sign(e[:, i] - e[:, j])
    n0 = len(i)
    n1 = int((st == 0).sum())
    n2 = (se == 0).sum(axis=1)
    den = np.sqrt((n0 - n1) * (n0 - n2))
    concordance = (st[None, :] * se).sum(axis=1)
    tau_b = np.divide(concordance, den, out=np.zeros(reps), where=den > 0)

    right = (se == st[None, :]) + 0.5 * (se == 0)  # [replication, pair]; ties count half
    far = np.abs(dt) >= NEAR
    tau_far = 2 * right[:, far].mean(axis=1) - 1 if far.any() else np.full(reps, np.nan)

    rank_t = stats.rankdata(-t)  # 1 = best; ties share the average rank
    rank_e = stats.rankdata(-e, axis=1)
    centred_t = rank_t - rank_t.mean()
    centred_e = rank_e - rank_e.mean(axis=1, keepdims=True)
    spread = np.sqrt((centred_e**2).sum(axis=1) * (centred_t**2).sum())
    spearman = np.divide(
        (centred_e * centred_t).sum(axis=1), spread, out=np.zeros(reps), where=spread > 0
    )
    shift = np.abs(rank_e - rank_t[None, :])  # [replication, model]

    broken = e + jitter  # ties broken at random
    first = broken.argmax(axis=1)
    best = t.max()
    top1 = (t[first] == best).astype(float)
    regret = truth.max() - truth[first]
    top3 = (t[np.argsort(-broken, axis=1)[:, :3]] >= np.sort(t)[-3]).sum(axis=1) / 3

    gaps_right, gaps_count = [], []
    for lo, hi in zip(GAP_EDGES[:-1], GAP_EDGES[1:]):
        inside = (np.abs(dt) >= lo) & (np.abs(dt) < hi) & (st != 0)
        gaps_right.append(right[:, inside].sum() / reps)
        gaps_count.append(float(inside.sum()))
    untied = st != 0
    diff_error = error[:, i] - error[:, j]
    return {
        "tau_b": tau_b.mean(),
        "tau_far": tau_far.mean(),
        "spearman": spearman.mean(),
        "top1": top1.mean(),
        "top3": top3.mean(),
        "regret": regret.mean(),
        "shift_mean": shift.mean(),
        "shift_worst": shift.max(axis=1).mean(),
        "diff_sq": float((diff_error**2).mean()),
        "gaps_right": np.array(gaps_right),
        "gaps_count": np.array(gaps_count),
        "probit": (np.abs(dt[untied]), right[:, untied].mean(axis=0), reps),
        "slot_shift": shift.mean(axis=0),
        "slot_ranks": np.column_stack([rank_t, *np.percentile(rank_e, [10, 50, 90], axis=0)]),
    }


def gap_scale(parts: list[tuple[np.ndarray, np.ndarray, int]]) -> float:
    """s in P(right order) = Phi(gap / s), fitted by maximum likelihood over every pair."""
    gap = np.concatenate([p[0] for p in parts])
    share = np.concatenate([p[1] for p in parts])
    weight = np.concatenate([np.full(len(p[0]), p[2], dtype=float) for p in parts])

    def loss(log_s: float) -> float:
        p = np.clip(stats.norm.cdf(gap / math.exp(log_s)), 1e-12, 1 - 1e-12)
        return -float((weight * (share * np.log(p) + (1 - share) * np.log(1 - p))).sum())

    fit = optimize.minimize_scalar(loss, bounds=(math.log(1e-5), math.log(1.0)), method="bounded")
    return math.exp(fit.x)


def interval(values: np.ndarray, draws: np.ndarray) -> tuple[float, float, float]:
    """Mean over the splits, and a 95% interval from resampling them."""
    boot = values[draws].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def ratio_interval(
    num: np.ndarray, den: np.ndarray, draws: np.ndarray
) -> tuple[float, float, float]:
    boot = num[draws].mean(axis=1) / den[draws].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(num.mean() / den.mean()), float(lo), float(hi)


def equivalent(
    curve_n: list[int], curve: np.ndarray, value: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Items a random sample's mean needs for `value` of tau_far; curve: [budget, draw].

    Returns the number (interpolated on log n) and a flag per draw: -1 below the smallest
    budget, +1 above the largest, 0 inside.
    """
    logn = np.log(np.asarray(curve_n, dtype=float))
    out = np.empty(len(value))
    flag = np.zeros(len(value), dtype=int)
    for d in range(len(value)):
        c = np.maximum.accumulate(
            curve[:, d]
        )  # a random sample does not rank worse with more items
        if value[d] < c[0]:
            out[d], flag[d] = curve_n[0], -1
        elif value[d] > c[-1]:
            out[d], flag[d] = curve_n[-1], 1
        else:
            out[d] = math.exp(np.interp(value[d], c, logn))
    return out, flag


def build(repo: Path, arm: str) -> dict[str, Any]:
    folder = repo / "data" / "replays" / f"models_run_here_{arm}"
    summary = summary_rows(repo / "reports" / f"models_run_here_{arm}.csv")
    rng = np.random.default_rng(0)
    draws = rng.integers(0, 10, size=(DRAWS, 10))
    rows: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    slots: dict[str, Any] = {}
    ranks: dict[str, list[list[float]]] = {}
    facts: dict[str, Any] = {}
    for task in BENCHMARKS:
        paths = sorted(folder.glob(f"{task}-????????-*.npz"))
        if not paths:
            continue
        cells: dict[tuple[str, int], dict[str, Any]] = {}
        names: list[str] | None = None
        truth0: np.ndarray | None = None
        for path in paths:
            meta, truth, error = load(path)
            here = ["/".join(t) for t in meta["targets"]]
            if names is None:
                names, truth0 = here, truth
                if len(here) % 10:
                    raise ValueError(f"{path.name}: {len(here)} targets, not 10 per split")
            elif here != names or not np.allclose(truth, truth0):
                raise ValueError(f"{path.name}: targets differ from the other methods")
            splits = len(here) // 10
            for b, n in enumerate(meta["budgets"]):
                jitter = np.random.default_rng([b, n]).uniform(
                    0, 10.0**-ROUND / 10, error.shape[1:]
                )
                parts = [
                    one_split(
                        truth[10 * s : 10 * s + 10],
                        error[b][:, 10 * s : 10 * s + 10],
                        jitter[:, 10 * s : 10 * s + 10],
                    )
                    for s in range(splits)
                ]
                cells[(meta["method"], n)] = {"parts": parts, "reps": error.shape[1]}
        assert names is not None and truth0 is not None
        i, j = np.triu_indices(10, 1)
        within = np.concatenate(
            [truth0[10 * s + i] - truth0[10 * s + j] for s in range(len(names) // 10)]
        )
        facts[task] = {
            "models": len(set(names)),
            "splits": len(names) // 10,
            "pairs": int(len(within)),
            "near": float(np.mean(np.abs(within) < NEAR)),
            "tied": float(np.mean(within == 0)),
            "low": float(truth0.min()),
            "high": float(truth0.max()),
        }
        slots[task] = {"names": names, "truth": [round(float(v), 4) for v in truth0]}

        per_split = lambda cell, key: np.array([p[key] for p in cell["parts"]])  # noqa: E731
        ref_n = sorted(n for (m, n) in cells if m == REFERENCE)
        ref_far = np.array(
            [per_split(cells[(REFERENCE, n)], "tau_far")[draws].mean(axis=1) for n in ref_n]
        )
        ref_far_point = np.array(
            [[per_split(cells[(REFERENCE, n)], "tau_far").mean()] for n in ref_n]
        )
        ref_diff = {n: per_split(cells[(REFERENCE, n)], "diff_sq") for n in ref_n}

        for (method, n), cell in sorted(cells.items()):
            raw = summary.get((task, method, n), {})
            used = int(raw.get("n_used") or 0) or n + (50 if "+50" in method else 0)
            row: dict[str, Any] = {
                "task": task,
                "method": method,
                "n": n,
                "n_used": used,
                "replications": cell["reps"],
                **parse_method(method),
            }
            for key in (
                "tau_b",
                "tau_far",
                "spearman",
                "top1",
                "top3",
                "regret",
                "shift_mean",
                "shift_worst",
            ):
                row[key], row[key + "_lo"], row[key + "_hi"] = interval(per_split(cell, key), draws)
            far = per_split(cell, "tau_far")
            row["pairs_right_far"] = (row["tau_far"] + 1) / 2
            row["gap90"] = Z90 * gap_scale([p["probit"] for p in cell["parts"]])
            value, flag = equivalent(ref_n, ref_far_point, np.array([far.mean()]))
            boot, boot_flag = equivalent(ref_n, ref_far, far[draws].mean(axis=1))
            row["equiv_n"] = None if flag[0] else float(value[0])
            row["equiv_flag"] = {-1: f"<{ref_n[0]}", 1: f">{ref_n[-1]}"}.get(int(flag[0]), "")
            row["equiv_n_lo"], row["equiv_n_hi"] = (
                float(v) for v in np.percentile(boot, [2.5, 97.5])
            )
            row["equiv_censored"] = float(np.mean(boot_flag != 0))
            row["rank_efficiency"] = None if row["equiv_n"] is None else row["equiv_n"] / used
            if used in ref_diff:
                row["diff_efficiency"], row["diff_efficiency_lo"], row["diff_efficiency_hi"] = (
                    ratio_interval(ref_diff[used], per_split(cell, "diff_sq"), draws)
                )
            for key in ("efficiency", "mae", "bias"):
                text = raw.get(key)
                row[key] = float(text) if text not in (None, "") else None
            row["score_efficiency"] = row.pop("efficiency")
            row["estimator"] = raw.get("estimator") or ""
            rows.append(row)

            right = np.array([p["gaps_right"] for p in cell["parts"]])  # [split, bin]
            count = np.array([p["gaps_count"] for p in cell["parts"]])
            for k, label in enumerate(GAP_LABELS):
                if count[:, k].sum() == 0:
                    continue
                boot_share = right[draws, k].sum(axis=1) / np.maximum(
                    count[draws, k].sum(axis=1), 1
                )
                lo, hi = np.percentile(boot_share, [2.5, 97.5])
                gaps.append(
                    {
                        "task": task,
                        "method": method,
                        "n": n,
                        "n_used": used,
                        "bin": k,
                        "gap": label,
                        "pairs": int(count[:, k].sum()),
                        "right": float(right[:, k].sum() / count[:, k].sum()),
                        "right_lo": float(lo),
                        "right_hi": float(hi),
                    }
                )

            slot_shift = np.concatenate([p["slot_shift"] for p in cell["parts"]])
            for model in sorted(set(names)):
                mine = [s for s, name in enumerate(names) if name == model]
                models.append(
                    {
                        "task": task,
                        "method": method,
                        "n": n,
                        "n_used": used,
                        "model": model,
                        "truth": float(truth0[mine[0]]),
                        "splits": len(mine),
                        "shift": float(slot_shift[mine].mean()),
                    }
                )
            ranks[f"{task}|{method}|{n}"] = [
                [round(float(v), 2) for v in r] for p in cell["parts"] for r in p["slot_ranks"]
            ]
    return {
        "rows": rows,
        "gaps": gaps,
        "models": models,
        "slots": slots,
        "ranks": ranks,
        "facts": facts,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        out = csv.DictWriter(handle, fieldnames=keys)
        out.writeheader()
        for row in rows:
            out.writerow({k: ("" if row.get(k) is None else row[k]) for k in keys})


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--repo", default=".", help="the repository root (default: the current folder)")
    ap.add_argument(
        "--arm", default="own", help="which arm of the history experiment (default: own)"
    )
    ap.add_argument("--out", default="reports/ranking.html", help="where to write the page")
    args = ap.parse_args()

    repo = Path(args.repo)
    found = build(repo, args.arm)
    if not found["rows"]:
        print(f"no saved replications for the {args.arm} arm", file=sys.stderr)
        return 1
    reports = repo / "reports"
    write_csv(reports / f"ranking_{args.arm}.csv", found["rows"])
    write_csv(reports / f"ranking_{args.arm}_gaps.csv", found["gaps"])
    write_csv(reports / f"ranking_{args.arm}_models.csv", found["models"])
    data = {
        "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "arm": args.arm,
        "near": NEAR,
        "gapLabels": GAP_LABELS,
        "reference": REFERENCE,
        "benchmarks": [
            {"key": k, "label": v} for k, v in BENCHMARKS.items() if k in found["facts"]
        ],
        "selectors": SELECTORS,
        "predictors": PREDICTORS,
        "methods": {r["method"]: parse_method(r["method"]) for r in found["rows"]},
        **found,
    }
    template = (Path(__file__).parent / "ranking_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("/*__DATA__*/null", payload), encoding="utf-8")
    print(
        f"{len(found['rows'])} method rows, {len(found['gaps'])} gap rows, {len(found['models'])} model rows"
        f" -> reports/ranking_{args.arm}*.csv and {out} ({out.stat().st_size / 1e6:.1f} MB)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
