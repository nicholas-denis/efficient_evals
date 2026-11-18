"""Check our BestRand against the reference implementation, on the reference's own data and split.

    uv run --no-sync python scripts/check_bestrand_reference.py [--replications 1000]

Needs data/raw/bestrand (run scripts/fetch_bestrand.py first). Two checks:

1. Exact. With the reference's random streams, `draw_pool` and `best_of_candidates` must select
   exactly the items recorded in the reference's test fixture (10 seeds, every benchmark and
   budget), and give the same mean absolute error.
2. End to end. Our `replay`, with our own random streams, must reproduce the mean absolute
   errors the reference reports from 10,000 seeds, for BestRand and for random sampling, within
   Monte Carlo error. This exercises the selector, the estimator and the replay loop together.

Both use the reference's split: its 5 construction models as the history (all used as probes)
and its 20 test models as targets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from _common import data_root, download

from efficient_evals import Method
from efficient_evals.data import ItemFrame, ScoreMatrix, SystemKey
from efficient_evals.estimate import Mean
from efficient_evals.evaluate import replay, summarise
from efficient_evals.select import SRS, BestRand
from efficient_evals.select.bestrand import best_of_candidates, draw_pool

COMMIT = "bed4eaad90ab561e65d999b51cb94f7fcac0a60d"
BASE = f"https://raw.githubusercontent.com/George-Ling3/BestRand/{COMMIT}"
FILES = {
    "quick_expected.csv": "tests/fixtures/quick_expected.csv",
    "per_benchmark.csv": "results/reference/per_benchmark.csv",
}


def reference_rng(seed: int, stream: str) -> np.random.Generator:
    """The reference's random stream for a seed and a purpose ("pool", "candidate_sampling")."""
    return np.random.default_rng(np.random.SeedSequence([seed, *stream.encode("utf-8")]))


def load(folder: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[int]]:
    """Scores of the construction and test models, their ids, and the budgets."""
    with np.load(folder / "scores.npz", allow_pickle=False) as archive:
        scores = archive["scores"]
    ids = [m["model_id"] for m in json.loads((folder / "models.json").read_text(encoding="utf-8"))]
    split = json.loads((folder / "split.json").read_text(encoding="utf-8"))
    row = {m: i for i, m in enumerate(ids)}
    probes = scores[[row[m] for m in split["construction_model_ids"]]]
    targets = scores[[row[m] for m in split["test_model_ids"]]]
    return (
        probes,
        targets,
        split["construction_model_ids"],
        split["test_model_ids"],
        split["budgets"],
    )


def reference_selection(probes: np.ndarray, n: int, seed: int) -> np.ndarray:
    """The items BestRand selects for this seed, using the reference's random streams."""
    scores = probes.astype(np.float64)
    pool = draw_pool(scores.shape[1], n, reference_rng(seed, "pool"), 4)
    within, _ = best_of_candidates(
        scores[:, pool], n, reference_rng(seed, "candidate_sampling"), 128, labels=pool
    )
    return pool[within]


def digest(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default=None, help="data directory (default: <repo>/data)")
    ap.add_argument("--replications", type=int, default=1000, help="for the end-to-end check")
    ap.add_argument("--benchmarks", nargs="+", default=None)
    ap.add_argument("--output", default=None, help="write the end-to-end comparison here (CSV)")
    args = ap.parse_args()

    root = data_root(args.out)
    raw = root / "raw" / "bestrand"
    ref = root / "raw" / "bestrand_reference"
    for name, path in FILES.items():
        download(f"{BASE}/{path}", ref / name)
    benchmarks = args.benchmarks or sorted(
        p.name for p in raw.iterdir() if (p / "split.json").exists()
    )

    # ---------------------------------------------------------------- 1. exact
    with (ref / "quick_expected.csv").open(encoding="utf-8", newline="") as handle:
        expected = [
            r
            for r in csv.DictReader(handle)
            if r["method"] == "BestRand" and r["benchmark"] in benchmarks
        ]
    data = {b: load(raw / b) for b in benchmarks}
    same_items = same_error = 0
    for row in expected:
        probes, targets, _, _, _ = data[row["benchmark"]]
        chosen = reference_selection(probes, int(row["budget"]), int(row["seed"]))
        same_items += digest(chosen) == row["selection_sha256"]
        values = targets.astype(np.float64)
        mae = float(np.abs(values[:, chosen].mean(axis=1) - values.mean(axis=1)).mean() * 100)
        same_error += math.isclose(mae, float(row["mae_pp"]), rel_tol=1e-9, abs_tol=1e-12)
    print(
        f"1. exact check: {same_items} of {len(expected)} selections identical to the reference; "
        f"{same_error} of {len(expected)} errors identical"
    )

    # ---------------------------------------------------------------- 2. end to end
    with (ref / "per_benchmark.csv").open(encoding="utf-8", newline="") as handle:
        published = {
            (r["benchmark"], r["method"], int(r["budget"])): r for r in csv.DictReader(handle)
        }
    methods = {
        "BestRand": Method("bestrand", (BestRand(probes=None),), Mean()),
        "Random": Method("srs", (SRS(),), Mean()),
    }
    print(
        f"\n2. end-to-end check: our replay ({args.replications:,d} replications) against the "
        "reference's 10,000 seeds. MAE in percentage points; z = difference / its standard error"
    )
    print(
        f"{'benchmark':14s} {'method':9s} " + " ".join(f"{'n=' + str(k):>22s}" for k in range(1, 7))
    )
    zs = []
    table = []
    for b in benchmarks:
        probes, targets, probe_ids, target_ids, budgets = data[b]
        frame = ItemFrame.of(str(j) for j in range(targets.shape[1]))
        history = ScoreMatrix(tuple(SystemKey("bestrand", m) for m in probe_ids), frame, probes)
        held_out = ScoreMatrix(tuple(SystemKey("bestrand", m) for m in target_ids), frame, targets)
        for label, method in methods.items():
            rows = summarise(
                replay(
                    method,
                    held_out,
                    budgets,
                    history=history,
                    replications=args.replications,
                    seed=0,
                )
            )
            cells = []
            for row in rows:
                theirs = published[(b, label, row.n)]
                their_mae = float(theirs["mae_mean_pp"])
                their_se = float(theirs["mae_seed_std_pp"]) / math.sqrt(int(theirs["seed_count"]))
                z = (100 * row.mae - their_mae) / math.hypot(100 * row.mae_se, their_se)
                zs.append(z)
                table.append(
                    {
                        "benchmark": b,
                        "method": label,
                        "budget": row.n,
                        "fraction": theirs["fraction"],
                        "ours_mae_pp": 100 * row.mae,
                        "ours_se_pp": 100 * row.mae_se,
                        "reference_mae_pp": their_mae,
                        "reference_se_pp": their_se,
                        "z": z,
                    }
                )
                cells.append(f"{100 * row.mae:6.3f} vs {their_mae:6.3f} ({z:+.1f})")
            print(f"{b:14s} {label:9s} " + " ".join(f"{c:>22s}" for c in cells), flush=True)
    z = np.asarray(zs)
    print(
        f"\n{len(z)} comparisons: mean z {z.mean():+.2f}, sd {z.std(ddof=1):.2f}, largest |z| {np.abs(z).max():.2f}, "
        f"{int((np.abs(z) > 2).sum())} beyond 2 (about {0.0455 * len(z):.0f} expected by chance)"
    )

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        print(f"comparison written to {out}")


if __name__ == "__main__":
    main()
