# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow"]
# ///
"""Do BestRand-Data and the FAQ data agree where they describe the same systems and items?

    uv run scripts/check_bestrand_vs_faq.py [--out DATA_DIR]

Both come from the Open LLM Leaderboard v2. Systems are matched by name (BestRand's `source_id` is the
leaderboard name plus "-details"); items by (subset, source_index). For each matched system we compare
the two score vectors. A control compares each system with a different, randomly chosen system, to show
what agreement looks like when the rows do not belong together.
"""

from __future__ import annotations

import argparse

import numpy as np
from _common import data_root, read_v0

SHARED = ("mmlu-pro", "bbh", "gpqa", "ifeval", "math", "musr")


def norm(s: object) -> str:
    return "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s).replace("-", "_")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = data_root(args.out) / "v0"
    rng = np.random.default_rng(0)

    print(
        f"{'benchmark':9s} {'sys B':>6s} {'sys F':>6s} {'both':>6s} {'items B':>7s} {'items F':>7s} {'both':>6s} "
        f"{'identical':>9s} {'>=99%':>6s} {'median':>7s} {'min':>6s} {'cells differ':>12s} {'control':>8s}"
    )
    for bench in SHARED:
        sb, _, ib, yb, _ = read_v0(root / "bestrand" / bench)
        sf, _, i_f, yf, _ = read_v0(root / "faq" / bench)

        b_names = yb["source_id"].str.removesuffix("-details")
        f_row = {name: r for r, name in enumerate(yf["system_id"])}
        pairs = [(rb, f_row[name]) for rb, name in enumerate(b_names) if name in f_row]

        b_key = [(norm(s), int(k)) for s, k in zip(ib["subset"], ib["source_index"])]
        f_col = {
            (norm(s), int(k)): c for c, (s, k) in enumerate(zip(i_f["subset"], i_f["source_index"]))
        }
        if bench == "bbh":  # FAQ subsets carry no prefix; BestRand's come from the task name
            b_key = [
                (norm(t).removeprefix("bbh_"), k) for t, (_, k) in zip(ib["source_task"], b_key)
            ]
        if bench in ("math", "musr"):
            b_key = [
                (norm(t).removeprefix(bench + "_"), k)
                for t, (_, k) in zip(ib["source_task"], b_key)
            ]
        cols = [(cb, f_col[key]) for cb, key in enumerate(b_key) if key in f_col]
        if not pairs or not cols:
            print(
                f"{bench:9s} no overlap found (systems {len(pairs)}, items {len(cols)}); "
                f"example keys B {b_key[:2]} F {list(f_col)[:2]}"
            )
            continue

        rb, rf = (np.array(x) for x in zip(*pairs))
        cb, cf = (np.array(x) for x in zip(*cols))
        a = sb[np.ix_(rb, cb)]
        b = sf[np.ix_(rf, cf)]
        agree = (a == b).mean(axis=1)
        shuffled = rng.permutation(len(rf))
        shuffled[shuffled == np.arange(len(rf))] = (
            shuffled[shuffled == np.arange(len(rf))] + 1
        ) % len(rf)
        control = (a == b[shuffled]).mean()
        print(
            f"{bench:9s} {len(yb):6,d} {len(yf):6,d} {len(pairs):6,d} {len(ib):7,d} {len(i_f):7,d} {len(cols):6,d} "
            f"{(agree == 1).mean():9.3f} {(agree >= 0.99).mean():6.3f} {np.median(agree):7.4f} {agree.min():6.3f} "
            f"{1 - (a == b).mean():12.5f} {control:8.3f}"
        )


if __name__ == "__main__":
    main()
