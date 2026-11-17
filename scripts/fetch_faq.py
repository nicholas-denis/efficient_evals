# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow"]
# ///
"""Fetch the curated datasets of Wu, Nair & Candes (FAQ paper) at a pinned commit and convert them to format v0.

    uv run scripts/fetch_faq.py [--out DATA_DIR]

Source: https://github.com/skbwu/efficiently-evaluating-llms (Apache-2.0), scraped by the authors from the
Open LLM Leaderboard v2. Each suite has M1.csv (older systems) and M2.csv (newer systems); columns are
`model, created_date, sha`, then one 0/1 column per item.

Raw zips go to <data>/raw/faq/. Converted data goes to <data>/v0/faq/<benchmark>/, where the second suite
(BBH + GPQA + IFEval + MATH + MuSR) is split into its five benchmarks by column prefix.
"""

from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from _common import data_root, download, report, write_v0

COMMIT = "7debecf3f8cf1d8181fb3ec50c326d64cbcf5e7e"  # 2026-10-29
BASE = (
    f"https://raw.githubusercontent.com/skbwu/efficiently-evaluating-llms/{COMMIT}/data/processed"
)
SUITES = {
    "mmlu-pro": ("mmlu-pro.zip", "mmlu-pro.zip"),
    "bbh_gpqa_ifeval_math_musr": (
        "bbh%2Bgpqa%2Bifeval%2Bmath%2Bmusr.zip",
        "bbh+gpqa+ifeval+math+musr.zip",
    ),
}
ID_COLS = 3  # model, created_date, sha


def read_matrix(zf: zipfile.ZipFile, member: str) -> tuple[list[str], list[list[str]], np.ndarray]:
    """One CSV from the zip: item column names, the three id columns per row, and a uint8 score matrix."""
    with zf.open(member) as f:
        reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8", newline=""))
        header = next(reader)
        ids: list[list[str]] = []
        rows: list[np.ndarray] = []
        for row in reader:
            if not row:
                continue
            vals = np.array(row[ID_COLS:], dtype=np.float64)  # raises on a blank (missing) cell
            if not np.isin(vals, (0.0, 1.0)).all():
                raise ValueError(f"{member}: non-binary score for {row[0]}")
            ids.append(row[:ID_COLS])
            rows.append(vals.astype(np.uint8))
    return header[ID_COLS:], ids, np.vstack(rows)


def find_member(zf: zipfile.ZipFile, name: str) -> str:
    hits = [m for m in zf.namelist() if Path(m).name == name and "__MACOSX" not in m]
    if len(hits) != 1:
        raise RuntimeError(f"expected exactly one {name} in the zip, found {hits}")
    return hits[0]


def split_column(col: str) -> tuple[str, str, str]:
    """`bbh_boolean_expressions_0` -> (benchmark `bbh`, subset `boolean_expressions`, index `0`)."""
    head, _, index = col.rpartition("_")
    bench, _, subset = head.partition("_")
    return bench, subset, index


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default=None, help="data directory (default: <repo>/data)")
    args = ap.parse_args()
    root = data_root(args.out)

    for suite, (url_name, file_name) in SUITES.items():
        zpath = download(f"{BASE}/{url_name}", root / "raw" / "faq" / file_name)
        with zipfile.ZipFile(zpath) as zf:
            cols1, ids1, m1 = read_matrix(zf, find_member(zf, "M1.csv"))
            cols2, ids2, m2 = read_matrix(zf, find_member(zf, "M2.csv"))
        if cols1 != cols2:
            raise RuntimeError(f"{suite}: M1 and M2 have different item columns")
        scores = np.vstack([m1, m2])
        systems = pd.DataFrame(ids1 + ids2, columns=["system_id", "date", "sha"])
        systems["faq_file"] = ["M1"] * len(ids1) + ["M2"] * len(ids2)
        systems["date"] = pd.to_datetime(systems["date"], utc=True)
        if systems["system_id"].duplicated().any():
            raise RuntimeError(f"{suite}: a system appears twice across M1 and M2")

        if suite == "mmlu-pro":
            groups = {"mmlu-pro": list(range(len(cols1)))}
            parts = [("", c) for c in cols1]
        else:
            split = [split_column(c) for c in cols1]
            groups = {}
            for j, (bench, _, _) in enumerate(split):
                groups.setdefault(bench, []).append(j)
            parts = [(subset, index) for _, subset, index in split]

        for bench, idx in groups.items():
            items = pd.DataFrame(
                {
                    "item_id": [cols1[j] for j in idx],
                    "subset": [parts[j][0] or None for j in idx],
                    "source_index": [int(parts[j][1]) for j in idx],
                }
            )
            meta = write_v0(
                root / "v0" / "faq" / bench,
                scores[:, idx],
                items,
                systems,
                {
                    "source": "faq",
                    "benchmark": bench,
                    "score_meaning": "correctness (0/1) as recorded by the Open LLM Leaderboard v2",
                    "provenance": {
                        "repo": "https://github.com/skbwu/efficiently-evaluating-llms",
                        "commit": COMMIT,
                        "file": f"data/processed/{file_name}",
                        "harness": "Open LLM Leaderboard v2 (lm-evaluation-harness)",
                        "paper": "arXiv:2601.20251",
                    },
                    "licence": "Apache-2.0 (repository); benchmark content keeps its own terms",
                    "notes": "systems.faq_file: M1 = older (historical) systems, M2 = newer systems, as split by the authors",
                },
            )
            print(report(meta))


if __name__ == "__main__":
    main()
