"""Summarise the CSV of a replay study: accuracy, interval coverage and interval width together.

    uv run --no-sync python scripts/summarize_study.py reports/tinybenchmarks_small_tasks.csv
    uv run --no-sync python scripts/summarize_study.py reports/tinybenchmarks_small_tasks.csv --by-task

A study (scripts/replay.py) writes one row per task, method and budget, and one per interval
when a method computes several. This prints, for each method and budget, four measures side
by side, because none of them means much alone:

  MAE          mean absolute error of the estimate, in score points (0.02 = 2 points)
  efficiency   (RMSE of a simple random sample of the same size / RMSE of the method)^2;
               above 1 means more accurate than simple random sampling
  coverage     share of the method's 95% intervals that contain the true score
  width        mean width of those intervals, in score points

Coverage and width are given for every interval a method computed, labelled with the
interval's name and what it rests on (design, model, assumed). A method that uses predictions
is listed with the estimator its setup resolved to.

Each cell is the median over the study's tasks, with the lowest and highest task in brackets.
A median over tasks is a summary for comparing methods, not a result for any benchmark: use
--by-task for the per-task numbers, which are what the CSV holds.

Reading them together: a method is only better than simple random sampling if its efficiency
is above 1 AND its interval is honest (coverage near the stated level) AND no wider than it
needs to be. An interval that covers 99.8% at twice the width is not a good interval.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

MEASURES = [
    ("mae", "MAE", "{:.4f}"),
    ("efficiency", "efficiency", "{:.2f}"),
    ("coverage", "coverage", "{:.3f}"),
    ("width", "width", "{:.3f}"),
]


def cell(values: pd.Series, fmt: str) -> str:
    values = values.dropna()
    if values.empty:
        return "-"
    middle, low, high = values.median(), values.min(), values.max()
    return f"{fmt.format(middle)} [{fmt.format(low)}, {fmt.format(high)}]"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("csv", help="summary CSV written by scripts/replay.py")
    ap.add_argument("--by-task", action="store_true", help="also print every task separately")
    args = ap.parse_args()

    data = pd.read_csv(args.csv)
    for column in ("interval", "interval_kind", "estimator", "suite"):  # absent in older files
        if column not in data:
            data[column] = ""
        data[column] = data[column].fillna("")
    methods = list(dict.fromkeys(data["method"]))  # in the order of the study config
    tasks = list(dict.fromkeys(data["task"]))
    print(f"{args.csv}: {len(tasks)} tasks ({', '.join(tasks)}); level {0.95:.0%} intervals")
    resolved = data[data["estimator"] != ""].drop_duplicates("method")
    for _, row in resolved.iterrows():
        print(f"  {row['method']}: {row['estimator']}")
    print("Each cell: median over tasks [lowest task, highest task].\n")

    # accuracy does not depend on the interval: one row per task, method and budget
    accuracy = data.drop_duplicates(["suite", "task", "method", "n"])
    # coverage and width: one line per method and interval
    several = data.groupby("method")["interval"].nunique().max() > 1
    data["line"] = data["method"]
    if several:
        named = data["interval"] != ""
        data.loc[named, "line"] = (
            data["method"] + " [" + data["interval"] + ", " + data["interval_kind"] + "]"
        )[named]
    lines = list(dict.fromkeys(data["line"]))
    for column, title, fmt in MEASURES:
        by_interval = column in ("coverage", "width")
        source, key, order = (data, "line", lines) if by_interval else (accuracy, "method", methods)
        table = (
            source.groupby([key, "n"])[column]
            .apply(lambda values, fmt=fmt: cell(values, fmt))
            .unstack("n")
            .reindex(order)
        )
        table.columns = [f"n = {n}" for n in table.columns]
        print(f"{title}")
        print(table.to_string())
        print()
    if args.by_task:
        for task in tasks:
            rows = data[data["task"] == task]
            print(
                f"--- {task}: {int(rows['items'].iloc[0]):,d} items, {int(rows['targets'].iloc[0])} target systems"
            )
            columns = ["method", "n", "mae", "efficiency", "coverage", "width", "bias"]
            if several:
                columns.insert(2, "interval")
            shown = rows[columns]
            print(shown.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
