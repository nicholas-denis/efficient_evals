"""Replay predictors on cached results, as described by a YAML config.

    uv run --no-sync python scripts/replay_predictors.py configs/predictors_leaderboard_suite.yaml

A predictor gives a system's expected score on every item of a benchmark. This measures the
predictions themselves, before any estimator is built on them. For each task, predictor and
number n of observed items, the target systems' scores on n random items are shown to the
predictor (with their full results on the other tasks, for a predictor that learns across
benchmarks), and its predictions for the items that were not shown are compared with the
scores. No endpoint is called.

The printed lines and the CSV give, per task, predictor and n:
  Brier        mean squared difference between prediction and score on the unseen items
  log loss     the logarithmic score there (for right/wrong scores)
  score MAE    mean absolute error of the benchmark score the predictions imply, keeping the
               observed scores (the plug-in estimate)
  bias         the mean of that error
  plain mean   the same error for the mean of the n observed items
  kept         for selected_sources: history systems kept per target, and the share of them
               kept in every resample
"""

from __future__ import annotations

import argparse

from efficient_evals.evaluate import load_predictor_study, run_predictor_study


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("config", help="path to a predictor study config")
    ap.add_argument("--cache-dir", default=None, help="override the config's cache_dir")
    ap.add_argument("--output", default=None, help="override where the CSV is written")
    args = ap.parse_args()

    config = load_predictor_study(args.config)
    overrides = {
        key: value
        for key, value in (("cache_dir", args.cache_dir), ("output", args.output))
        if value is not None
    }
    if overrides:
        config = config.model_copy(update=overrides)
    rows, skipped = run_predictor_study(config, progress=lambda line: print(line, flush=True))
    for what, why in skipped.items():
        print(f"left out: {what}: {why}")
    print(f"done: {len(rows)} rows" + (f", written to {config.output}" if config.output else ""))


if __name__ == "__main__":
    main()
