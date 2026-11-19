"""Replay subsetting methods on cached results, as described by a YAML config.

    uv run --no-sync python scripts/replay.py configs/replay_example.yaml

The config names the tasks, the split of systems into history and targets, the budgets, the
number of replications and the methods (including which confidence interval each uses). For
every target system, budget and replication, a method chooses items, the system's cached scores
on them are looked up, and its estimate is compared with its score on the whole task. Each
system gets its own estimate and interval. No endpoint is called.

The printed table then summarises how the method did over all target systems and replications:
  bias, (se)   mean error and its Monte Carlo standard error
  MAE, RMSE    mean absolute error, root mean squared error
  SRS RMSE     the RMSE a simple random sample of the same size has in theory
  effic.       (SRS RMSE / RMSE)^2; above 1 means better than simple random sampling
  cover, (se)  share of intervals containing the truth, and its Monte Carlo standard error
  p05          5th percentile over targets of each target's own coverage
  width        mean interval width
"""

from __future__ import annotations

import argparse

from efficient_evals.evaluate import load_study, run_study


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("config", help="path to a study config, e.g. configs/replay_example.yaml")
    ap.add_argument("--cache-dir", default=None, help="override the config's cache_dir")
    ap.add_argument("--output", default=None, help="override where the summary CSV is written")
    args = ap.parse_args()

    config = load_study(args.config)
    overrides = {
        key: value
        for key, value in (("cache_dir", args.cache_dir), ("output", args.output))
        if value is not None
    }
    if overrides:
        config = config.model_copy(update=overrides)
    results = run_study(config, progress=lambda line: print(line, flush=True))
    print(f"done: {len(results)} tasks in {sum(r.seconds for r in results):.0f} s")


if __name__ == "__main__":
    main()
