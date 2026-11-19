"""Run models on benchmarks through Inspect, reusing every score already in the result cache.

    uv run --no-sync python scripts/run.py configs/run_example.yaml
    uv run --no-sync python scripts/run.py configs/run_example.yaml --dry-run

The config names the benchmarks, the models, and optionally a method that chooses which items
to run and estimates the score on the whole benchmark from them. For every model and benchmark:

  1. the chosen items are looked up in the result cache;
  2. only the missing ones are sent to the model, through Inspect;
  3. every score that comes back is stored at once;
  4. the benchmark score is estimated from the chosen items' scores.

Running the same config a second time finds everything in the cache and makes no calls.
`--dry-run` shows how many calls a run would make without making any.

The API key is read from the environment or from a `.env` file in the folder you run from; the
config holds only the name of the variable. Needs the inspect extra:
    uv pip install -e ".[dev,inspect]"

Printed for each model and benchmark:
  n, N       items the estimate is based on, and items in the benchmark
  estimate   the estimated score on the whole benchmark, with its interval if the method has one
  kind       what the interval rests on: design (random sampling), assumed (forced), none
  cached     chosen items found in the cache
  called     chosen items run now
  failed     chosen items whose calls failed (nothing is estimated from an incomplete set)
"""

from __future__ import annotations

import argparse
import sys

from efficient_evals.adapters.inspect import InspectBackend
from efficient_evals.run import CallsFailed, format_rows, load_run, run_evaluations


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("config", help="path to a run config, e.g. configs/run_example.yaml")
    ap.add_argument(
        "--dry-run", action="store_true", help="show what would be called; call nothing"
    )
    ap.add_argument("--output", default=None, help="override where the results CSV is written")
    args = ap.parse_args()

    config = load_run(args.config)
    changes = {}
    if args.dry_run:
        changes["dry_run"] = True
    if args.output is not None:
        changes["output"] = args.output
    if changes:
        config = config.model_copy(update=changes)

    def say(line: str) -> None:
        print(line, flush=True)

    try:
        rows = run_evaluations(config, InspectBackend(), progress=say)
    except KeyboardInterrupt:
        say("interrupted. Scores obtained so far are in the cache; run again to continue.")
        return 130
    except CallsFailed as problem:
        say(f"stopped: {problem}")
        say("Scores obtained before the failure are in the cache; run again to continue.")
        return 1
    say(format_rows(rows))
    if config.output:
        say(f"results written to {config.output}")
    return 1 if any(row.status.startswith("failed") for row in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
