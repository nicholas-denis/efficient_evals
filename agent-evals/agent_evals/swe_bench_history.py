"""Import published SWE-bench Verified outcomes as PPI history."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from urllib.request import urlopen

from efficient_evals.adapters.inspect import InspectBackend
from efficient_evals.data import ResultCache, SystemKey
from efficient_evals.run import load_run
from efficient_evals.run.config import load_definitions
from efficient_evals.run.evaluate import dataset_items

from .ppi import register_ppi

BENCHMARK = "swe_bench_verified"
SUBMISSIONS = {
    "20241016_composio_swekit": 203,
    "20241212_google_jules_gemini_2.0_flash_experimental": 261,
    "20241213_devlo": 291,
    "20250522_sweagent_claude-4-sonnet-20250514": 333,
    "20251205_sonar-foundation-agent_claude-opus-4-5": 396,
}


def read_scores(url: str, item_ids: set[str], expected_resolved: int) -> dict[str, float]:
    with urlopen(url, timeout=30) as response:
        report = json.load(response)
    if not isinstance(report, dict):
        raise ValueError(f"Unexpected leaderboard report at {url}")
    resolved = report.get("resolved")
    if (
        report.get("no_generation") != []
        or report.get("no_logs") != []
        or not isinstance(resolved, list)
        or len(resolved) != expected_resolved
        or any(not isinstance(item, str) for item in resolved)
    ):
        raise ValueError(f"Unexpected or incomplete leaderboard results at {url}")
    solved = set(resolved)
    if len(solved) != expected_resolved or not solved <= item_ids:
        raise ValueError(f"Duplicate or unknown resolved IDs at {url}")
    return {item: float(item in solved) for item in sorted(item_ids)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="run YAML defining the benchmark and cache location"
    )
    args = parser.parse_args(argv)
    register_ppi()
    try:
        config = load_run(args.config)
        spec = load_definitions(config.definitions)[BENCHMARK]
        archive = spec.borrowed_history
        if (
            spec.inspect is None
            or spec.inspect.args.get("dataset") != "princeton-nlp/SWE-bench_Verified"
            or archive is None
            or archive.context.get("harness") != "swe-bench-leaderboard"
            or archive.context.get("split") != "verified"
        ):
            raise ValueError(
                "The benchmark must define SWE-bench Verified and its leaderboard history"
            )
        revision = archive.context["revision"]
        base = f"https://raw.githubusercontent.com/SWE-bench/experiments/{revision}/evaluation/verified"

        with closing(ResultCache(config.cache_dir)) as cache:
            _, frame = dataset_items(cache, config.cache_dir, spec, InspectBackend())
            if len(frame) != 500:
                raise ValueError(f"Expected the full 500-item Verified frame, got {len(frame)}")
            ids = set(frame)
            results = {}
            for submission, count in SUBMISSIONS.items():
                url = f"{base}/{submission}/results/results.json"
                results[submission] = (read_scores(url, ids, count), url)
            for submission, (scores, url) in results.items():
                cache.put(
                    archive.task or spec.task,
                    SystemKey("swe-bench-leaderboard", submission),
                    scores,
                    archive.context,
                    source=url,
                )
                print(f"{submission}: {SUBMISSIONS[submission]}/{len(ids)} resolved")
    except (KeyError, OSError, ValueError) as error:
        print(f"History import failed: {error}")
        return 1
    print(f"Stored {len(results)} complete history runs in {config.cache_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
