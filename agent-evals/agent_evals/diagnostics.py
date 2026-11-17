"""Validate official SWE-bench infrastructure; this is NOT an agent benchmark.

The upstream oracle deliberately applies a reference patch. Its score measures
the harness, not coding ability. No LLM is called or credited with this result.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

from inspect_ai import eval
from inspect_evals.swe_bench.solvers import swe_bench_oracle_solver

from agent_evals.runner import load_task, select_samples, summarize, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-id", default="astropy__astropy-12907")
    parser.add_argument("--output", type=Path, default=Path("results/harness-diagnostic"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "kind": "reference_patch_harness_diagnostic",
        "agent_performance": False,
        "sample_id": args.sample_id,
        "packages": {name: version(name) for name in ["inspect-ai", "inspect-evals", "swebench"]},
    }
    write_json(args.output / "diagnostic.json", result)
    try:
        task = load_task("swe_bench", {})
        select_samples(task, 1, [args.sample_id])
        logs = eval(task, solver=swe_bench_oracle_solver(), model="mockllm/model",
                    log_dir=str(args.output), time_limit=900, display="plain",
                    metadata={"kind": result["kind"], "agent_performance": False})
        result["logs"] = [summarize(log) for log in logs]
        result["status"] = "success" if logs and all(
            log.status == "success"
            and log.samples
            and all(sample.scores and not sample.error and all(
                score.value == 1.0 for score in sample.scores.values()
            ) for sample in log.samples)
            for log in logs
        ) else "error"
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
    write_json(args.output / "diagnostic.json", result)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "success" else 1)


if __name__ == "__main__":
    main()
