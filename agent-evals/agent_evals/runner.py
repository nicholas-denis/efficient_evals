"""Run a matched agent comparison and persist both results and failed attempts."""

import argparse
import csv
import importlib
import inspect
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from dotenv import load_dotenv
from inspect_ai import Task, eval
from inspect_ai.dataset import MemoryDataset
from inspect_ai.log import EvalLog

from agent_evals.agents import AGENTS

BENCHMARKS = {
    "swe_bench": "inspect_evals.swe_bench:swe_bench",
    "swe_bench_verified_mini": "inspect_evals.swe_bench:swe_bench_verified_mini",
}


def task_factory(name: str):
    module, factory = BENCHMARKS.get(name, name).split(":", 1)
    return getattr(importlib.import_module(module), factory)


def task_parameters(name: str, task_args: dict) -> dict:
    bound = inspect.signature(task_factory(name)).bind(**task_args)
    bound.apply_defaults()
    return dict(bound.arguments)


def load_task(name: str, task_args: dict) -> Task:
    """Additional inspect_evals benchmarks can be supplied as module:factory."""
    task = task_factory(name)(**task_args)
    if not isinstance(task, Task):
        raise TypeError("Benchmark factory must return an Inspect Task")
    return task


def select_samples(task: Task, limit: int, sample_ids: list[str] | None) -> list[str]:
    samples = list(task.dataset)
    # Match Inspect's positional IDs for datasets without their own IDs.
    for index, sample in enumerate(samples, start=1):
        if sample.id is None:
            sample.id = index
    ids = [str(sample.id) for sample in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("Benchmark sample IDs must be unique for a matched comparison")
    if sample_ids:
        by_id = {str(sample.id): sample for sample in samples}
        missing = set(sample_ids) - by_id.keys()
        if missing:
            raise ValueError(f"Unknown sample IDs: {sorted(missing)}")
        samples = [by_id[sample_id] for sample_id in sample_ids]
    elif limit:
        samples = samples[:limit]
    if not samples:
        raise ValueError("No samples selected")
    task.dataset = MemoryDataset(samples=samples, name=task.dataset.name,
                                 location=task.dataset.location, shuffled=task.dataset.shuffled)
    return [str(sample.id) for sample in samples]


def summarize(log: EvalLog) -> dict:
    samples = log.samples or []
    scored = [sample for sample in samples if sample.scores and not sample.error]
    result = {
        "status": "error" if any(sample.error for sample in samples) else log.status,
        "inspect_status": log.status,
        "log": log.location,
        "samples": len(samples),
        "scored": len(scored),
        "errors": sum(sample.error is not None for sample in samples),
        "limits_reached": sum(sample.limit is not None for sample in samples),
        "limit_types": dict(Counter(sample.limit.type for sample in samples if sample.limit)),
        "metrics": {},
        "usage": {name: usage.model_dump(mode="json") for name, usage in log.stats.model_usage.items()},
    }
    if log.results:
        result["metrics"] = {
            score.name: {name: metric.value for name, metric in score.metrics.items()}
            for score in log.results.scores
        }
    if log.error:
        result["error"] = log.error.message
    return result


def write_json(path: Path, data: object) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    temp.replace(path)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=os.environ.get("INSPECT_EVAL_MODEL"),
                   required=not os.environ.get("INSPECT_EVAL_MODEL"), help="Inspect model; defaults to INSPECT_EVAL_MODEL")
    p.add_argument("--model-base-url", default=os.environ.get("INSPECT_EVAL_MODEL_BASE_URL") or os.environ.get("OPENAI_BASE_URL"))
    p.add_argument("--model-args", type=json.loads,
                   default=json.loads(os.environ.get("INSPECT_EVAL_MODEL_ARGS", "{}")),
                   help="JSON provider arguments; defaults to INSPECT_EVAL_MODEL_ARGS")
    p.add_argument("--benchmark", default="swe_bench", help="Registered name or module:factory")
    p.add_argument("--task-args", type=json.loads, default={}, help="JSON arguments to the upstream task")
    p.add_argument("--agents", nargs="+", choices=list(AGENTS), default=list(AGENTS))
    p.add_argument("--limit", type=int, default=3, help="First N samples; 0 runs the full dataset")
    p.add_argument("--sample-ids", nargs="+", help="Explicit ordered IDs; overrides --limit")
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--token-limit", type=int, default=100000, help="Total tokens per sample")
    p.add_argument("--time-limit", type=int, default=1800, help="Seconds per sample")
    p.add_argument("--tool-timeout", type=int, default=210)
    p.add_argument("--max-samples", type=int, default=1, help="Concurrent samples")
    p.add_argument("--output", type=Path, help="New results directory; default results/<UTC timestamp>")
    p.add_argument("--prepare-only", action="store_true", help="Save configuration and sample selection without inference")
    return p


def run(args: argparse.Namespace) -> int:
    if args.limit < 0 or min(args.max_steps, args.token_limit, args.time_limit, args.tool_timeout, args.max_samples) < 1:
        raise ValueError("Limits must be positive (except --limit 0 means full dataset)")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or Path("results") / stamp
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "created_at": stamp,
        "command": sys.argv,
        "config": vars(args),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ["inspect-ai", "inspect-evals", "swebench", "langgraph", "pydantic-monty"]},
        "comparison_note": "Same base tools and prompt; Monty adds a Python coordination tool and its usage instructions.",
        "status": "preparing",
        "agents": {},
    }
    write_json(output / "manifest.json", manifest)
    frozen = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    (output / "requirements-freeze.txt").write_text(frozen.stdout)
    try:
        task = load_task(args.benchmark, args.task_args)
        manifest["task_parameters"] = task_parameters(args.benchmark, args.task_args)
        ids = select_samples(task, args.limit, args.sample_ids)
        manifest["sample_ids"] = ids
        manifest["task_metadata"] = task.metadata
        manifest["sandbox_images"] = {
            str(sample.id): (sample.metadata or {}).get("image_name") for sample in task.dataset
        }
        # Preserve sample selection and version info without copying reference answers.
        manifest["status"] = "prepared" if args.prepare_only else "running"
        write_json(output / "manifest.json", manifest)
    except Exception as exc:
        manifest.update(status="preparation_error", error=f"{type(exc).__name__}: {exc}")
        write_json(output / "manifest.json", manifest)
        print(manifest["error"], file=sys.stderr)
        return 1
    if args.prepare_only:
        print(f"Prepared {len(ids)} samples in {output}")
        return 0

    all_ok = True
    for name in args.agents:
        print(f"Evaluating {name}: {len(ids)} samples with {args.model}", flush=True)
        try:
            # A fresh upstream Task retains its setup, scorer, and sandbox config.
            agent_task = load_task(args.benchmark, args.task_args)
            select_samples(agent_task, args.limit, ids)
            agent_task.message_limit = None
            options = {"timeout": args.tool_timeout}
            if name != "inspect":
                options["max_steps"] = args.max_steps
            logs = eval(
                agent_task,
                solver=AGENTS[name](**options),
                model=args.model,
                model_args=args.model_args,
                model_base_url=args.model_base_url,
                log_dir=str(output / name),
                metadata={"agent_implementation": name, "comparison_sample_ids": ids},
                message_limit=None,
                turn_limit=args.max_steps,
                token_limit=args.token_limit,
                time_limit=args.time_limit,
                max_samples=args.max_samples,
                max_tasks=1,
                fail_on_error=False,
                retry_on_error=0,
                max_retries=2,
                timeout=120,
                display="plain",
            )
            manifest["agents"][name] = [summarize(log) for log in logs]
            if not logs or any(log.status != "success" or any(s.error for s in log.samples or []) for log in logs):
                all_ok = False
        except Exception as exc:
            all_ok = False
            manifest["agents"][name] = [{"status": "error", "error": f"{type(exc).__name__}: {exc}"}]
            print(f"{name}: {type(exc).__name__}: {exc}", file=sys.stderr)
        write_json(output / "manifest.json", manifest)
        write_summary(output, manifest)
    manifest["status"] = "completed" if all_ok else "incomplete"
    write_json(output / "manifest.json", manifest)
    print(f"Results: {output.resolve()}")
    return 0 if all_ok else 1


def write_summary(output: Path, manifest: dict) -> None:
    write_json(output / "summary.json", manifest["agents"])
    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["agent", "status", "samples", "scored", "errors", "limits_reached", "metrics", "error", "log"])
        writer.writeheader()
        for name, results in manifest["agents"].items():
            for result in results:
                writer.writerow({"agent": name, **{key: result.get(key, "") for key in writer.fieldnames if key != "agent"}})


def main() -> None:
    load_dotenv()
    raise SystemExit(run(parser().parse_args()))


if __name__ == "__main__":
    main()
