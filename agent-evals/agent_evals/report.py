"""Export completed native Inspect logs into reviewable comparison artifacts."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from inspect_ai.log import read_eval_log

from agent_evals.runner import summarize, write_json, write_summary


def export(directory: Path) -> None:
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] not in {"completed", "incomplete"}:
        raise ValueError("Wait for the evaluation to finish before exporting its report")
    rows = []
    agent_rows = []
    for agent in manifest["config"]["agents"]:
        observable = manifest.get("cli_agents", {}).get(agent, {}).get("model_bridge", True)
        logs = [read_eval_log(path) for path in sorted((directory / agent).glob("*.eval"))]
        if not logs:
            continue
        manifest["agents"][agent] = [summarize(log) for log in logs]
        resolved = errors = limited = scored = 0
        has_resolution_metric = False
        tool_counts: Counter = Counter()
        for log in logs:
            for sample in log.samples or []:
                scores = {name: score.value for name, score in (sample.scores or {}).items()}
                resolved += scores.get("swe_bench_scorer") == 1.0 and not sample.error
                has_resolution_metric |= "swe_bench_scorer" in scores
                scored += bool(scores) and not sample.error
                errors += bool(sample.error)
                limited += sample.limit is not None
                calls = Counter(call.function for message in sample.messages
                                for call in getattr(message, "tool_calls", []) or [])
                tool_counts.update(calls)
                patches = []
                for name, score in (sample.scores or {}).items():
                    patch = (score.metadata or {}).get("model_patch")
                    if isinstance(patch, str) and patch:
                        key = f"{sample.id}:{sample.epoch}:{name}"
                        digest = hashlib.sha256(key.encode()).hexdigest()[:10]
                        filename = f"{quote(str(sample.id), safe='')[:120]}-epoch{sample.epoch}-{digest}.patch"
                        path = directory / "patches" / agent / filename
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(patch)
                        patches.append(str(path.relative_to(directory)))
                rows.append({
                    "agent": agent,
                    "model": manifest["config"]["model"],
                    "sample_id": sample.id,
                    "epoch": sample.epoch,
                    "scores": json.dumps(scores),
                    "error": sample.error.message if sample.error else "",
                    "limit_type": sample.limit.type if sample.limit else "",
                    "turns": sample.turn_count,
                    "total_tokens": sum(usage.total_tokens for usage in sample.model_usage.values()) if observable else None,
                    "model_usage_observable": observable,
                    "seconds": sample.total_time,
                    "tool_calls": json.dumps(dict(calls)),
                    "patch_files": json.dumps(patches),
                })
        agent_rows.append((agent, resolved if has_resolution_metric else "n/a", scored, errors, limited, dict(tool_counts)))
    write_json(directory / "manifest.json", manifest)
    write_summary(directory, manifest)
    write_json(directory / "samples.json", rows)
    if rows:
        with (directory / "samples.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = [
        "# Evaluation results", "",
        f"Model: `{manifest['config']['model']}`. Endpoint: `{manifest['config']['model_base_url']}`.", "",
        f"Benchmark: `{manifest['config']['benchmark']}`; {len(manifest['sample_ids'])} matched instances per agent.", "",
        "| Agent | SWE-bench resolved | Scored | Errors | Limits reached |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for agent, resolved, scored, errors, limited, calls in agent_rows:
        lines.append(f"| {agent} | {resolved} | {scored} | {errors} | {limited} |")
    lines.extend([
        "", "The selection and dataset revision are recorded in `manifest.json`. A small pilot",
        "does not provide a representative estimate of overall benchmark performance.",
        f"Each agent had {manifest['config']['token_limit']:,} cumulative tokens (including cached",
        f"input), {manifest['config']['max_steps']} model turns, and {manifest['config']['time_limit']:,} seconds per sample. A reached limit is recorded",
        "separately from errors; the upstream scorer grades the patch available at termination.",
        "Token and model-call budgets apply to bridged requests. For opaque CLIs,",
        "internal model usage is unobserved and these model budgets cannot be enforced.",
        "", "See `samples.csv` for per-instance scores, limits, tool calls, usage and patch paths.",
        "Generated patches are exported under `patches/`. Native `.eval` logs contain",
        "model traffic and upstream grading explanations. External CLI tool activity",
        "is available only when the CLI logs it; opaque CLI token usage is left blank.", "",
    ])
    (directory / "report.md").write_text("\n".join(lines))
    print(f"Exported {len(rows)} sample records to {directory}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    export(parser.parse_args().directory)


if __name__ == "__main__":
    main()
