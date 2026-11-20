"""Run a shared efficient-evals YAML config with CLI agents or native Inspect."""

import argparse
import json
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from efficient_evals.adapters.inspect import InspectBackend
from efficient_evals.run import CallsFailed, format_rows, load_run, run_evaluations

from .efficient_backend import CLIBackend
from .ppi import register_ppi
from .runner import PROJECT_ROOT
from .runner import parser as agent_parser

POSITIVE_OPTIONS = (
    "max_steps",
    "tool_timeout",
    "token_limit",
    "time_limit",
    "max_samples",
    "batch_size",
)


def main(argv: list[str] | None = None) -> int:
    load_dotenv(find_dotenv(usecwd=True))
    load_dotenv(PROJECT_ROOT / ".env")
    options = agent_parser().parse_args([])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="shared efficient-evals run YAML")
    parser.add_argument(
        "--native", action="store_true", help="use the benchmark's native Inspect solver"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="show which runs would make new calls"
    )
    parser.add_argument("--output", type=Path, help="override the results CSV path")
    parser.add_argument("--agents-config", type=Path, default=options.agents_config)
    parser.add_argument("--model-base-url", default=options.model_base_url)
    parser.add_argument("--model-args", type=json.loads, default=options.model_args)
    parser.add_argument("--build-agent-images", action="store_true")
    parser.add_argument("--agent-dockerfile", type=Path, default=options.agent_dockerfile)
    parser.add_argument("--codex-binary", type=Path)
    for name in POSITIVE_OPTIONS:
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(options, name))
    args = parser.parse_args(argv)

    register_ppi()
    try:
        config = load_run(args.config)
        if args.dry_run:
            config.dry_run = True
        if args.output:
            config.output = str(args.output)
        if args.native:
            backend = InspectBackend()
        else:
            for name in POSITIVE_OPTIONS:
                if getattr(args, name) < 1:
                    parser.error("--" + name.replace("_", "-") + " must be positive")
            for name in (vars(args).keys() & vars(options).keys()) - {"output"}:
                setattr(options, name, getattr(args, name))
            backend = CLIBackend(options)
            config = backend.configure(config)

        rows = run_evaluations(config, backend, progress=lambda line: print(line, flush=True))
    except KeyboardInterrupt:
        print("Interrupted. Scores obtained so far are in the cache.")
        return 130
    except (CallsFailed, KeyError, OSError, ValueError) as error:
        print(f"Stopped: {error}")
        return 1
    print(format_rows(rows))
    return int(any(row.status.startswith("failed") for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
