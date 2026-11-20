"""Run the shared framework's selected items through the existing CLI agent harness."""

import argparse
import hashlib
import json
import os
import shutil
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from inspect_ai.log import read_eval_log
from inspect_ai.model import GenerateConfig

from efficient_evals.adapters.inspect import InspectBackend, scores_from_log
from efficient_evals.run.config import BenchmarkSpec, ModelSpec, RunConfig
from efficient_evals.run.evaluate import RunOutcome

from . import cli_adapter, runner, suite
from .cli_adapter import load_cli_configs


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CLIBackend(InspectBackend):
    """Use Inspect task IDs and scoring with the branch's CLI execution and image batching."""

    def __init__(self, options: argparse.Namespace) -> None:
        super().__init__()
        self.options = options
        self.profiles = load_cli_configs(options.agents_config)
        self.model_profiles: dict[str, str] = {}

    def configure(self, config: RunConfig) -> RunConfig:
        """Give CLI runs distinct cache identities covering the agent, model and budgets."""
        options = self.options
        runtime = None
        if options.build_agent_images:
            executable = options.codex_binary or shutil.which("codex")
            codex_files = {}
            if executable:
                binary = Path(executable).resolve()
                codex_files["codex"] = file_digest(binary)
                for name in ("codex-exec-server", "codex-code-mode-host"):
                    path = binary.parent / name
                    if path.is_file():
                        codex_files[name] = file_digest(path)
            runtime = {
                "files": {
                    path.name: file_digest(path)
                    for path in options.agent_dockerfile.resolve().parent.iterdir()
                    if path.is_file()
                },
                "dockerfile": options.agent_dockerfile.name,
                "codex": codex_files,
            }
        model_base_url = self.model_base_url(config)
        harness = file_digest(Path(cli_adapter.__file__))
        models = []
        for model in config.models:
            name = model.name
            if name not in self.profiles:
                raise ValueError(f"Set models[].name to a CLI profile: {', '.join(self.profiles)}")
            profile = self.profiles[name]
            model_id = config.endpoint.inspect_name(model)
            identity = {
                "model": model_id,
                "model_base_url": model_base_url,
                "model_args": options.model_args,
                "endpoint": config.endpoint.model_dump(),
                "command": profile.command,
                "cwd": profile.cwd,
                "environment": dict(profile.environment),
                "model_bridge": profile.model_bridge,
                "uploads": [
                    (upload.destination, upload.executable, file_digest(upload.source))
                    for upload in profile.files
                ],
                "budgets": [
                    options.max_steps,
                    options.tool_timeout,
                    options.token_limit,
                    options.time_limit,
                ],
                "runtime": runtime,
                "harness": harness,
                "versions": [version(name) for name in ("inspect-ai", "inspect-evals", "swebench")],
            }
            encoded = json.dumps(identity, sort_keys=True).encode()
            cache_name = f"{name}@{hashlib.sha256(encoded).hexdigest()[:16]}"
            self.model_profiles[cache_name] = name
            models.append(model.model_copy(update={"provider": "cli-agent", "name": cache_name}))
        if len({model.system for model in models}) != len(models):
            raise ValueError("The run contains duplicate CLI configurations")
        return config.model_copy(update={"models": models})

    def model_base_url(self, config: RunConfig) -> str | None:
        env_name = config.endpoint.base_url_env
        return os.environ.get(env_name) if env_name else self.options.model_base_url

    def run(
        self, spec: BenchmarkSpec, model: ModelSpec, item_ids: Sequence[str], config: RunConfig
    ) -> RunOutcome:
        assert spec.inspect is not None
        name = self.model_profiles[model.system.model]
        task = spec.inspect.task
        if ":" not in task:
            package, _, factory = task.partition("/")
            task = f"{package}.{factory}:{factory}"
        unknown = spec.generate.keys() - GenerateConfig.model_fields.keys()
        if unknown:
            raise ValueError(f"Unsupported Inspect generation settings: {sorted(unknown)}")
        generate = dict(spec.generate)
        endpoint = config.endpoint
        for field, value in (
            ("extra_headers", endpoint.headers or None),
            ("max_connections", endpoint.max_connections),
            ("max_retries", endpoint.max_retries),
            ("attempt_timeout", endpoint.request_timeout),
        ):
            if value is not None:
                generate[field] = value

        output = Path(config.log_dir) / f"cli-{name}-{uuid4().hex}"
        options = argparse.Namespace(**vars(self.options))
        options.benchmark = task
        options.task_args = spec.inspect.args
        options.sample_ids = list(item_ids)
        options.agents = [name]
        options.output = output
        options.model = endpoint.inspect_name(model)
        options.model_base_url = self.model_base_url(config)
        options.generate = {**generate, "log_format": "eval"}

        interrupted = False
        problem = "The CLI harness did not return a score"
        try:
            if options.build_agent_images:
                suite.run_suite(options)
            else:
                runner.run(options)
        except KeyboardInterrupt:
            interrupted = True
        except Exception as exc:
            problem = f"{type(exc).__name__}: {exc}"

        scorer, _, field = (spec.inspect.scorer or "").partition("/")
        scores: dict[str, float] = {}
        failed: dict[str, str] = {}
        log_paths = []
        root = output / "batches" if options.build_agent_images else output
        runs = sorted(root.glob("*")) if options.build_agent_images else [root]
        wanted = set(item_ids)
        for run in runs:
            for path in sorted((run / name).glob("*.eval")):
                log_paths.append(path)
                log = read_eval_log(path)
                logged = [
                    str(sample.id) for sample in log.samples or [] if str(sample.id) in wanted
                ]
                values, errors = scores_from_log(log, logged, scorer, field or None)
                scores.update(values)
                failed.update(errors)
                interrupted |= log.status == "cancelled"
            manifest = run / "manifest.json"
            if manifest.is_file():
                record = json.loads(manifest.read_text())
                for entry in record.get("agents", {}).get(name, []):
                    if entry.get("error"):
                        problem = entry["error"]
                if record.get("error"):
                    problem = record["error"]
                for item in record.get("sample_ids", []):
                    if item in wanted and item not in scores:
                        failed.setdefault(item, problem)
        for item in item_ids:
            if item not in scores:
                failed.setdefault(item, problem)
            else:
                failed.pop(item, None)
        location = log_paths[0] if len(log_paths) == 1 else output
        return RunOutcome(scores, failed, str(location), "agent-evals CLI harness", interrupted)
