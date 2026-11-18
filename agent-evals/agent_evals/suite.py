"""Run matched batches while retaining results and reclaiming only new images/cache."""

import copy
import json
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

from inspect_ai.log import read_eval_log

from .runner import load_task, select_samples, run, summarize, write_json, write_summary
from .cli_adapter import load_cli_configs
from .images import IMAGE_TEMPLATE, build_images


def run_parallel_batch(args, names):
    """Build four images once, then evaluate both agents in isolated processes."""
    args.output.mkdir(parents=True, exist_ok=False)
    record = {"status": "preparing", "sample_ids": args.sample_ids, "workers": {}}
    path = args.output / "manifest.json"
    write_json(path, record)
    try:
        task = load_task(args.benchmark, args.task_args)
        select_samples(task, args.limit, args.sample_ids)
        record["base_images"] = {str(s.id): s.metadata["image_name"] for s in task.dataset}
        record["agent_images"] = build_images(task, args.agent_dockerfile,
                                               args.output / "image-builds", args.codex_binary)
        processes = {}
        with ExitStack() as stack:
            for name in names:
                options = copy.deepcopy(args)
                options.agents = [name]
                options.output = args.output / "workers" / name
                options.build_agent_images = False
                options.task_args = dict(args.task_args, image_name_template=IMAGE_TEMPLATE)
                config_file = args.output / f"{name}-worker.json"
                write_json(config_file, vars(options))
                console = stack.enter_context((args.output / f"{name}-console.txt").open("w"))
                process = subprocess.Popen([sys.executable, "-m", "agent_evals.worker", str(config_file)],
                                           stdout=console, stderr=subprocess.STDOUT)
                processes[name] = process
                record["workers"][name] = {"pid": process.pid, "output": str(options.output)}
            record["status"] = "running"
            write_json(path, record)
            # All workers are launched before waiting; each has its own Inspect
            # context and up to max_samples containers, sharing no agent state.
            for name, process in processes.items():
                record["workers"][name]["exit_code"] = process.wait()
                child_root = args.output / "workers" / name
                child_manifest = child_root / "manifest.json"
                if child_manifest.exists():
                    child = json.loads(child_manifest.read_text())
                    record["workers"][name]["status"] = child["status"]
                    record["task_parameters"] = child.get("task_parameters", {})
                source = child_root / name
                if source.exists():
                    shutil.copytree(source, args.output / name, dirs_exist_ok=True)
                write_json(path, record)
        record["status"] = "completed" if all(
            item.get("exit_code") == 0 and item.get("status") == "completed"
            for item in record["workers"].values()) else "incomplete"
    except Exception as exc:
        record.update(status="preparation_error", error=f"{type(exc).__name__}: {exc}")
    write_json(path, record)
    return record


def cache_ids():
    result = subprocess.run(["docker", "buildx", "du", "--format", "{{json .}}"], capture_output=True, text=True, check=True)
    return {json.loads(line)["ID"] for line in result.stdout.splitlines() if line.startswith("{")}


def run_suite(args):
    task = load_task(args.benchmark, args.task_args)
    ids = select_samples(task, args.limit, args.sample_ids)
    root = args.output
    if root is None:
        from datetime import datetime, timezone
        root = Path("results") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root.mkdir(parents=True, exist_ok=False)
    initial_images = set(subprocess.check_output(["docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"], text=True).splitlines())
    initial_cache = cache_ids()
    configs = load_cli_configs(args.agents_config)
    names = args.agents or list(configs)
    config = copy.copy(vars(args))
    config["agents"] = names
    config["max_concurrent_evaluations"] = min(args.max_samples, args.batch_size) * (len(names) if args.parallel_agents else 1)
    manifest = {"status": "running", "config": config, "sample_ids": ids,
                "cli_agents": {name: configs[name].metadata() for name in names},
                "agents": {}, "batches": []}
    write_json(root / "manifest.json", manifest)
    success = True
    for start in range(0, len(ids), args.batch_size):
        batch = copy.deepcopy(args)
        batch.sample_ids = ids[start:start + args.batch_size]
        batch.output = root / "batches" / f"{start // args.batch_size + 1:03}"
        if args.parallel_agents:
            child = run_parallel_batch(batch, names)
            success &= child["status"] == "completed"
        else:
            status = run(batch)
            success &= status == 0
            child = json.loads((batch.output / "manifest.json").read_text())
        manifest["batches"].append({"directory": str(batch.output), "status": child["status"], "sample_ids": batch.sample_ids})
        manifest["task_parameters"] = child.get("task_parameters", {})
        for name in names:
            target = root / name
            target.mkdir(exist_ok=True)
            for path in (batch.output / name).glob("*.eval"):
                shutil.copy2(path, target / path.name)
            if (batch.output / name / "cli").exists():
                shutil.copytree(batch.output / name / "cli", target / "cli", dirs_exist_ok=True)
            manifest["agents"][name] = [summarize(read_eval_log(path)) for path in sorted(target.glob("*.eval"))]
        write_json(root / "manifest.json", manifest)
        write_summary(root, manifest)
        # Containers are already cleaned up by Inspect. Preserve every image/cache
        # that existed at suite start, touching only resources created by this run.
        created = set(child.get("base_images", {}).values()) | {x["tag"] for x in child.get("agent_images", {}).values()}
        created |= {IMAGE_TEMPLATE.format(id=identifier) for identifier in batch.sample_ids}
        for image in created - initial_images:
            subprocess.run(["docker", "image", "rm", image], capture_output=True)
        for identifier in cache_ids() - initial_cache:
            subprocess.run(["docker", "buildx", "prune", "--all", "--force", "--filter", f"id={identifier}"], capture_output=True)
        print(f"Completed {min(start + args.batch_size, len(ids))}/{len(ids)} matched instances per agent", flush=True)
    manifest["status"] = "completed" if success else "incomplete"
    write_json(root / "manifest.json", manifest)
    from .report import export
    export(root)
    return 0 if success else 1
