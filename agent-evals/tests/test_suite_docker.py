"""Exercise concurrent evaluation processes against real Docker sandboxes."""

import json
import os
from datetime import datetime

import pytest
from inspect_ai.log import read_eval_log

from agent_evals.runner import parser
from agent_evals.suite import run_parallel_batch


@pytest.mark.docker
@pytest.mark.skipif(os.environ.get("RUN_DOCKER_TESTS") != "1", reason="Requires the prepared runtime image")
def test_parallel_agent_workers_overlap(monkeypatch, tmp_path):
    compose = tmp_path / "compose.yaml"
    compose.write_text("""services:
  default:
    image: coding-agent-evals/astropy__astropy-12907:cli
    working_dir: /testbed
    command: sleep infinity
    network_mode: none
""")
    module = tmp_path / "parallel_fixture.py"
    module.write_text('''from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import match
def task(compose, **kwargs):
    return Task(dataset=[Sample(id="fixture", input="public issue", target="done", metadata={"image_name":"fixture-base"})], sandbox=("docker",compose), scorer=match())
''')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    config = tmp_path / "agents.json"
    config.write_text(json.dumps({"agents": [
        {"name": name, "command": ["sh", "-c", "sleep 3; printf done"], "model_bridge": False}
        for name in ["first", "second"]]}))
    monkeypatch.setattr("agent_evals.suite.build_images", lambda *args: {})
    args = parser().parse_args([
        "--model", "mockllm/model", "--benchmark", "parallel_fixture:task",
        "--task-args", json.dumps({"compose": str(compose)}),
        "--agents-config", str(config), "--output", str(tmp_path / "batch"),
        "--sample-ids", "fixture", "--time-limit", "30", "--parallel-agents",
    ])
    record = run_parallel_batch(args, ["first", "second"])
    assert record["status"] == "completed", record
    assert len({worker["pid"] for worker in record["workers"].values()}) == 2
    logs = [read_eval_log(next((args.output / name).glob("*.eval"))) for name in ["first", "second"]]
    assert all(log.samples[0].scores["match"].value == "C" for log in logs)
    starts = [datetime.fromisoformat(log.stats.started_at) for log in logs]
    ends = [datetime.fromisoformat(log.stats.completed_at) for log in logs]
    assert max(starts) < min(ends), "Agent workers ran sequentially instead of concurrently"
