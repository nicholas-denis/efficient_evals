import json

import pytest
from inspect_ai import Task
from inspect_ai.dataset import Sample

from agent_evals.runner import parser, run, select_samples


def task():
    return Task(dataset=[Sample(id=key, input="task") for key in ["a", "b", "c"]])


def test_selection_preserves_explicit_order():
    selected = task()
    assert select_samples(selected, 1, ["c", "a"]) == ["c", "a"]
    assert [s.id for s in selected.dataset] == ["c", "a"]


def test_unknown_ids_fail():
    with pytest.raises(ValueError, match="Unknown sample IDs"):
        select_samples(task(), 3, ["missing"])


def test_dataset_without_ids_gets_stable_positional_ids():
    selected = Task(dataset=[Sample(input="first"), Sample(input="second")])
    assert select_samples(selected, 0, None) == ["1", "2"]
    assert select_samples(selected, 0, ["2"]) == ["2"]


def test_duplicate_ids_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        select_samples(Task(dataset=[Sample(id="a", input="one"), Sample(id="a", input="two")]), 0, None)


def test_preparation_error_is_persisted(tmp_path):
    output = tmp_path / "run"
    args = parser().parse_args(["--model", "mockllm/model", "--benchmark", "does_not_exist:task", "--output", str(output)])
    assert run(args) == 1
    assert json.loads((output / "manifest.json").read_text())["status"] == "preparation_error"


def test_real_upstream_setup_is_preserved():
    from agent_evals.runner import load_task
    upstream = load_task("swe_bench", {})
    assert upstream.setup
    assert upstream.scorer
    assert len(upstream.dataset) == 500
    select_samples(upstream, 1, None)
    assert upstream.dataset[0].sandbox.type == "docker"
    # Catch harness incompatibility before an expensive model run.
    from inspect_evals.swe_bench.scorers import get_eval_script
    sample = upstream.dataset[0]
    script = get_eval_script(sample.metadata["test_patch"], sample.metadata["repo"],
                             sample.metadata["version"], sample.metadata["base_commit"])
    assert "pytest" in script
    from agent_evals.runner import task_parameters
    assert len(task_parameters("swe_bench", {})["revision"]) == 40


def test_runner_writes_comparison_summaries(tmp_path, monkeypatch):
    import agent_evals.runner as runner
    from inspect_ai.scorer import match

    def make_task(*args):
        return Task(dataset=[Sample(id="public-1", input="Reply", target="Default output from mockllm/model")], scorer=match())

    monkeypatch.setattr(runner, "load_task", make_task)
    monkeypatch.setattr(runner, "task_parameters", lambda *args: {})
    # The runner must only build a CLI adapter, never import a particular agent.
    from inspect_ai.solver import generate
    monkeypatch.setattr(runner, "cli_agent", lambda *args, **kwargs: generate())
    args = parser().parse_args(["--model", "mockllm/model", "--output", str(tmp_path / "comparison")])
    assert run(args) == 0
    manifest = json.loads((args.output / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert set(manifest["agents"]) == {"codex", "python"}
    for logs in manifest["agents"].values():
        assert logs[0]["scored"] == 1
        assert logs[0]["errors"] == 0
        assert logs[0]["metrics"]
    assert (args.output / "summary.csv").exists()


def test_proxy_configuration_from_environment(monkeypatch):
    monkeypatch.setenv("INSPECT_EVAL_MODEL", "openai-api/proxy/openai/gpt-6.1-terra")
    monkeypatch.setenv("INSPECT_EVAL_MODEL_BASE_URL", "https://your-provider.example/v1")
    monkeypatch.setenv("INSPECT_EVAL_MODEL_ARGS", '{"api_key_var":"OPENAI_API_KEY"}')
    args = parser().parse_args([])
    assert args.model == "openai-api/proxy/openai/gpt-6.1-terra"
    assert args.model_base_url == "https://your-provider.example/v1"
    assert args.model_args == {"api_key_var": "OPENAI_API_KEY"}


def test_opaque_cli_can_run_without_model_credentials(tmp_path, monkeypatch):
    import agent_evals.runner as runner
    from inspect_ai.model import ModelOutput
    from inspect_ai.scorer import match
    from inspect_ai.solver import solver

    @solver
    def offline():
        async def solve(state, generate):
            state.output = ModelOutput.from_content(model="cli/offline", content="done")
            return state
        return solve

    monkeypatch.delenv("INSPECT_EVAL_MODEL", raising=False)
    monkeypatch.setattr(runner, "load_task", lambda *args: Task(
        dataset=[Sample(id="a", input="issue", target="done")], scorer=match()))
    monkeypatch.setattr(runner, "task_parameters", lambda *args: {})
    monkeypatch.setattr(runner, "cli_agent", lambda *args, **kwargs: offline())
    config = tmp_path / "agents.json"
    config.write_text(json.dumps({"agents": [{"name": "offline", "command": ["/opt/agent"], "model_bridge": False}]}))
    args = parser().parse_args(["--agents-config", str(config), "--output", str(tmp_path / "run")])
    assert run(args) == 0
    manifest = json.loads((args.output / "manifest.json").read_text())
    assert manifest["cli_agents"]["offline"]["model_telemetry"] == "not_observed"
    assert manifest["agents"]["offline"][0]["usage"] == {}
