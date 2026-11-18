"""Real container/process/proxy tests with scripted models; no paid inference."""

import os
from pathlib import Path

import pytest
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant, ModelOutput, get_model
from inspect_ai.scorer import Score, mean, scorer
from inspect_ai.tool import ToolCall
from inspect_ai.util import sandbox

from agent_evals.cli_adapter import CLIConfig, Upload, cli_agent, load_cli_configs

pytestmark = [pytest.mark.docker, pytest.mark.skipif(
    os.environ.get("RUN_DOCKER_TESTS") != "1", reason="Set RUN_DOCKER_TESTS=1 after building the test runtime image")]


def test_runtime_tools_work_through_login_shell():
    import subprocess
    result = subprocess.run([
        "docker", "run", "--rm", "--network", "none", "--entrypoint", "bash",
        "coding-agent-evals/astropy__astropy-12907:cli", "-lc",
        "set -eu; cd /tmp; printf '*** Begin Patch\\n*** Add File: tool-check.txt\\n+ready\\n*** End Patch\\n' | apply_patch; rg '^ready$' tool-check.txt; codex --version",
    ], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "ready" in result.stdout and "codex-cli" in result.stdout


@pytest.fixture
def compose(tmp_path):
    path = tmp_path / "compose.yaml"
    path.write_text("""services:
  default:
    image: coding-agent-evals/astropy__astropy-12907:cli
    working_dir: /testbed
    command: sleep infinity
    network_mode: none
""")
    return str(path)


@scorer(metrics=[mean()])
def file_changed():
    async def score(state, target):
        result = await sandbox().exec(["cat", "/tmp/cli-wrapper-solution.txt"])
        return Score(value=float(result.success and result.stdout == "fixed\n"))
    return score


def fixture_task(compose):
    return Task(dataset=[Sample(id="fixture", input="Fix this fixture, not a SWE-bench instance",
                                metadata={"patch": "SECRET_REFERENCE"})],
                sandbox=("docker", compose), scorer=file_changed())


def model():
    return get_model("mockllm/model", custom_outputs=[
        ModelOutput.from_message(ChatMessageAssistant(content="", tool_calls=[
            ToolCall(id="call1", function="run_command", arguments={
                "command": "printf 'fixed\\n' > /tmp/cli-wrapper-solution.txt"})])),
        ModelOutput.from_content(model="mockllm", content="done"),
    ])


def test_non_python_shell_cli_in_real_container(compose, tmp_path):
    script = tmp_path / "custom-agent"
    script.write_text("#!/bin/sh\ncat >/tmp/cli-wrapper-input.txt\nprintf 'fixed\\n' >/tmp/cli-wrapper-solution.txt\nprintf done\n")
    script.chmod(0o755)
    config = CLIConfig("shell", ("/opt/custom-agent",),
                       files=(Upload(script, "/opt/custom-agent", executable=True),), model_bridge=False)
    logs = eval(fixture_task(compose), solver=cli_agent(config, artifacts=tmp_path / "artifacts"),
                model="mockllm/model", display="none", log_dir=str(tmp_path / "logs"))
    sample = logs[0].samples[0]
    assert not sample.error, sample.error
    assert sample.scores["file_changed"].value == 1.0
    assert sample.output.completion == "done"


@pytest.mark.parametrize("name", ["python"])
def test_cli_model_bridge_and_local_tools(compose, tmp_path, name):
    config = load_cli_configs(Path(__file__).resolve().parents[1] / "configs/agents.json")[name]
    logs = eval(fixture_task(compose), solver=cli_agent(config, artifacts=tmp_path / "artifacts"),
                model=model(), display="none", log_dir=str(tmp_path / "logs"))
    sample = logs[0].samples[0]
    assert not sample.error, sample.error
    assert sample.scores["file_changed"].value == 1.0
    assert sample.output.completion.strip() == "done"
    assert sum(usage.total_tokens for usage in logs[0].stats.model_usage.values()) > 0
    assert all("SECRET_REFERENCE" not in message.text for message in sample.messages)


def test_external_process_is_subject_to_inspect_token_limit(compose, tmp_path):
    config = load_cli_configs(Path(__file__).resolve().parents[1] / "configs/agents.json")["python"]
    logs = eval(fixture_task(compose), solver=cli_agent(config), model=model(), token_limit=1,
                display="none", log_dir=str(tmp_path))
    sample = logs[0].samples[0]
    assert not sample.error, sample.error
    assert sample.limit and sample.limit.type == "token"
