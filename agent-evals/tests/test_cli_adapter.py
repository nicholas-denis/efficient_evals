import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.scorer import match
from inspect_ai.util import ExecResult

import agent_evals.cli_adapter as adapter


def test_bridge_readiness_and_host_key_stays_out_of_cli(monkeypatch, tmp_path):
    @asynccontextmanager
    async def connection(state, enabled):
        yield SimpleNamespace(port=13131, state=state)

    box = AsyncMock()
    box.exec.return_value = ExecResult(True, 0, "", "")
    box.read_file.side_effect = ["done", ""]
    monkeypatch.setattr(adapter, "sandbox", lambda: box)
    monkeypatch.setattr(adapter, "model_connection", connection)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-host-credential")
    config = adapter.CLIConfig("native", ("/opt/native-agent",))
    logs = eval(Task(dataset=[Sample(input="issue")]), solver=adapter.cli_agent(config),
                model="mockllm/model", display="none", log_dir=str(tmp_path))
    assert not logs[0].samples[0].error
    assert "/dev/tcp/127.0.0.1/" in box.exec.call_args_list[1].args[0][2]
    environment = box.exec.call_args_list[2].kwargs["env"]
    assert environment["OPENAI_BASE_URL"] == "http://127.0.0.1:13131/v1"
    assert environment["OPENAI_API_KEY"] == "unused"
    assert "test-only-host-credential" not in str(box.mock_calls)


def test_cli_wrapper_passes_only_public_prompt_and_keeps_argv_literal(monkeypatch, tmp_path):
    box = AsyncMock()
    box.exec.side_effect = [ExecResult(True, 0, "", ""), ExecResult(True, 0, "", "")]
    box.read_file.side_effect = ["done", "diagnostic stderr"]
    monkeypatch.setattr(adapter, "sandbox", lambda: box)
    config = adapter.CLIConfig("shell", ("sh", "-c", "cat; printf done", "$(touch should-not-run)", "{prompt}"), model_bridge=False)
    logs = eval(Task(dataset=[Sample(id="task1", input="public issue with literal {model}", target="done",
                                    metadata={"patch": "SECRET_REFERENCE", "test_patch": "HIDDEN_TEST"})], scorer=match()),
                solver=adapter.cli_agent(config, artifacts=tmp_path / "artifacts"),
                model="mockllm/model", display="none", log_dir=str(tmp_path / "logs"))
    assert logs[0].samples[0].scores["match"].value == "C"
    call = box.exec.call_args_list[1]
    assert call.kwargs["input"] == "public issue with literal {model}"
    assert call.args[0][-2] == "$(touch should-not-run)"
    assert call.args[0][-1] == "public issue with literal {model}"
    assert call.kwargs["cwd"] == "/testbed"
    assert "SECRET_REFERENCE" not in str(box.mock_calls)
    assert "HIDDEN_TEST" not in str(box.mock_calls)
    assert next((tmp_path / "artifacts").glob("*/stdout.txt")).read_text() == "done"


def test_nonzero_cli_exit_is_a_sample_error(monkeypatch, tmp_path):
    box = AsyncMock()
    box.exec.side_effect = [ExecResult(True, 0, "", ""), ExecResult(False, 7, "", "")]
    box.read_file.side_effect = ["", "agent failed"]
    monkeypatch.setattr(adapter, "sandbox", lambda: box)
    logs = eval(Task(dataset=[Sample(input="issue")]),
                solver=adapter.cli_agent(adapter.CLIConfig("shell", ("false",), model_bridge=False)),
                model="mockllm/model", display="none", log_dir=str(tmp_path))
    assert logs[0].samples[0].error
    assert "status 7" in logs[0].samples[0].error.message


def test_profiles_are_language_independent_and_validate_names(tmp_path):
    path = tmp_path / "agents.json"
    path.write_text(json.dumps({"agents": [{"name": "native", "command": ["/opt/native-binary", "{prompt_file}"]}]}))
    assert adapter.load_cli_configs(path)["native"].command[0] == "/opt/native-binary"
    path.write_text(json.dumps({"agents": [{"name": "../escape", "command": ["true"]}]}))
    with pytest.raises(ValueError, match="safe directory"):
        adapter.load_cli_configs(path)
