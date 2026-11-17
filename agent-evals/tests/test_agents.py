"""Integration tests use a scripted model, never count as benchmark results."""

import pytest
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant, ModelOutput, get_model
from inspect_ai.scorer import match
from inspect_ai.tool import ToolCall, tool

import agent_evals.agents as agents


@tool
def echo():
    async def execute(text: str) -> str:
        """Echo text.

        Args:
            text: The text to return.
        """
        return text
    return execute


def output_call(name, arguments):
    return ModelOutput.from_message(
        message=ChatMessageAssistant(content="", tool_calls=[ToolCall(id="call1", function=name, arguments=arguments)]),
    )


@pytest.mark.parametrize("name", agents.AGENTS)
def test_agent_executes_tools_and_finishes(name, monkeypatch, tmp_path):
    monkeypatch.setattr(agents, "coding_tools", lambda timeout: [echo()])
    model = get_model("mockllm/model", custom_outputs=[
        output_call("echo", {"text": "tool result"}),
        ModelOutput.from_content(model="mockllm", content="done"),
    ])
    task = Task(dataset=[Sample(input="Complete the task", target="done", metadata={"patch": "SECRET_REFERENCE"})], scorer=match())
    logs = eval(task, solver=agents.AGENTS[name](), model=model, log_dir=str(tmp_path), display="none")
    assert logs[0].status == "success", logs[0].error
    sample = logs[0].samples[0]
    assert sample.scores["match"].value == "C"
    assert any(m.role == "tool" and m.text == "tool result" for m in sample.messages)
    assert not any("SECRET_REFERENCE" in m.text for m in sample.messages)


async def test_monty_calls_async_host_function(monkeypatch):
    calls = []
    async def fake_bash(command):
        calls.append(command)
        return "container:" + command
    monkeypatch.setattr(agents, "bash", lambda timeout: fake_bash)
    tool_fn = agents.run_monty()
    result = await tool_fn("results = []\nfor name in ['a', 'b']:\n    results.append(await bash('cat ' + name))\nresults")
    assert calls == ["cat a", "cat b"]
    assert "container:cat a" in result
    assert "container:cat b" in result


async def test_monty_disallows_direct_host_filesystem():
    from inspect_ai.tool import ToolError
    with pytest.raises(ToolError):
        await agents.run_monty()("open('/etc/passwd').read()")


@pytest.mark.parametrize("name", ["python", "monty", "langgraph"])
def test_step_exhaustion_is_error(name, monkeypatch, tmp_path):
    monkeypatch.setattr(agents, "coding_tools", lambda timeout: [echo()])
    model = get_model("mockllm/model", custom_outputs=lambda *args: output_call("echo", {"text": "keep going"}))
    logs = eval(Task(dataset=[Sample(input="Loop")]), solver=agents.AGENTS[name](max_steps=1),
                model=model, log_dir=str(tmp_path), display="none")
    assert logs[0].samples[0].error is not None
    assert "exhausted max_steps" in logs[0].samples[0].error.message
    from agent_evals.runner import summarize
    assert summarize(logs[0])["status"] == "error"
