"""Four orchestration implementations sharing Inspect's model/tool transport.

No agent receives TaskState metadata: SWE-bench stores reference patches there.
Only the task's public conversation and sandbox tools reach the model.
"""

from typing import TypedDict

from inspect_ai.agent import AgentPrompt, as_solver, react
from inspect_ai.model import ChatMessageSystem, execute_tools, get_model
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool, ToolError, bash, python, text_editor, tool
from langgraph.graph import END, START, StateGraph
from pydantic_monty import AsyncMonty, MontyError

PROMPT = """You are a software engineer solving a coding task in a repository.
Inspect the code, understand the problem, implement a minimal correct fix, and
run relevant tests. The repository is already checked out in your working
directory. Modify files directly; do not merely describe a patch. Shell commands
are independent: use explicit paths or cd within each command. Do not commit.
Finish with a concise explanation of changes and tests when the task is complete.
"""

MONTY_PROMPT = """
You also have run_monty, which runs a fresh sandboxed Python snippet. Use it to
coordinate work with Python control flow. It exposes async bash(command: str)
for commands in the task container, e.g.:
results = []
for path in ['pyproject.toml', 'README.md']:
    results.append(await bash('cat ' + path))
results
The final expression is returned. There is no direct host filesystem access.
Use bash to edit files or run the repository's Python interpreter and tests.
"""


def coding_tools(timeout: int = 210) -> list[Tool]:
    """These standard tools execute exclusively in the sample's sandbox."""
    return [bash(timeout=timeout), python(timeout=timeout), text_editor(timeout=timeout)]


@tool
def run_monty(timeout: int = 210) -> Tool:
    shell = bash(timeout=timeout)

    async def execute(code: str) -> str:
        """Run sandboxed Python control flow, with async bash(command) in the task container.

        Args:
            code: Python code; await bash(command) to read/edit files or run tests.
                The final expression is returned. Each invocation has fresh globals.
        """
        printed: list[str] = []
        printed_chars = 0

        def capture(stream: str, chunk: str) -> None:
            nonlocal printed_chars
            remaining = max(0, 16000 - printed_chars)
            if remaining:
                printed.append(chunk[:remaining])
            printed_chars += len(chunk[:remaining])

        try:
            async with AsyncMonty(max_processes=1) as pool:
                async with pool.checkout(limits={
                    "max_memory": 64 * 1024 * 1024,
                    "max_feed_duration_secs": 5,
                    "max_turn_duration_secs": 2,
                    "max_suspensions": 100,
                }) as session:
                    result = await session.feed_run(
                        code,
                        external_lookup={"bash": shell},
                        print_callback=capture,
                    )
            return ("".join(printed) + "\n" + str(result))[:16000]
        except (MontyError, TimeoutError, ValueError) as exc:
            raise ToolError(f"Monty execution failed: {exc}") from exc

    return execute


def prepare(state: TaskState, monty: bool = False) -> None:
    state.messages.insert(0, ChatMessageSystem(content=PROMPT + (MONTY_PROMPT if monty else "")))


async def model_turn(state: TaskState, tools: list[Tool]) -> bool:
    state.output = await get_model().generate(state.messages, tools=tools)
    state.messages.append(state.output.message)
    return bool(state.output.message.tool_calls)


async def tool_turn(state: TaskState, tools: list[Tool]) -> None:
    result = await execute_tools(state.messages, tools)
    state.messages.extend(result.messages)


@solver
def inspect_agent(timeout: int = 210) -> Solver:
    """Inspect's built-in agent implementation (no custom orchestration)."""
    return as_solver(react(
        name="inspect_coder",
        prompt=AgentPrompt(instructions=PROMPT, assistant_prompt=None, submit_prompt=None),
        tools=coding_tools(timeout),
        submit=False,
    ))


@solver
def python_agent(timeout: int = 210, max_steps: int = 40) -> Solver:
    """A plain Python loop; Inspect is only the model, tools, and eval adapter."""
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        prepare(state)
        tools = coding_tools(timeout)
        for _ in range(max_steps):
            if state.completed or not await model_turn(state, tools):
                return state
            await tool_turn(state, tools)
        raise RuntimeError(f"Agent exhausted max_steps={max_steps} before completion")
    return solve


@solver
def monty_agent(timeout: int = 210, max_steps: int = 40) -> Solver:
    """Python orchestration with an actual Monty code execution tool."""
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        prepare(state, monty=True)
        tools = [*coding_tools(timeout), run_monty(timeout)]
        for _ in range(max_steps):
            if state.completed or not await model_turn(state, tools):
                return state
            await tool_turn(state, tools)
        raise RuntimeError(f"Agent exhausted max_steps={max_steps} before completion")
    return solve


class GraphState(TypedDict):
    task: TaskState
    steps: int
    calls_tools: bool


@solver
def langgraph_agent(timeout: int = 210, max_steps: int = 40) -> Solver:
    """A compiled LangGraph with separate model and tool nodes."""
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        prepare(state)
        tools = coding_tools(timeout)

        async def model_node(graph: GraphState) -> dict:
            if graph["steps"] >= max_steps:
                raise RuntimeError(f"Agent exhausted max_steps={max_steps} before completion")
            calls = await model_turn(graph["task"], tools)
            return {"steps": graph["steps"] + 1, "calls_tools": calls}

        async def tools_node(graph: GraphState) -> dict:
            await tool_turn(graph["task"], tools)
            return {}

        def route(graph: GraphState) -> str:
            return "tools" if graph["calls_tools"] and not graph["task"].completed else END

        graph = StateGraph(GraphState)
        graph.add_node("model", model_node)
        graph.add_node("tools", tools_node)
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", route, ["tools", END])
        graph.add_edge("tools", "model")
        result = await graph.compile().ainvoke(
            {"task": state, "steps": 0, "calls_tools": False},
            config={"recursion_limit": max_steps * 2 + 2},
        )
        return result["task"]
    return solve


AGENTS = {
    "inspect": inspect_agent,
    "python": python_agent,
    "monty": monty_agent,
    "langgraph": langgraph_agent,
}
