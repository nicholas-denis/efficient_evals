"""Inspect boundary for arbitrary non-interactive executables in task sandboxes.

The wrapper never imports an agent implementation. The contract is argv, UTF-8
stdin (or a prompt-file argument), working directory, exit status, and files.
"""

import json
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from inspect_ai.agent import AgentState, sandbox_agent_bridge
from inspect_ai.model import ChatMessageAssistant, ModelOutput, user_prompt
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import sandbox


@dataclass(frozen=True)
class Upload:
    source: Path
    destination: str
    executable: bool = False


@dataclass(frozen=True)
class CLIConfig:
    name: str
    command: tuple[str, ...]
    cwd: str = "/testbed"
    files: tuple[Upload, ...] = ()
    environment: tuple[tuple[str, str], ...] = ()
    model_bridge: bool = True

    def metadata(self) -> dict:
        return {"name": self.name, "command": list(self.command), "cwd": self.cwd,
                "model_bridge": self.model_bridge,
                "model_telemetry": "bridged" if self.model_bridge else "not_observed",
                "files": [{"source": str(f.source), "destination": f.destination,
                           "executable": f.executable} for f in self.files],
                "environment_names": [name for name, _ in self.environment]}


def load_cli_configs(path: Path) -> dict[str, CLIConfig]:
    data = json.loads(path.read_text())
    shared_files = data.get("files", {})
    configs = {}
    for entry in data["agents"]:
        unknown = set(entry) - {"name", "command", "cwd", "files", "environment", "model_bridge"}
        if unknown:
            raise ValueError(f"Unknown agent configuration fields: {sorted(unknown)}")
        name = entry["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", name):
            raise ValueError("Agent names must be safe directory names: lowercase letters, digits, _ or -")
        if name in configs:
            raise ValueError(f"Duplicate agent name: {name}")
        command = entry["command"]
        if not isinstance(command, list) or not command or any(not isinstance(arg, str) for arg in command):
            raise ValueError("command must be a nonempty JSON array of strings")
        uploads = []
        for source, destination in (shared_files | entry.get("files", {})).items():
            source_path = (path.parent / source).resolve()
            if not source_path.is_file():
                raise ValueError(f"Upload source must be a file: {source_path}")
            if not isinstance(destination, str) or not PurePosixPath(destination).is_absolute():
                raise ValueError("Upload destinations must be absolute sandbox paths")
            uploads.append(Upload(source_path, destination, bool(source_path.stat().st_mode & 0o111)))
        environment = entry.get("environment", {})
        if not isinstance(environment, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in environment.items()):
            raise ValueError("environment must map variable names to strings")
        cwd = entry.get("cwd", "/testbed")
        if not isinstance(cwd, str) or not PurePosixPath(cwd).is_absolute():
            raise ValueError("cwd must be an absolute sandbox path")
        use_bridge = entry.get("model_bridge", True)
        if not isinstance(use_bridge, bool):
            raise ValueError("model_bridge must be a boolean")
        configs[name] = CLIConfig(name, tuple(command), cwd, tuple(uploads),
                                  tuple(environment.items()), use_bridge)
    if not configs:
        raise ValueError("No CLI agents configured")
    return configs


@asynccontextmanager
async def model_connection(state: AgentState, enabled: bool):
    if enabled:
        async with sandbox_agent_bridge(state) as bridge:
            yield bridge
    else:
        yield None


@solver
def cli_agent(config: CLIConfig, timeout: int = 1800, artifacts: Path | None = None,
              max_steps: int = 40, tool_timeout: int = 60) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        box = sandbox()
        control = "/tmp/agent-evals-cli"
        directories = sorted({control, *(str(PurePosixPath(f.destination).parent) for f in config.files)})
        result = await box.exec(["mkdir", "-p", *directories])
        if not result.success:
            raise RuntimeError("Could not create agent directories in task sandbox")
        for file in config.files:
            await box.write_file(file.destination, file.source.read_bytes())
            if file.executable:
                mode = await box.exec(["chmod", "0755", file.destination])
                if not mode.success:
                    raise RuntimeError(f"Could not make uploaded executable runnable: {file.destination}")
        prompt = user_prompt(state.messages).text
        prompt_file = control + "/prompt.txt"
        await box.write_file(prompt_file, prompt)
        substitutions = {"{prompt}": prompt, "{prompt_file}": prompt_file,
                         "{workspace}": config.cwd, "{model}": "inspect",
                         "{max_steps}": str(max_steps), "{tool_timeout}": str(tool_timeout)}
        pattern = re.compile(r"\{(?:prompt|prompt_file|workspace|model|max_steps|tool_timeout)\}")
        # One pass: braces inside an inserted issue must remain literal issue text.
        command = [pattern.sub(lambda match: substitutions[match.group()], argument)
                   for argument in config.command]
        bridge_state = AgentState(messages=list(state.messages))
        environment = dict(config.environment)
        stdout = stderr = ""
        async with model_connection(bridge_state, config.model_bridge) as bridge:
            if bridge:
                # This Inspect version can yield before an unscoped proxy has
                # bound its socket. Fast native/stdlib CLIs must not race it.
                ready = await box.exec([
                    "bash", "-c",
                    'for ((i=0; i<200; i++)); do '
                    'if (exec 3<>/dev/tcp/127.0.0.1/"$1") 2>/dev/null; then exit 0; fi; '
                    'sleep 0.05; done; echo "model proxy did not become ready" >&2; exit 1',
                    "--", str(bridge.port),
                ], timeout=15, timeout_retry=False)
                if not ready.success:
                    raise RuntimeError("Sandbox model proxy did not become ready")
                environment.update({
                    "OPENAI_BASE_URL": f"http://127.0.0.1:{bridge.port}/v1",
                    "OPENAI_API_KEY": "unused", "OPENAI_MODEL": "inspect", "AGENT_MODEL": "inspect",
                    "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{bridge.port}",
                    "ANTHROPIC_API_KEY": "unused", "ANTHROPIC_MODEL": "inspect",
                    "GOOGLE_GEMINI_BASE_URL": f"http://127.0.0.1:{bridge.port}/v1beta",
                    "GOOGLE_API_KEY": "unused",
                })
            environment.update({"AGENT_PROMPT_FILE": prompt_file, "AGENT_WORKSPACE": config.cwd})
            # Execute argv literally; only this fixed shell fragment performs redirection.
            # Shell-based agents remain possible via an explicit ["sh", "-c", ...] command.
            result = await box.exec(
                ["bash", "-c", 'exec "$@" > /tmp/agent-evals-cli/stdout.txt 2> /tmp/agent-evals-cli/stderr.txt',
                 "--", *command], input=prompt, cwd=config.cwd, env=environment,
                timeout=timeout, timeout_retry=False,
            )
            stdout = await box.read_file(control + "/stdout.txt")
            stderr = await box.read_file(control + "/stderr.txt")
            if bridge:
                bridge_state = bridge.state
        record = {"agent": config.name, "returncode": result.returncode,
                  "stdout": stdout[-64000:], "stderr": stderr[-64000:]}
        state.store.set("cli_execution", record)
        if artifacts is not None:
            # The hash prevents arbitrary benchmark IDs from becoming paths.
            import hashlib
            key = hashlib.sha256(f"{state.sample_id}:{state.epoch}".encode()).hexdigest()[:16]
            directory = artifacts / key
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "stdout.txt").write_text(stdout)
            (directory / "stderr.txt").write_text(stderr)
            (directory / "execution.json").write_text(json.dumps({
                "sample_id": state.sample_id, "epoch": state.epoch,
                "returncode": result.returncode, "agent": config.name}, indent=2) + "\n")
        state.messages[:] = bridge_state.messages
        if not state.messages or state.messages[-1].role != "assistant" or state.messages[-1].text.strip() != stdout.strip():
            state.messages.append(ChatMessageAssistant(content=stdout))
        state.output = ModelOutput.from_content(model="cli/" + config.name, content=stdout)
        if not result.success:
            raise RuntimeError(f"CLI agent {config.name} exited with status {result.returncode}: {stderr[-2000:]}")
        return state

    return solve
