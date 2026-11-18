"""Standalone coding CLI using only Python's standard library.

Run this file directly. It owns its HTTP client, tools, conversation, and loop;
there are no evaluator imports, shared agent modules, or plugin callbacks.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import urllib.error
import urllib.request

PROMPT = """You are a software engineer solving a coding task in a repository.
Inspect the code, understand the problem, implement a minimal correct fix, and
run relevant tests. Modify files directly; do not merely describe a patch.
Shell commands are independent: use explicit paths or cd within each command.
Do not commit. Finish with a concise explanation of changes and tests.
"""

TOOL = {
    "type": "function", "name": "run_command",
    "description": "Run a bash command in the current repository. Calls are independent.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                   "required": ["command"], "additionalProperties": False},
    "strict": True,
}


def run_command(command: str, timeout: int = 60) -> str:
    """The agent's own tool. The caller provides its execution boundary."""
    process = subprocess.Popen(["bash", "-lc", command], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        output, _ = process.communicate(timeout=timeout)
        result = {"exit_code": process.returncode, "output": output[-16000:]}
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        output, _ = process.communicate()
        result = {"error": "command timed out", "output": output[-16000:]}
    print(json.dumps({"event": "tool", "command": command, **result}), file=sys.stderr, flush=True)
    return json.dumps(result)


class ModelClient:
    def __init__(self, model: str, base_url: str, timeout: int = 120):
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout

    def generate(self, history: list[dict]) -> dict:
        payload = {"model": self.model, "instructions": PROMPT, "input": history,
                   "tools": [TOOL], "store": False}
        request = urllib.request.Request(
            self.base_url + "/responses", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "unused")},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Model HTTP {exc.code}: {exc.read().decode(errors='replace')[:2000]}") from exc
        if result.get("status") in {"failed", "incomplete"}:
            raise RuntimeError(f"Model response did not complete: {result.get('status')}")
        return result


def complete_turn(history: list[dict], response: dict, timeout: int) -> bool:
    history.extend(response.get("output", []))
    calls = [item for item in response.get("output", []) if item["type"] == "function_call"]
    for call in calls:
        try:
            if call["name"] != "run_command":
                raise ValueError("unknown tool: " + call["name"])
            args = json.loads(call["arguments"])
            if set(args) != {"command"} or not isinstance(args["command"], str):
                raise ValueError("run_command requires one string command")
            output = run_command(args["command"], timeout)
        except (ValueError, TypeError) as exc:
            output = json.dumps({"error": str(exc)})
        history.append({"type": "function_call_output", "call_id": call["call_id"], "output": output})
    return bool(calls)


def final_text(response: dict) -> str:
    return "\n".join(content["text"] for item in response.get("output", [])
                     if item["type"] == "message" for content in item.get("content", [])
                     if content["type"] == "output_text")


def arguments():
    parser = argparse.ArgumentParser(description="Independent non-interactive coding agent")
    model = os.environ.get("OPENAI_MODEL")
    parser.add_argument("--model", default=model, required=not model)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--tool-timeout", type=int, default=60)
    parser.add_argument("--cwd", default=".")
    parser.add_argument("--prompt-file")
    args = parser.parse_args()
    if min(args.max_steps, args.tool_timeout) < 1:
        parser.error("limits must be positive")
    os.chdir(args.cwd)
    if args.prompt_file:
        with open(args.prompt_file) as file:
            prompt = file.read()
    else:
        prompt = sys.stdin.read()
    if not prompt.strip():
        parser.error("provide a prompt on stdin or with --prompt-file")
    return args, prompt


def solve(prompt, client, max_steps=40, tool_timeout=60):
    history = [{"role": "user", "content": prompt}]
    for _ in range(max_steps):
        response = client.generate(history)
        if not complete_turn(history, response, tool_timeout):
            return final_text(response)
    raise RuntimeError(f"Agent exhausted max_steps={max_steps}")


def main():
    args, prompt = arguments()
    print(solve(prompt, ModelClient(args.model, args.base_url), args.max_steps, args.tool_timeout))


if __name__ == "__main__":
    main()
