"""Independent agent processes tested against a tiny scripted model HTTP server."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "agents"


@pytest.fixture
def model_server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(payload)
            if len(requests) == 1:
                output = [{"type": "function_call", "id": "fc_1", "call_id": "call_1",
                           "name": "run_command", "status": "completed",
                           "arguments": json.dumps({"command": "printf 'fixed\\n' > solution.txt"})}]
            else:
                output = [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                           "content": [{"type": "output_text", "text": "done", "annotations": []}]}]
            response = {"id": f"resp_{len(requests)}", "object": "response", "created_at": 0,
                        "status": "completed", "model": "test-model", "output": output,
                        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                        "parallel_tool_calls": False, "tool_choice": "auto", "tools": []}
            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", requests
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.mark.parametrize("name", ["python"])
def test_standalone_agent_edits_files_without_eval_wrapper(name, model_server, tmp_path):
    url, requests = model_server
    # -S proves the Python example runs with no site packages, including Inspect.
    command = [sys.executable, *(["-S"] if name == "python" else []), str(SCRIPTS / f"{name}_agent.py"),
               "--model", "test-model", "--base-url", url]
    result = subprocess.run(command, input="Fix the repository", text=True,
                            cwd=tmp_path, capture_output=True, timeout=90,
                            env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "OPENAI_API_KEY": "dummy"})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "done"
    assert (tmp_path / "solution.txt").read_text() == "fixed\n"
    assert len(requests) == 2
    assert requests[0]["model"] == "test-model"
    assert any(item.get("type") == "function_call_output" for item in requests[1]["input"])


@pytest.mark.parametrize("name", ["python"])
def test_standalone_step_exhaustion_is_nonzero(name, model_server, tmp_path):
    url, _ = model_server
    result = subprocess.run([sys.executable, str(SCRIPTS / f"{name}_agent.py"),
                             "--model", "test-model", "--base-url", url, "--max-steps", "1"],
                            input="Fix the repository", text=True, cwd=tmp_path, capture_output=True,
                            timeout=30, env={"PATH": os.environ["PATH"], "HOME": str(tmp_path)})
    assert result.returncode != 0
    assert "exhausted max_steps=1" in result.stderr


def test_codex_script_forwards_stdin_and_exec_flags(tmp_path):
    binary = tmp_path / "codex"
    binary.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$CAPTURE\"\ncat\n")
    binary.chmod(0o755)
    env = {"PATH": str(tmp_path) + ":" + os.environ["PATH"],
           "CAPTURE": str(tmp_path / "args"), "CODEX_HOME": str(tmp_path / "home"),
           "OPENAI_BASE_URL": "http://127.0.0.1:13131/v1", "OPENAI_API_KEY": "unused", "OPENAI_MODEL": "test-model"}
    result = subprocess.run(["bash", str(SCRIPTS / "codex_agent.sh")], input="public issue", text=True,
                            capture_output=True, env=env, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "public issue"
    arguments = (tmp_path / "args").read_text()
    assert "exec" in arguments and "--ephemeral" in arguments
    assert "http://127.0.0.1:13131/v1" in arguments
