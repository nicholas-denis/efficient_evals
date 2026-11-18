"""Build agent-runtime layers on top of the exact benchmark instance images."""

import re
import subprocess
import shutil
import tempfile
import hashlib
from pathlib import Path

from inspect_ai import Task

IMAGE_TEMPLATE = "coding-agent-evals/{id}:cli"


def build_images(task: Task, dockerfile: Path, output: Path, codex_binary: Path | None = None) -> dict[str, dict]:
    dockerfile = dockerfile.resolve()
    output.mkdir(parents=True, exist_ok=True)
    built = {}
    for sample in task.dataset:
        identifier = str(sample.id)
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", identifier):
            raise ValueError("Automatic image building requires Docker-compatible sample IDs")
        source = (sample.metadata or {}).get("image_name")
        if not source:
            raise ValueError("Automatic image building requires a benchmark with image_name metadata")
        target = IMAGE_TEMPLATE.format(id=identifier)
        print(f"Building agent runtime: {target} from {source}", flush=True)
        with tempfile.TemporaryDirectory(prefix="agent-image-") as directory:
            context = Path(directory)
            for file in dockerfile.parent.iterdir():
                if file.is_file():
                    shutil.copy2(file, context / file.name)
            binary = codex_binary or (Path(shutil.which("codex")) if shutil.which("codex") else None)
            digest = None
            if "COPY codex" in dockerfile.read_text():
                if binary is None:
                    raise ValueError("Install Codex or pass --codex-binary with a Linux executable")
                shutil.copy2(binary.resolve(), context / "codex")
                digest = hashlib.sha256(binary.read_bytes()).hexdigest()
                for name in ("codex-exec-server", "codex-code-mode-host"):
                    companion = binary.resolve().parent / name
                    if companion.is_file():
                        shutil.copy2(companion, context / name)
            with (output / f"{identifier}.txt").open("w") as log:
                subprocess.run(["docker", "build", "--build-arg", f"BENCHMARK_IMAGE={source}",
                                "--file", str(context / dockerfile.name), "--tag", target, str(context)],
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
        identity = subprocess.check_output(["docker", "image", "inspect", target,
                                            "--format", "{{.Id}}"], text=True).strip()
        built[identifier] = {"tag": target, "id": identity, "base": source, "codex_sha256": digest}
    return built
