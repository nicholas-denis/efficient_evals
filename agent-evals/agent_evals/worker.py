"""Isolated Inspect evaluation process used by the suite scheduler."""

import argparse
import json
import sys
from pathlib import Path

from .runner import run


def main():
    args = argparse.Namespace(**json.loads(Path(sys.argv[1]).read_text()))
    for field in ("output", "agents_config", "agent_dockerfile", "codex_binary"):
        value = getattr(args, field, None)
        if value is not None:
            setattr(args, field, Path(value))
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
