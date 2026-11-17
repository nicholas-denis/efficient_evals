"""Smoke checks for the installed package."""

import subprocess
import sys


def test_core_imports_without_inspect() -> None:
    """Core imports must work even when the optional Inspect dependency is blocked."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['inspect_ai'] = None; "
            "import efficient_evals.data; import efficient_evals.select; "
            "import efficient_evals.estimate; import efficient_evals.models; "
            "import efficient_evals.evaluate; import efficient_evals.adapters",
        ],
        check=True,
    )
