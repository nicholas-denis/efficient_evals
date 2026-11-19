#!/usr/bin/env bash
# Provide the conventional activation path for Windows venvs in Git Bash.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
venv="$repo_root/.venv"

if [[ -f "$venv/Scripts/activate" ]]; then
    mkdir -p -- "$venv/bin"
    cat > "$venv/bin/activate" <<'EOF'
# Source the native Windows activation script from Git Bash.
source "$(dirname -- "${BASH_SOURCE[0]}")/../Scripts/activate"
EOF
    echo 'Ready: source .venv/bin/activate'
elif [[ -f "$venv/bin/activate" ]]; then
    echo 'Ready: source .venv/bin/activate (native Unix environment)'
else
    echo 'Create .venv first with uv venv --python 3.12 or python -m venv .venv.' >&2
    exit 1
fi
