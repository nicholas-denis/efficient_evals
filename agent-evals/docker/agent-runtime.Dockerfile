ARG BENCHMARK_IMAGE=ubuntu:22.04
FROM ghcr.io/astral-sh/uv:0.9.5 AS uv
FROM ${BENCHMARK_IMAGE}
COPY --from=uv /uv /usr/local/bin/uv
COPY codex* /usr/local/bin/
RUN chmod 0755 /usr/local/bin/codex* \
    && ln -sf /usr/local/bin/codex /usr/local/bin/apply_patch \
    && apt-get update \
    && apt-get install -y --no-install-recommends ripgrep \
    && rm -rf /var/lib/apt/lists/*
# Verify the actual patch implementation and PATH in the login shell agents use.
RUN bash -lc 'set -eu; work=$(mktemp -d); cd "$work"; printf "*** Begin Patch\n*** Add File: check.txt\n+tooling-ready\n*** End Patch\n" | apply_patch; rg "^tooling-ready$" check.txt; cd /; rm -rf "$work"'
ENV UV_PYTHON_INSTALL_DIR=/opt/agent-python
RUN uv python install 3.12.12 && uv venv --python 3.12.12 /opt/agent-runtime
