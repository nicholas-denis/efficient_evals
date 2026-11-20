ARG BENCHMARK_IMAGE=ubuntu:22.04
ARG TARGETARCH
FROM scratch AS ripgrep-amd64
ADD --checksum=sha256:1c9297be4a084eea7ecaedf93eb03d058d6faae29bbc57ecdaf5063921491599 https://github.com/BurntSushi/ripgrep/releases/download/15.1.0/ripgrep-15.1.0-x86_64-unknown-linux-musl.tar.gz /ripgrep.tar.gz

FROM scratch AS ripgrep-arm64
ADD --checksum=sha256:2b661c6ef508e902f388e9098d9c4c5aca72c87b55922d94abdba830b4dc885e https://github.com/BurntSushi/ripgrep/releases/download/15.1.0/ripgrep-15.1.0-aarch64-unknown-linux-gnu.tar.gz /ripgrep.tar.gz

FROM ripgrep-${TARGETARCH} AS ripgrep
FROM ghcr.io/astral-sh/uv:0.9.5 AS uv
FROM ${BENCHMARK_IMAGE}
COPY --from=uv /uv /usr/local/bin/uv
COPY codex* /usr/local/bin/
RUN --mount=type=bind,from=ripgrep,source=/ripgrep.tar.gz,target=/tmp/ripgrep.tar.gz \
    tar -xzOf /tmp/ripgrep.tar.gz --wildcards '*/rg' > /usr/local/bin/rg \
    && chmod 0755 /usr/local/bin/rg /usr/local/bin/codex* \
    && ln -sf /usr/local/bin/codex /usr/local/bin/apply_patch
# Verify the actual patch implementation and PATH in the login shell agents use.
RUN bash -lc 'set -eu; work=$(mktemp -d); cd "$work"; printf "*** Begin Patch\n*** Add File: check.txt\n+tooling-ready\n*** End Patch\n" | apply_patch; rg "^tooling-ready$" check.txt; cd /; rm -rf "$work"'
ENV UV_PYTHON_INSTALL_DIR=/opt/agent-python
RUN uv python install 3.12.12 && uv venv --python 3.12.12 /opt/agent-runtime
