#!/usr/bin/env bash
set -euo pipefail

# stdin is the task; cwd is the repository. Run inside an isolated container.
export CODEX_HOME="${CODEX_HOME:-/tmp/codex-agent-home}"
mkdir -p "$CODEX_HOME"
exec codex exec --ignore-user-config --ephemeral \
  --dangerously-bypass-approvals-and-sandbox \
  --model "${OPENAI_MODEL:?OPENAI_MODEL must be configured}" \
  -c 'model_provider="external"' \
  -c 'model_providers.external.name="Configured endpoint"' \
  -c "model_providers.external.base_url=\"${OPENAI_BASE_URL:?OPENAI_BASE_URL must be configured}\"" \
  -c 'model_providers.external.wire_api="responses"' \
  -c 'model_providers.external.env_key="OPENAI_API_KEY"' \
  -
