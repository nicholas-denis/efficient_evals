# Coding agent evaluations

Four generic coding agents, evaluated with Inspect AI and the existing
`inspect_evals` benchmark implementations. Python 3.12+ and Docker Compose v2
are required for SWE-bench.

| Agent | Orchestration |
| --- | --- |
| `inspect` | `inspect_ai.agent.react`, adapted with `as_solver` |
| `python` | Explicit Python model/tool loop, without an agent framework |
| `monty` | Python loop plus an actual `pydantic_monty.AsyncMonty` code tool |
| `langgraph` | Compiled `StateGraph` with model and tool nodes and conditional edges |

All agents use Inspect's provider-neutral model client, tracing, and sandbox
tools (`bash`, `python`, `text_editor`). “Pure Python” refers to orchestration;
it still uses the Inspect SDK to integrate models and evaluation tools. Agents
receive the public task messages, never reference patches in benchmark metadata.
Their prompt is shared. The Monty agent additionally gets `run_monty` and usage
instructions, so comparisons include that capability difference.

Monty runs Python control flow in a resource-limited Rust interpreter. It can
call `await bash(command)` to work in the sample's Docker container. It has no
mounted host filesystem. Snippets have fresh globals. Repository Python code and
tests run in the container, since Monty is not a replacement for that runtime.

## Install and configure

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
cp .env.example .env
# Set the selected provider's API key in .env (gitignored).
docker info
docker compose version
```

Direct dependencies are pinned in `pyproject.toml`; `requirements.lock` records
the installed environment. To reproduce that full environment, install it before
the editable project with `pip install -r requirements.lock`.
SWE-bench is pinned to 3.0.17 because the scorer in Inspect Evals 0.29.0 imports
constants that are no longer exported by SWE-bench 5.x.

## Run a matched SWE-bench pilot

```bash
.venv/bin/agent-evals --model openai/gpt-5-mini --limit 3
```

The model is required: choose a model available with your provider credentials.
You can instead set `INSPECT_EVAL_MODEL` in `.env` and omit `--model`.
For an OpenAI-compatible proxy, also set `OPENAI_BASE_URL` in `.env` or pass
`--model-base-url https://your-provider.example/v1`. A proxy-issued key must be
sent to that provider's endpoint.

For example, configure an OpenAI-compatible proxy in `.env` alongside your
`OPENAI_API_KEY`:

```dotenv
INSPECT_EVAL_MODEL=openai-api/proxy/openai/gpt-6.1-terra
INSPECT_EVAL_MODEL_BASE_URL=https://your-provider.example/v1
INSPECT_EVAL_MODEL_ARGS='{"api_key_var":"OPENAI_API_KEY","responses_api":true}'
```

`openai-api/proxy/` selects Inspect's compatible API adapter; requests contain the
exact upstream model ID `openai/gpt-6.1-terra`. The service label `proxy` is local
to Inspect and is removed before sending the request. The Responses API enables
tool calls with this model's reasoning. Run the configured comparison with:

```bash
.venv/bin/agent-evals --limit 3
```

Change the model ID in `.env` or pass `--model` to compare another model later.
Provider options can also be passed with `--model-args` as JSON.
The command runs all four agents sequentially on the same first three instances
of the upstream pinned SWE-bench Verified dataset. This is an end-to-end pilot,
not a representative benchmark estimate. Defaults: one concurrent sample,
40 model turns, 100,000 total tokens and 1,800 seconds per sample. The token
budget includes cumulative cached input as well as output. The upstream
30-message cap is removed so that the shared turn limit governs each agent.
Errors remain errors and are not turned into zero scores. A run with any errors
returns a nonzero exit status and an `incomplete` manifest.

```bash
# Explicit IDs make runs comparable across settings.
.venv/bin/agent-evals --model openai/gpt-5-mini \
  --sample-ids astropy__astropy-12907 astropy__astropy-13033 astropy__astropy-13236

# Full 500-instance comparison (substantially more inference and disk usage).
.venv/bin/agent-evals --model openai/gpt-5-mini --limit 0

# Prepare reproducible selection without running models.
.venv/bin/agent-evals --model openai/gpt-5-mini --prepare-only

# Select individual implementations or change limits.
.venv/bin/agent-evals --model anthropic/claude-sonnet-4-5 \
  --agents python langgraph --limit 3 --max-steps 60
```

SWE-bench uses official x86_64 Docker images and upstream hidden tests/scoring.
Each sample and agent gets a fresh container. Image downloads require network
access and can consume substantial disk space. The task containers have no
internet by default. Dataset revision, benchmark metadata, exact IDs, image names,
package versions, limits, and the command are recorded in the run manifest.

## Results

`results/` is gitignored so logs and machine-specific metadata stay local.
Environment files and their copies are also ignored; `.env.example` remains
available as a template to commit.

Every run creates `results/<UTC timestamp>/` containing:

- `manifest.json`: configuration, sample selection, per-agent state, and failures.
- `requirements-freeze.txt`: complete dependency versions for that run.
- `<agent>/*.eval`: native Inspect logs, including conversations, tool calls,
  model usage, scorer results and generated patches in score metadata.
- `summary.json` and `summary.csv`: status, scored/error counts, reached limits, upstream metrics
  and log locations. A missing score is not a measured failure rate.

```bash
.venv/bin/inspect view --log-dir results
```

After a run completes, export a readable report, per-instance JSON/CSV, and the
generated patches:

```bash
.venv/bin/python -m agent_evals.report results/<run-directory>
```

Use a new `--output` directory for each run. Existing results are never overwritten.
The CLI records startup failures as well as native evaluation errors. An interrupted
process can leave a `running` manifest; native Inspect logs retain completed samples.

## Add benchmarks

```bash
.venv/bin/agent-evals --model openai/gpt-5-mini \
  --benchmark swe_bench_verified_mini --limit 3

.venv/bin/agent-evals --model openai/gpt-5-mini \
  --benchmark inspect_evals.some_benchmark:task_factory \
  --task-args '{"parameter": "value"}' --limit 3
```

The latter is a placeholder for any real exported `inspect_evals` task factory;
install its optional dependencies first. You can also register aliases in
`agent_evals/runner.py`. The upstream task retains its dataset, setup, sandbox,
and scorer; only its solver is replaced. Check compatibility: these coding agents
expect a repository sandbox and direct file modifications. Benchmarks expecting
only a textual function or final-answer format may need an additional adapter.

## Validation

```bash
.venv/bin/pytest -q
```

Tests exercise all four orchestration paths, actual Monty execution and host
callbacks, protection against passing reference patches into prompts, step
exhaustion, sample selection, and preservation of upstream SWE-bench components.
Scripted model tests validate wiring; they are never benchmark measurements.

To validate the real SWE-bench Docker environment and scorer without inference:

```bash
.venv/bin/python -m agent_evals.diagnostics
```

This deliberately applies the upstream reference patch to one instance. Its
`results/harness-diagnostic/diagnostic.json` and `.eval` log are explicitly marked
as infrastructure diagnostics and excluded from the agent comparison.

Sources: [Inspect agents](https://inspect.aisi.org.uk/agents.html),
[Inspect Evals SWE-bench](https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/swe_bench),
[Monty Python API](https://pydantic.dev/docs/monty/quickstart/python/).
