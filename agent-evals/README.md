# CLI coding-agent evaluations

Inspect is the evaluation wrapper. An agent is an independent, non-interactive
executable, written in any language. The wrapper does not import agent code or
provide its tool loop. It launches a command inside the benchmark container,
passes the public issue, waits for exit, and lets `inspect_evals` grade the files
that command changed.

## The boundary

```text
Inspect + inspect_evals                    Agent process in task container
--------------------------------------    ---------------------------------
load issue and exact repository checkout -> stdin / prompt-file argument
start sandbox and optional model proxy  -> ordinary model API endpoint
launch configured argv                  -> agent's own loop, tools, file edits
record model usage through the proxy    <- ordinary model API requests
wait for exit; save stdout/stderr        <- process output and exit status
run upstream tests on the changed files
```

The standard CLI contract is:

- The command runs in the sample's repository directory (`/testbed` for SWE-bench).
- The public prompt is supplied on stdin. Commands can instead use `{prompt}` or
  `{prompt_file}` in their argv, or the `AGENT_PROMPT_FILE` environment variable.
- The agent modifies files directly and exits without interactive input.
- Exit status zero means the process completed; the benchmark scorer determines
  whether the patch is correct. A nonzero exit becomes a sample error.
- Agents own their tools and tool execution. No `TaskState`, Python callbacks,
  reference patches, or hidden-test metadata are passed to them.

[cli_adapter.py](agent_evals/cli_adapter.py) is the Inspect integration.
The runner reads command profiles; adding an agent does not require changing
that Python adapter.

## Model access and limits

By default the wrapper uses Inspect's `sandbox_agent_bridge`. It supplies
OpenAI, Anthropic, and Gemini API endpoints on the container's loopback interface.
The CLI calls a normal model API; Inspect routes those calls to the configured
backend, records usage, and enforces the evaluation's token/turn limits.
The backend API key stays on the host. The CLI receives a dummy credential.
Keep real credentials in the host environment or ignored `.env`, not in command
profiles or command-line arguments.

The examples use `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `AGENT_MODEL=inspect`.
Your actual backend model is selected by the wrapper's `--model` option or
`INSPECT_EVAL_MODEL`. This supports an agent implemented with an SDK, raw HTTP,
a native binary, or another language.

A command that does not use these supported model endpoints can still run with
`"model_bridge": false`, but its internal model usage is **not observable** and
Inspect cannot enforce its token/turn budget. The process timeout and benchmark
scoring still apply. Direct network access remains governed by the task sandbox.

## Independent example agents

| CLI | Agent implementation | Dependencies inside the agent process |
| --- | --- | --- |
| `python` | [python_agent.py](agents/python_agent.py): explicit HTTP/model/tool loop | Python standard library only; no Inspect imports |
| `codex` | [codex_agent.sh](agents/codex_agent.sh): bash script invoking `codex exec` | Codex Linux executable |

These are independent scripts with no shared agent code. Run the Python agent
as `python3 agents/python_agent.py` and the Codex agent as
`bash agents/codex_agent.sh`. Each has one script entry point. Python contains its
own model client, command tool, and loop. Codex supplies its own implementation.
Neither agent imports Inspect or the evaluation wrapper.

The two agents use different prompts, tools, and repair policies, so these runs
compare agents, not orchestration frameworks in isolation.

Each example also runs directly outside evaluation, using your own exported API
configuration. For example, the Python CLI needs no installed third-party packages:

```bash
printf '%s' 'Fix the issue described here' | python3 -S \
  agents/python_agent.py --model your-model \
  --base-url https://your-provider.example/v1 --cwd /path/to/repository
```

## Install

The host needs Python 3.12+, Docker, and Docker Compose v2:

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
cp .env.example .env
# Set your backend API key and model configuration in .env.
```

Direct dependencies are pinned in `pyproject.toml`; `requirements.lock` records
the host environment. SWE-bench is pinned to 3.0.17 for compatibility with the
Inspect Evals 0.29.0 scorer.

For an OpenAI-compatible proxy, an example `.env` configuration is:

```dotenv
OPENAI_API_KEY=your-key
INSPECT_EVAL_MODEL=openai-api/proxy/openai/gpt-6.1-terra
INSPECT_EVAL_MODEL_BASE_URL=https://your-provider.example/v1
INSPECT_EVAL_MODEL_ARGS='{"api_key_var":"OPENAI_API_KEY","responses_api":true}'
```

`openai-api/proxy/` selects Inspect's provider adapter and service label. The
backend receives `openai/gpt-6.1-terra`. The CLI inside the container instead
requests `inspect` from the local bridge; it does not need the backend identity.

## Run the examples on SWE-bench

```bash
.venv/bin/agent-evals --limit 20 --build-agent-images
```

The runner builds and evaluates four instances per batch, using fresh containers
for each agent. New batch images/cache are reclaimed afterward; resources that
existed when the run started are preserved. Results are saved after each batch.
With `--parallel-agents`, each agent runs in its own evaluator process against
the same image batch. Four samples per agent means eight concurrent evaluations
for two agents, while retaining just four instance images.
Image building
can use the network to install runtimes. The benchmark containers retain the
upstream no-network setting; model calls travel through the local bridge.

[docker/agent-runtime.Dockerfile](docker/agent-runtime.Dockerfile) installs a
separate Python runtime and the supplied Linux Codex executable. It does
not replace the repository's Python/test environment. A Linux Codex binary must be on PATH, or supplied with `--codex-binary`.
Source files declared in
[configs/agents.json](configs/agents.json) are uploaded outside the repository
before execution. The Docker build context is only `docker/`, not the workspace
or `.env`.

The default first 20 SWE-bench Verified instances are Astropy cases, not a
representative performance estimate. Defaults per sample: 1,000,000 cumulative
tokens (including cached input), 200 model calls, and 3,600 seconds. `--max-steps`
and `--tool-timeout` can also be passed to CLIs through profile placeholders;
custom commands decide which agent-specific flags they accept.

```bash
# One independent agent, one instance:
.venv/bin/agent-evals --agents python --limit 1 --build-agent-images

# Reuse previously built runtime images:
.venv/bin/agent-evals --agents python --limit 1 \
  --task-args '{"image_name_template":"coding-agent-evals/{id}:cli"}'

# Prepare dataset selection/configuration without launching agents:
.venv/bin/agent-evals --limit 20 --prepare-only
```

## Drop in another CLI

Create a JSON file, for example `my-agents.json`:

```json
{
  "agents": [{
    "name": "my-agent",
    "command": ["/opt/my-agent", "--task-file", "{prompt_file}"],
    "cwd": "/testbed",
    "model_bridge": true
  }]
}
```

Then run:

```bash
.venv/bin/agent-evals --agents-config my-agents.json --limit 20
```

The executable and its runtime must exist inside the benchmark images. Use
`files` to upload specific binaries/scripts, supply compatible prebuilt images
through the benchmark's `image_name_template`, or build a custom layer using
`--build-agent-images --agent-dockerfile path/to/Dockerfile`. Custom Dockerfiles
receive the selected upstream image through `ARG BENCHMARK_IMAGE`.
Upload source paths are relative to the profile JSON file. Commands are argv
arrays, not interpolated shell strings. To intentionally run a shell script,
use `["sh", "-c", "..."]`.

[configs/agents.json](configs/agents.json) contains the single Codex launch profile:
`bash agents/codex_agent.sh`, with stdin input and a Responses API provider
configured through environment variables. The default runtime image includes
the supplied Linux Codex binary, its available companion executables, ripgrep,
and Codex-backed `apply_patch`. The image build verifies an actual patch and
search through a login shell. Its
approval/sandbox bypass is intended only for execution inside the task container.
The default `codex` profile uses the bash script in `agents/`.

## Results and additional benchmarks

`results/`, `.env`, and environment-file copies are gitignored. Only the generic
`.env.example` template is intended for committing. Each run saves:

- `manifest.json`: CLI profiles, selection, model settings, limits, and run state.
- `<agent>/*.eval`: native Inspect model traces, usage and scorer results.
- `<agent>/cli/`: stdout, stderr and exit status for normally completed processes.
- `summary.json`, `summary.csv`, and a host dependency snapshot.

The bridge records model traffic; arbitrary tools executed inside an external
CLI are not automatically Inspect tool events. The agent can log its own tool
activity to stdout/stderr, as the examples do. Forced termination may leave only
the native model trace rather than final CLI output artifacts.

```bash
.venv/bin/inspect view --log-dir results
.venv/bin/python -m agent_evals.report results/<run-directory>
```

The export command produces per-instance CSV/JSON and generated patches. Earlier
in-process prototype results remain historical; they are not scores for these
new CLI implementations.

Use `--benchmark module:factory --task-args '{...}'` for other `inspect_evals`
tasks, installing their extras first. The task retains its setup, dataset,
sandbox and scorer. A repository-editing CLI needs a benchmark that supplies an
appropriate filesystem environment and grades file changes.

## Sampled runs and PPI

From the repository root, install both local packages in one environment.

```bash
python3 -m venv .venv
.venv/bin/pip install -e . -e './agent-evals[dev]'
```

`agent-efficient-evals` reads the shared framework's run and benchmark YAML
formats. In CLI mode, `models[].name` selects a profile from
[`configs/agents.json`](configs/agents.json) or `--agents-config`. The
`model` and `endpoint` fields configure the backing model. The cache
distinguishes agent profiles, uploaded code, backing models and run budgets.
Version the benchmark definition when a prebuilt image or another external
runtime changes under the same name.

The SWE-bench Verified example uses `item_mean`, the fraction of archived
systems that solved each task. The import command below downloads five
published, complete leaderboard results from the pinned archive revision and
stores them as borrowed history in the shared cache. It checks the resolved
IDs against the full 500-item Inspect dataset. The target agents' scores are
cached under the Inspect benchmark definition. Set the backing model and
endpoint in the run YAML and configure the endpoint credentials in the
environment, the root `.env`, or `agent-evals/.env`.
[Example run](configs/run_ppi.yaml) · [SWE-bench archive](https://github.com/SWE-bench/experiments)

```bash
.venv/bin/python -m agent_evals.swe_bench_history agent-evals/configs/run_ppi.yaml
.venv/bin/agent-efficient-evals agent-evals/configs/run_ppi.yaml --build-agent-images --batch-size 1 --dry-run
.venv/bin/agent-efficient-evals agent-evals/configs/run_ppi.yaml --build-agent-images --batch-size 1
```

To run other benchmarks, add their Inspect task, arguments, and scorer to the
benchmark definitions and list them in `benchmarks` in the run YAML. A scorer
field can be selected with `scorer: scorer_name/value_name`. For benchmarks
with no archive, you can seed history by running a cheaper configuration over
every item with the `method` block removed. Set `min_history` to the number of
complete historical configurations available. Keep the history fixed when
comparing runs. The current PPI
estimator targets an unweighted mean of per-item scores in `[0, 1]` and returns
an approximate t interval with a finite-population correction. It requires
a simple random sample and predictions independent of the scores used for
correction. To compare with sample-only inference or start without history,
use `estimator: {kind: srs_mean, interval: t}` with the same seed and sample
size. The shared cache reuses the scores.

Omit `--build-agent-images` for benchmarks whose sandboxes already have the
CLI runtime. A CLI profile must suit the benchmark's sandbox and how it scores
outputs. Use `--native` to run the benchmark's own Inspect solver instead,
with the same sampling and estimation configuration.

## Validation

```bash
.venv/bin/pytest -q
RUN_DOCKER_TESTS=1 .venv/bin/pytest -q tests/test_cli_docker.py
```

Docker tests require the `astropy__astropy-12907` example runtime image; build it
with `--agents python --limit 1 --build-agent-images --prepare-only` first. They
use scripted model responses, not paid inference or benchmark performance claims.
They test a non-Python shell agent, the independent Python CLI, bridged model
usage, and enforcement of an Inspect token limit on an external process.

Sources: [Inspect sandbox agent bridge](https://inspect.aisi.org.uk/agent-bridge.html),
[Inspect Evals SWE-bench](https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/swe_bench).

## Larger comparison

```bash
.venv/bin/agent-evals --agents codex python --limit 50 \
  --token-limit 1000000 --max-steps 200 --time-limit 3600 \
  --build-agent-images --max-samples 4 --output results/swe-bench-100
```

This selects 50 matched instances per agent (100 evaluations total). Token usage
remains recorded even with the larger stopping budget. These remain capped runs;
check reached limits when interpreting efficiency or success rates.

For all 500 SWE-bench Verified instances with both agents (1,000 evaluations):

```bash
.venv/bin/agent-evals --agents codex python --limit 0 \
  --build-agent-images --batch-size 4 --max-samples 4 --parallel-agents \
  --token-limit 1000000 --max-steps 200 --time-limit 3600 \
  --output results/swe-bench-full
```
