# Independent agents and the evaluation wrapper

There are two agent scripts, with no shared agent code:

- `agents/python_agent.py`: a single-file Python program using only the standard
  library. It owns its HTTP model client, conversation, command tool, and loop.
- `agents/codex_agent.sh`: a bash script that runs `codex exec`. Codex owns its
  prompts, tools, context handling, and repair policy.

Run the scripts directly. There is no package entry point, conditional import
mode, helper module, or evaluator dependency in either agent. They consume an
ordinary prompt and model API configuration and edit their current repository.

The Inspect adapter lives separately in `agent_evals/cli_adapter.py`. It provides
the public task through stdin, launches configured argv in a task container,
records exit status and output, and invokes the upstream benchmark scorer on
changed files. It never imports either agent. Any compatible non-interactive
executable can use the same contract, regardless of implementation language.

A local model API bridge routes ordinary client requests to the configured
backend and lets the evaluator observe usage and enforce model-call and token
limits. Backend credentials stay on the host. The agents do not know which
service implements their configured endpoint. Opaque CLIs can run without this
bridge, but their model usage cannot be metered by Inspect.

For SWE-bench, both agents must localize the defect, understand existing behavior,
edit the checkout, and run useful tests. The scorer separately applies upstream
tests and grades the patch. Successful process exit is not a correct-patch score.
Python is a minimal model/tool loop; Codex is a separate coding-agent product.
Their differences extend beyond control-flow architecture, so the results must
be interpreted as an agent comparison rather than a framework ablation.

The default evaluation selects 20 matched instances per agent. The first 20
SWE-bench Verified instances are all Astropy cases; this is a narrow sample.
Each agent gets the same outer model, 1,000,000 cumulative tokens, 200 model calls,
and 3,600 seconds per instance. The runner processes four instances per batch,
preserving logs before reclaiming only resources newly created for that run.
