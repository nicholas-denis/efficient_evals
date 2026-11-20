# Coding-agent evals


One Inspect harness runs two coding agents: Codex and a minimal pure-python agent. It gives both agents the same task IDs and grades their patches with the upstream scorer.

```text
[1] Runner selects task IDs and prepares images
  |
  v
[2] Inspect CLI adapter passes the issue on stdin
  |
  v
Fresh task sandbox for each agent
  |-- Python CLI (own model client and tool loop)
  |-- Codex CLI (codex exec)
  |
  v
Repository changes -> SWE-bench scorer -> Inspect logs and CSV

Model calls from either CLI
  -> [3] Inspect model bridge (usage and limits) -> Configured model API
```

### Integration points in the diagram

The `solver=` argument is the handoff. It lets the two CLIs use their own tool loops while the `inspect_evals` task supplies the dataset, sandbox setup, and scorer. Shortened excerpts show the three handoffs. [Runner](../agent_evals/runner.py) · [CLI adapter](../agent_evals/cli_adapter.py)

```python
# [1] Load the benchmark task and install the CLI solver.
BENCHMARKS = {"swe_bench": "inspect_evals.swe_bench:swe_bench"}
agent_task = load_task(args.benchmark, effective_task_args)
select_samples(agent_task, args.limit, ids)
logs = eval(agent_task, solver=cli_agent(configs[name]), model=args.model)

# [2] Pass the issue and launch the agent in the task sandbox.
prompt = user_prompt(state.messages).text
result = await sandbox().exec(command, input=prompt, cwd=config.cwd, env=environment)

# [3] Before launch, set the model API endpoint to Inspect's local bridge.
async with model_connection(bridge_state, config.model_bridge) as bridge:
    if bridge:
        environment["OPENAI_BASE_URL"] = f"http://127.0.0.1:{bridge.port}/v1"
```

---

## Full-suite attempt · GPT-6.1 Terra

| Agent | Scored / planned | Resolved (% of scored) | Median tokens per scored task | Limits reached | Errors | No saved record |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 359/500 | 287 (79.9%) | 96,119 | 0 | 1 | 140 |
| Codex | 360/500 | 292 (81.1%) | 235,766 | 5 | 0 | 140 |

The run used a 1M-token cap per task. Usage includes cached input. [Terra logs](../results/swe-bench-full/)

---

## Full-suite attempt · GPT-6.2 Sol

| Agent | Scored / planned | Resolved (% of scored) | Median tokens per scored task | Limits reached | Errors | No saved record |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 468/500 | 375 (80.1%) | 65,513 | 0 | 16 | 16 |
| Codex | 468/500 | 376 (80.3%) | 204,782 | 7 | 16 | 16 |

Both agents scored the same 468 tasks with a 1M-token cap per task. Usage includes cached input. [Sol report](../results/swe-bench-full-sol/report.md)


## Further work

- The agent team (my team) doesn't actually build coding agents (yet), so we need to look at more appropriate benchmarks.
- Custom benchmarks for custom agents?
- IF we could make these evals fast enough, could they be a useful part of agent dev workflow?
