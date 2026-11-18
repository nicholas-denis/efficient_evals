"""Small Inspect tasks for the adapter tests. They run on Inspect's mock model, with no key.

The mock model answers every prompt with the same text, "Default output from mockllm/model".
A sample whose target is "Default" is therefore scored right, and one whose target is "zebra"
wrong, which gives known scores without any real model.
"""

from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Scorer, Target, accuracy, includes, scorer
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver

FAIL_BELOW = 0  # samples q0 .. q<FAIL_BELOW - 1> raise an error; tests change this


def right(j: int) -> bool:
    return j % 3 != 0


@solver
def sometimes_fail() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if int(str(state.sample_id)[1:]) < FAIL_BELOW:
            raise RuntimeError("402 insufficient funds")
        return state

    return solve


def samples(n: int) -> list[Sample]:
    return [
        Sample(id=f"q{j}", input=f"Question {j}?", target="Default" if right(j) else "zebra")
        for j in range(n)
    ]


@task
def quiz(n: int = 12) -> Task:
    return Task(
        dataset=MemoryDataset(samples(n)), solver=[sometimes_fail(), generate()], scorer=includes()
    )


@scorer(metrics={"strict": [accuracy()], "loose": [accuracy()]})
def two_values() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        ok = target.text in state.output.completion
        return Score(value={"strict": 1.0 if ok else 0.0, "loose": 1.0})

    return score


@task
def graded(n: int = 6) -> Task:
    return Task(dataset=MemoryDataset(samples(n)), solver=[generate()], scorer=two_values())


def not_a_task(**_: Any) -> str:
    return "nothing"
