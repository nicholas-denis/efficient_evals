"""Plans over a suite of tasks: one ordinary plan per task, estimated together.

A suite plan exists for estimators that learn something from a system's answers on all the
tasks at once. Today that is p-IRT and gp-IRT with `ability: suite`, which fit one ability
vector to the system's answers on every task's chosen items (tinyBenchmarks on a leaderboard).
Every other method behaves exactly as it does task by task.

The output is always one result per task. Nothing is pooled or averaged over tasks.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt

from efficient_evals.data.frame import ItemFrame
from efficient_evals.data.suite import Suite
from efficient_evals.estimate.base import Result, Results
from efficient_evals.estimate.irt import FittedIRT
from efficient_evals.method import Method, Plan
from efficient_evals.models.irt import joint_abilities


@dataclass(frozen=True)
class SuitePlan:
    """The items to evaluate on each task, and the fitted estimators that will use the scores."""

    method: str
    plans: Mapping[str, Plan]

    def __post_init__(self) -> None:
        if not self.plans:
            raise ValueError("a suite plan needs at least one task")
        object.__setattr__(self, "plans", MappingProxyType(dict(self.plans)))

    @property
    def item_ids(self) -> dict[str, tuple[str, ...]]:
        """The items to evaluate, per task."""
        return {task: plan.item_ids for task, plan in self.plans.items()}

    @property
    def n(self) -> int:
        """Items to evaluate over all tasks."""
        return sum(len(plan.item_ids) for plan in self.plans.values())

    def estimate_many(
        self,
        scores: Mapping[str, npt.ArrayLike],
        *,
        level: float = 0.95,
        known: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Results]:
        """Estimates for several systems: `scores[task]` is [system, item] in that task's order.

        Returns one `Results` per task, each with one estimate (and interval) per system.

        known  for each task, the same systems' scores on other benchmarks,
               {task: {other task: (positions, scores)}}; used by methods whose predictor
               learns across benchmarks, ignored by the others
        """
        missing = [task for task in self.plans if task not in scores]
        if missing:
            raise KeyError(f"scores are missing for tasks {missing}")
        shared = {
            task: plan.fitted
            for task, plan in self.plans.items()
            if isinstance(plan.fitted, FittedIRT) and plan.fitted.ability == "suite"
        }
        if not shared:
            return {
                task: plan.estimate_many(
                    scores[task], level=level, known=None if known is None else known.get(task)
                )
                for task, plan in self.plans.items()
            }
        if len(shared) != len(self.plans):
            raise ValueError("either every task's estimator shares one ability, or none does")
        # one ability vector per system, from its answers on the chosen items of every task
        thetas = joint_abilities(
            [(fit.model, fit.seen, fit.responses(scores[task])) for task, fit in shared.items()]
        )
        return {
            task: fit.estimate_many(scores[task], level=level, method=self.method, thetas=thetas)
            for task, fit in shared.items()
        }

    def estimate(
        self, scores: Mapping[str, npt.ArrayLike], *, level: float = 0.95
    ) -> dict[str, Result]:
        """Estimates for one system: `scores[task]` are its scores on that task's chosen items."""
        rows = {
            task: np.asarray(scores[task], dtype=np.float64)[None, :]
            for task in self.plans
            if task in scores
        }
        return {
            task: found.result(0) for task, found in self.estimate_many(rows, level=level).items()
        }


def plan_suite(
    method: Method,
    frames: Mapping[str, ItemFrame],
    n: int | Mapping[str, int],
    *,
    history: Suite | None = None,
    rng: np.random.Generator | None = None,
) -> SuitePlan:
    """Plan `method` on every task of a suite.

    frames   the item frame of each task to estimate (a subset of the suite's tasks is fine for
             methods that do not share an ability; `ability: suite` needs answers on all of
             the tasks planned here)
    n        items per task: one number for all, or one per task
    history  the suite of past results; each task's plan learns from its own task's history,
             and from the suite's joint IRT model when the method asks for one
    """
    rng = rng if rng is not None else np.random.default_rng()
    plans = {}
    for task, frame in frames.items():
        size = n if isinstance(n, int) else n[task]
        past = None if history is None else history[task]
        plans[task] = method.plan(frame, size, history=past, rng=rng)
    return SuitePlan(method.name, plans)
