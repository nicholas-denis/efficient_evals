"""Replay: test a method on systems whose full results are known.

For each budget and each replication, the method plans a selection, the target systems'
scores on the chosen items are looked up, and the estimates are compared with the truth (each
target's mean over the whole frame). Nothing is run on an endpoint.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from efficient_evals.data.matrix import ScoreMatrix
from efficient_evals.data.result_cache import SystemKey
from efficient_evals.method import Method

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ReplayResult:
    """Errors of one method on every target system, for each budget and replication.

    Arrays indexed [budget, replication, target] hold one entry per simulated evaluation.
    """

    method: str
    budgets: tuple[int, ...]
    targets: tuple[SystemKey, ...]
    N: int  # noqa: N815 - the population size is written N throughout
    truth: FloatArray  # [target] mean score over the whole frame
    item_variance: FloatArray  # [target] variance of the item scores, divisor N - 1
    error: npt.NDArray[np.float32]  # estimate - truth
    covered: npt.NDArray[np.bool_] | None  # whether the interval contains the truth
    width: npt.NDArray[np.float32] | None  # interval width
    interval_kind: str
    level: float
    seed: int
    seconds: float

    @property
    def replications(self) -> int:
        return int(self.error.shape[1])


@dataclass(frozen=True)
class BudgetSummary:
    """Accuracy of one method at one budget, over all targets and replications.

    Each `*_se` is a Monte Carlo standard error: how much the number would move if the
    replications were redone with another seed, for these same target systems.
    """

    method: str
    n: int
    targets: int
    replications: int
    bias: float
    bias_se: float
    mae: float
    mae_se: float
    rmse: float
    rmse_se: float
    srs_rmse: float  # what the mean of a simple random sample of n items would achieve (theory)
    efficiency: float  # (srs_rmse / rmse)^2: above 1 means better than simple random sampling
    coverage: float | None  # share of intervals containing the truth
    coverage_se: float | None
    coverage_p05: float | None  # 5th percentile over targets of each target's own coverage
    width: float | None  # mean interval width


def replay(
    method: Method,
    targets: ScoreMatrix,
    budgets: Sequence[int],
    *,
    history: ScoreMatrix | None = None,
    replications: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> ReplayResult:
    """Simulate `replications` evaluations per budget on every target system.

    targets   full results of the systems to pretend are new; must have no missing scores
    history   full results the method may learn from, over the same frame
    Each (budget, replication) gets its own random generator derived from `seed`, so a result
    does not depend on which other budgets or how many replications were requested.
    One plan is made per (budget, replication) and shared by all targets.
    """
    if not targets.complete:
        raise ValueError("target systems must have a score on every item")
    if replications < 1 or not budgets:
        raise ValueError("need at least one budget and one replication")
    frame = targets.frame
    truth = targets.truth()
    scores = np.asarray(targets.scores)
    shape = (len(budgets), replications, targets.n_systems)
    error = np.empty(shape, dtype=np.float32)
    covered: npt.NDArray[np.bool_] | None = None
    width: npt.NDArray[np.float32] | None = None
    kind = "none"

    started = time.perf_counter()
    for b, n in enumerate(budgets):
        for rep in range(replications):
            rng = np.random.default_rng([seed, n, rep])
            plan = method.plan(frame, n, history=history, rng=rng)
            columns = frame.positions(plan.item_ids)
            results = plan.estimate_many(scores[:, columns], level=level)
            error[b, rep] = results.estimate - truth
            if results.lower is not None and results.upper is not None:
                if covered is None or width is None:
                    covered = np.zeros(shape, dtype=bool)
                    width = np.full(shape, np.nan, dtype=np.float32)
                    kind = results.interval_kind
                covered[b, rep] = (results.lower <= truth) & (truth <= results.upper)
                width[b, rep] = results.upper - results.lower

    return ReplayResult(
        method=method.name,
        budgets=tuple(int(n) for n in budgets),
        targets=targets.systems,
        N=frame.N,
        truth=truth,
        item_variance=np.asarray(scores.var(axis=1, ddof=1, dtype=np.float64)),
        error=error,
        covered=covered,
        width=width,
        interval_kind=kind,
        level=level,
        seed=seed,
        seconds=time.perf_counter() - started,
    )


def _mean_and_se(per_replication: FloatArray) -> tuple[float, float]:
    """Mean over replications, and its Monte Carlo standard error."""
    r = len(per_replication)
    se = float(per_replication.std(ddof=1) / math.sqrt(r)) if r > 1 else math.nan
    return float(per_replication.mean()), se


def summarise(result: ReplayResult) -> list[BudgetSummary]:
    """One row of accuracy measures per budget."""
    rows = []
    for b, n in enumerate(result.budgets):
        err = result.error[b].astype(np.float64)  # [replication, target]
        bias, bias_se = _mean_and_se(err.mean(axis=1))
        mae, mae_se = _mean_and_se(np.abs(err).mean(axis=1))
        mse, mse_se = _mean_and_se((err**2).mean(axis=1))
        rmse = math.sqrt(mse)
        srs_var = float(((1 - n / result.N) * result.item_variance / n).mean())
        coverage = coverage_se = coverage_p05 = mean_width = None
        if result.covered is not None and result.width is not None:
            hit = result.covered[b].astype(np.float64)
            coverage, coverage_se = _mean_and_se(hit.mean(axis=1))
            coverage_p05 = float(np.percentile(hit.mean(axis=0), 5))
            mean_width = float(result.width[b].mean())
        rows.append(
            BudgetSummary(
                method=result.method,
                n=n,
                targets=len(result.targets),
                replications=result.replications,
                bias=bias,
                bias_se=bias_se,
                mae=mae,
                mae_se=mae_se,
                rmse=rmse,
                rmse_se=mse_se / (2 * rmse) if rmse > 0 else 0.0,
                srs_rmse=math.sqrt(srs_var),
                efficiency=srs_var / mse if mse > 0 else math.inf,
                coverage=coverage,
                coverage_se=coverage_se,
                coverage_p05=coverage_p05,
                width=mean_width,
            )
        )
    return rows


def format_summary(rows: Sequence[BudgetSummary]) -> str:
    """A plain-text table of `summarise` rows."""
    head = (
        f"{'method':16s} {'n':>6s} {'bias':>8s} {'(se)':>8s} {'MAE':>7s} {'RMSE':>7s} "
        f"{'SRS RMSE':>8s} {'effic.':>6s} {'cover':>6s} {'(se)':>7s} {'p05':>6s} {'width':>6s}"
    )
    lines = [head]
    for r in rows:
        line = (
            f"{r.method:16s} {r.n:6d} {r.bias:+8.4f} {r.bias_se:8.4f} {r.mae:7.4f} {r.rmse:7.4f} "
            f"{r.srs_rmse:8.4f} {r.efficiency:6.2f}"
        )
        if r.coverage is not None and r.coverage_se is not None:
            line += f" {r.coverage:6.3f} {r.coverage_se:7.4f} {r.coverage_p05:6.3f} {r.width:6.3f}"
        lines.append(line)
    return "\n".join(lines)
