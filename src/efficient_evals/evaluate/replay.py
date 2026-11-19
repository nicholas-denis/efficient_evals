"""Replay: test a method on systems whose full results are known.

For each budget and each replication, the method plans a selection, the target systems'
scores on the chosen items are looked up, and the estimates are compared with the truth (each
target's mean over the whole frame). Nothing is run on an endpoint.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import stats

from efficient_evals.data.matrix import ScoreMatrix
from efficient_evals.data.result_cache import SystemKey
from efficient_evals.data.suite import Suite
from efficient_evals.estimate.base import Results
from efficient_evals.method import Method
from efficient_evals.suite import SuitePlan

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class IntervalRecord:
    """How one named interval did in a replay: arrays [budget, replication, target]."""

    covered: npt.NDArray[np.bool_]
    width: npt.NDArray[np.float32]
    kind: str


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
    se: npt.NDArray[np.float32] | None  # the estimator's own standard error, if it gives one
    covered: npt.NDArray[np.bool_] | None  # whether the interval contains the truth
    width: npt.NDArray[np.float32] | None  # interval width
    interval_kind: str
    level: float
    seed: int
    seconds: float
    binary: bool = False  # whether every target score is 0 or 1
    # every interval the estimator computed, by name; `covered` and `width` are the main one
    intervals: Mapping[str, IntervalRecord] = field(default_factory=dict)
    interval: str = ""  # the name of the main interval, when the estimator names it
    # which estimator a prediction-powered method resolved to, at each budget: it can differ,
    # because a predictor that is cross-fitted on few answers need not be on many
    estimators: tuple[str, ...] = ()
    # items actually evaluated at each budget: more than the budget for a method that adds
    # a sample of fixed size. Empty means the budgets themselves
    used: tuple[int, ...] = ()

    @property
    def estimator(self) -> str:
        """The estimator used; several names joined by ' / ' if it differs between budgets."""
        return " / ".join(dict.fromkeys(name for name in self.estimators if name))

    @property
    def replications(self) -> int:
        return int(self.error.shape[1])

    def save(self, path: str | Path) -> Path:
        """Write every replication to a compressed .npz file, for analysis without rerunning."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "method": self.method,
            "budgets": list(self.budgets),
            "targets": [[s.provider, s.model] for s in self.targets],
            "N": self.N,
            "interval_kind": self.interval_kind,
            "level": self.level,
            "seed": self.seed,
            "seconds": self.seconds,
            "binary": self.binary,
            "intervals": {name: record.kind for name, record in self.intervals.items()},
            "interval": self.interval,
            "estimators": list(self.estimators),
            "used": list(self.used),
        }
        arrays: dict[str, npt.NDArray[Any]] = {
            "truth": self.truth,
            "item_variance": self.item_variance,
            "error": self.error,
        }
        for name in ("se", "covered", "width"):
            values = getattr(self, name)
            if values is not None:
                arrays[name] = values
        for name, record in self.intervals.items():
            arrays[f"covered__{name}"] = record.covered
            arrays[f"width__{name}"] = record.width
        with out.open("wb") as handle:
            # numpy types the keyword arguments too narrowly for a dict of arrays
            np.savez_compressed(handle, meta=np.array(json.dumps(meta)), **arrays)  # type: ignore[arg-type]
        return out

    @classmethod
    def load(cls, path: str | Path) -> ReplayResult:
        """Read a file written by `save`."""
        with np.load(Path(path), allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta"]))
            data = {name: archive[name] for name in archive.files if name != "meta"}
        return cls(
            method=meta["method"],
            budgets=tuple(meta["budgets"]),
            targets=tuple(SystemKey(p, m) for p, m in meta["targets"]),
            N=meta["N"],
            truth=data["truth"],
            item_variance=data["item_variance"],
            error=data["error"],
            se=data.get("se"),
            covered=data.get("covered"),
            width=data.get("width"),
            interval_kind=meta["interval_kind"],
            level=meta["level"],
            seed=meta["seed"],
            seconds=meta["seconds"],
            binary=meta["binary"],
            intervals={
                name: IntervalRecord(data[f"covered__{name}"], data[f"width__{name}"], kind)
                for name, kind in meta.get("intervals", {}).items()
            },
            interval=meta.get("interval", ""),
            estimators=tuple(meta.get("estimators", ())),
            used=tuple(meta.get("used", ())),
        )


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
    mae_p95: float  # 95th percentile over replications of the mean absolute error across targets
    rmse: float
    rmse_se: float
    srs_rmse: float  # what the mean of a simple random sample of n items would achieve (theory)
    efficiency: float  # (srs_rmse / rmse)^2: above 1 means better than simple random sampling
    # Kendall's tau between estimated and true scores across the targets, averaged over
    # replications: how well the method ranks systems (1 = same order as the truth)
    tau: float
    tau_se: float
    coverage: float | None  # share of intervals containing the truth
    coverage_se: float | None
    coverage_p05: float | None  # 5th percentile over targets of each target's own coverage
    width: float | None  # mean interval width
    interval: str = ""  # which interval the coverage and width are for, when it has a name
    interval_kind: str = ""  # what that interval rests on: design, model, assumed
    # items actually evaluated; more than n for a method that adds a sample of fixed size.
    # srs_rmse and efficiency compare with a simple random sample of this many items
    n_used: int = 0
    estimator: str = ""  # which estimator a prediction-powered method resolved to


class _Recorder:
    """Collects one method's errors and intervals on one task's targets."""

    def __init__(self, targets: ScoreMatrix, budgets: int, replications: int) -> None:
        if not targets.complete:
            raise ValueError("target systems must have a score on every item")
        self.targets = targets
        self.truth = targets.truth()
        self.scores = np.asarray(targets.scores)
        self.shape = (budgets, replications, targets.n_systems)
        self.error = np.empty(self.shape, dtype=np.float32)
        self.se: npt.NDArray[np.float32] | None = None
        self.covered: npt.NDArray[np.bool_] | None = None
        self.width: npt.NDArray[np.float32] | None = None
        self.kind = "none"
        self.named: dict[str, IntervalRecord] = {}
        self.interval = ""
        self.estimators = [""] * budgets
        self.used = [0] * budgets

    def add(self, b: int, rep: int, results: Results) -> None:
        self.error[b, rep] = results.estimate - self.truth
        self.used[b] = results.n
        if results.se is not None:
            if self.se is None:
                self.se = np.full(self.shape, np.nan, dtype=np.float32)
            self.se[b, rep] = results.se
        if results.lower is not None and results.upper is not None:
            if self.covered is None or self.width is None:
                self.covered = np.zeros(self.shape, dtype=bool)
                self.width = np.full(self.shape, np.nan, dtype=np.float32)
                self.kind = results.interval_kind
            self.covered[b, rep] = (results.lower <= self.truth) & (self.truth <= results.upper)
            self.width[b, rep] = results.upper - results.lower
            self.interval = str(results.details.get("interval") or "")
        self.estimators[b] = str(results.details.get("resolved") or "")
        for name, bounds in results.intervals.items():
            if name not in self.named:
                self.named[name] = IntervalRecord(
                    np.zeros(self.shape, dtype=bool),
                    np.full(self.shape, np.nan, dtype=np.float32),
                    bounds.kind,
                )
            record = self.named[name]
            record.covered[b, rep] = (bounds.lower <= self.truth) & (self.truth <= bounds.upper)
            record.width[b, rep] = bounds.upper - bounds.lower

    def result(
        self, method: str, budgets: Sequence[int], level: float, seed: int, seconds: float
    ) -> ReplayResult:
        return ReplayResult(
            method=method,
            budgets=tuple(int(n) for n in budgets),
            targets=self.targets.systems,
            N=self.targets.frame.N,
            truth=self.truth,
            item_variance=self._item_variance(),
            error=self.error,
            se=self.se,
            covered=self.covered,
            width=self.width,
            interval_kind=self.kind,
            level=level,
            seed=seed,
            seconds=seconds,
            binary=self.targets.frame.weights is None
            and bool(((self.scores == 0) | (self.scores == 1)).all()),
            intervals=dict(self.named),
            interval=self.interval,
            estimators=tuple(self.estimators),
            used=tuple(self.used),
        )

    def _item_variance(self) -> FloatArray:
        """Variance over items of each target's scores (of w * y when the frame has weights)."""
        weights = self.targets.frame.weights
        if weights is None:
            return np.asarray(self.scores.var(axis=1, ddof=1, dtype=np.float64))
        return np.asarray((self.scores * weights[None, :]).var(axis=1, ddof=1))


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
    if replications < 1 or not budgets:
        raise ValueError("need at least one budget and one replication")
    recorder = _Recorder(targets, len(budgets), replications)
    frame = targets.frame
    started = time.perf_counter()
    for b, n in enumerate(budgets):
        for rep in range(replications):
            rng = np.random.default_rng([seed, n, rep])
            plan = method.plan(frame, n, history=history, rng=rng)
            columns = frame.positions(plan.item_ids)
            recorder.add(b, rep, plan.estimate_many(recorder.scores[:, columns], level=level))
    return recorder.result(method.name, budgets, level, seed, time.perf_counter() - started)


def replay_suite(
    method: Method,
    targets: Suite,
    budgets: Sequence[int],
    *,
    history: Suite | None = None,
    replications: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, ReplayResult]:
    """`replay` on every task of a suite at once: one `ReplayResult` per task.

    budgets  items per task; every task is given the same number
    In each (budget, replication) the method plans every task, and the target systems' scores
    on all the chosen items go to one suite plan. A method that fits one ability across tasks
    (`ability: suite`) uses them together. Any other method gets, task by task, exactly what
    `replay` gives on that task: each task's plan draws from the generator `replay` would use.

    Errors are measured per task against that task's own truth, and are never pooled over tasks.

    A method whose predictor learns across benchmarks (`selected_sources`) is handed, for
    each task, the targets' full results on the other tasks of the suite: the situation of
    a system already run in full elsewhere and now evaluated on one more benchmark. Other
    methods do not see them.
    """
    if replications < 1 or not budgets:
        raise ValueError("need at least one budget and one replication")
    if history is not None and history.task_names != targets.task_names:
        raise ValueError("history and targets must be suites of the same tasks, in the same order")
    recorders = {
        task: _Recorder(targets[task], len(budgets), replications) for task in targets.task_names
    }
    frames = targets.frames
    elsewhere = {  # built once, so that a predictor can tell it is asked the same thing again
        task: {
            other: (np.arange(frames[other].N), recorders[other].scores)
            for other in recorders
            if other != task
        }
        for task in recorders
    }
    started = time.perf_counter()
    for b, n in enumerate(budgets):
        for rep in range(replications):
            plans = {
                task: method.plan(
                    frame,
                    n,
                    history=None if history is None else history[task],
                    rng=np.random.default_rng([seed, n, rep]),
                )
                for task, frame in frames.items()
            }
            scores = {
                task: recorders[task].scores[:, frames[task].positions(plan.item_ids)]
                for task, plan in plans.items()
            }
            results = SuitePlan(method.name, plans).estimate_many(
                scores, level=level, known=elsewhere if len(recorders) > 1 else None
            )
            for task, recorder in recorders.items():
                recorder.add(b, rep, results[task])
    seconds = (time.perf_counter() - started) / len(recorders)
    return {
        task: recorder.result(method.name, budgets, level, seed, seconds)
        for task, recorder in recorders.items()
    }


def combine_targets(results: Sequence[ReplayResult]) -> ReplayResult:
    """Replays of one method on different target systems, as one result over all of them.

    A leave-one-out study replays each target with its own history; this puts the targets side
    by side so that they are summarised together. The replays must share method, budgets and
    replications.
    """
    first = results[0]
    for other in results[1:]:
        if (other.budgets, other.replications, other.N) != (
            first.budgets,
            first.replications,
            first.N,
        ):
            raise ValueError("replays to combine must share budgets, replications and items")

    def side_by_side(name: str) -> Any:
        parts = [getattr(result, name) for result in results]
        return None if any(part is None for part in parts) else np.concatenate(parts, axis=2)

    return ReplayResult(
        method=first.method,
        budgets=first.budgets,
        targets=tuple(system for result in results for system in result.targets),
        N=first.N,
        truth=np.concatenate([result.truth for result in results]),
        item_variance=np.concatenate([result.item_variance for result in results]),
        error=np.concatenate([result.error for result in results], axis=2),
        se=side_by_side("se"),
        covered=side_by_side("covered"),
        width=side_by_side("width"),
        interval_kind=first.interval_kind,
        level=first.level,
        seed=first.seed,
        seconds=sum(result.seconds for result in results),
        binary=all(result.binary for result in results),
        intervals={
            name: IntervalRecord(
                np.concatenate([result.intervals[name].covered for result in results], axis=2),
                np.concatenate([result.intervals[name].width for result in results], axis=2),
                record.kind,
            )
            for name, record in first.intervals.items()
            if all(name in result.intervals for result in results)
        },
        interval=first.interval,
        estimators=first.estimators,
        used=first.used,
    )


def _mean_and_se(per_replication: FloatArray) -> tuple[float, float]:
    """Mean over replications, and its Monte Carlo standard error."""
    r = len(per_replication)
    se = float(per_replication.std(ddof=1) / math.sqrt(r)) if r > 1 else math.nan
    return float(per_replication.mean()), se


def _rank_agreement(truth: FloatArray, error: FloatArray) -> FloatArray:
    """Kendall's tau-b between truth and estimate across targets, one value per replication.

    A replication whose estimates are all equal has no ranking; it counts as 0, as in the
    Anchor Points code.
    """
    out = np.zeros(len(error))
    if len(truth) < 2 or np.ptp(truth) == 0:
        return out
    for r, row in enumerate(error):
        value = stats.kendalltau(truth, truth + row).statistic
        out[r] = 0.0 if np.isnan(value) else value
    return out


def summarise(result: ReplayResult, *, every_interval: bool = False) -> list[BudgetSummary]:
    """One row of accuracy measures per budget.

    The coverage and width of a row are those of the main interval. With `every_interval`, a
    method that computed several intervals gets one row per budget and interval: the accuracy
    columns repeat, and the coverage and width are those of the interval named in the row.
    """
    shown: list[tuple[str, str, Any, Any]] = [
        (result.interval, result.interval_kind, result.covered, result.width)
    ]
    if every_interval:
        shown += [
            (name, record.kind, record.covered, record.width)
            for name, record in result.intervals.items()
            if name != result.interval
        ]
    rows = []
    for b, n in enumerate(result.budgets):
        err = result.error[b].astype(np.float64)  # [replication, target]
        bias, bias_se = _mean_and_se(err.mean(axis=1))
        mae_per_replication = np.abs(err).mean(axis=1)
        tau, tau_se = _mean_and_se(_rank_agreement(result.truth, err))
        mae, mae_se = _mean_and_se(mae_per_replication)
        mse, mse_se = _mean_and_se((err**2).mean(axis=1))
        rmse = math.sqrt(mse)
        m = result.used[b] if result.used else n  # items actually evaluated
        srs_var = float(((1 - m / result.N) * result.item_variance / m).mean())
        for name, kind, covered, width in shown:
            coverage = coverage_se = coverage_p05 = mean_width = None
            if covered is not None and width is not None:
                hit = covered[b].astype(np.float64)
                coverage, coverage_se = _mean_and_se(hit.mean(axis=1))
                coverage_p05 = float(np.percentile(hit.mean(axis=0), 5))
                mean_width = float(width[b].mean())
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
                    mae_p95=float(np.percentile(mae_per_replication, 95)),
                    rmse=rmse,
                    rmse_se=mse_se / (2 * rmse) if rmse > 0 else 0.0,
                    srs_rmse=math.sqrt(srs_var),
                    efficiency=srs_var / mse if mse > 0 else math.inf,
                    tau=tau,
                    tau_se=tau_se,
                    coverage=coverage,
                    coverage_se=coverage_se,
                    coverage_p05=coverage_p05,
                    width=mean_width,
                    interval=name,
                    interval_kind="" if coverage is None else kind,
                    n_used=m,
                    estimator=result.estimators[b] if result.estimators else "",
                )
            )
    return rows


def format_summary(rows: Sequence[BudgetSummary]) -> str:
    """A plain-text table of `summarise` rows."""
    head = (
        f"{'method':16s} {'n':>6s} {'bias':>8s} {'(se)':>8s} {'MAE':>7s} {'MAE p95':>7s} {'RMSE':>7s} "
        f"{'SRS RMSE':>8s} {'effic.':>6s} {'tau':>6s} {'cover':>6s} {'(se)':>7s} {'p05':>6s} {'width':>6s}"
    )
    lines = [head]
    for r in rows:
        line = (
            f"{r.method:16s} {r.n:6d} {r.bias:+8.4f} {r.bias_se:8.4f} {r.mae:7.4f} {r.mae_p95:7.4f} "
            f"{r.rmse:7.4f} "
            f"{r.srs_rmse:8.4f} {r.efficiency:6.2f} {r.tau:6.3f}"
        )
        if r.coverage is not None and r.coverage_se is not None:
            line += f" {r.coverage:6.3f} {r.coverage_se:7.4f} {r.coverage_p05:6.3f} {r.width:6.3f}"
            if r.interval:
                line += f"  {r.interval} ({r.interval_kind})"
        lines.append(line)
    return "\n".join(lines)
