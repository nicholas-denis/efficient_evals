"""Selected sources: find the history systems that predict a given system, across benchmarks.

For a system that already has results on some benchmarks, take every item it has a score on,
over all of those benchmarks, as a row. Describe the row by the history systems' scores on
that item, and take the system's own score as the response. A lasso logistic regression then
keeps the few history systems that predict this system and drops the rest.

The fitted model is not tied to a benchmark: to predict an item it needs only the kept
systems' scores on it. So it predicts a benchmark the system has not been run on at all. Those
predictions do not depend on any sample of the new benchmark, which is what an estimator needs
in order to correct them with a random sample and stay unbiased.

Steps, for all systems to be predicted at once:

1. Candidates: `sources` history systems (all, or a draw, optionally with a `focus`), and if
   `screen` is set, for each system only the candidates most correlated with it.
2. Strength of the lasso: chosen for each system among `alphas` by leaving each known
   benchmark out in turn and scoring the others' fit on it. With a single known benchmark
   there is nothing to leave out, and folds of its items are used instead.
3. Stability: the lasso is refitted on `resamples` random halves of the items; a history
   system is kept if it is selected in at least `threshold` of them. Many history systems are
   near-copies of each other, so one fit's choice among them is partly arbitrary; the
   frequency says how settled each choice is.
4. Final fit: a lightly penalised (ridge) logistic regression on the kept systems.

It needs a history that is a task of a `Suite`: the history systems must have results on
every benchmark involved, measured the same way as the system being predicted.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

from efficient_evals.data.focus import Focus
from efficient_evals.data.frame import ItemFrame
from efficient_evals.data.matrix import draw_systems
from efficient_evals.data.result_cache import SystemKey
from efficient_evals.data.suite import Suite, suite_of

from .base import FloatArray, Known, check_observed, need_history
from .logistic import LogisticFit, choose_alpha, fit_logistic

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix

IntArray = npt.NDArray[np.intp]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Selected:
    """What was selected for each system, and the model fitted on it.

    sources       the candidate history systems, in the order of the columns below
    kept          [system, source]: the history systems the final model uses
    frequency     [system, source]: share of the resamples in which the lasso selected it
    alpha         [system]: the lasso strength chosen
    loss          [system]: the held-out log-loss at that strength
    validated_by  "benchmarks" (each known benchmark left out in turn) or "items"
    rows          how many items the selection was made on, per benchmark
    """

    sources: tuple[SystemKey, ...]
    kept: BoolArray
    frequency: FloatArray
    alpha: FloatArray
    loss: FloatArray
    validated_by: str
    rows: Mapping[str, int]
    fit: LogisticFit

    def names(self, system: int = 0) -> list[tuple[SystemKey, float]]:
        """The history systems kept for one system, with their selection frequencies."""
        order = np.argsort(-self.frequency[system], kind="stable")
        return [
            (self.sources[j], float(self.frequency[system, j]))
            for j in order
            if self.kept[system, j]
        ]


@dataclass(frozen=True)
class _FittedSelectedSources:
    suite: Suite
    task: str
    rows: IntArray  # the candidate history systems, as rows of the suite's matrices
    options: SelectedSources
    # the last selection made from other benchmarks only: it does not depend on this
    # benchmark's sample, and a replay asks for it once per replication
    _last: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def adaptive(self) -> bool:
        return self.options.fit_on == "both"

    @property
    def numbers_per_system(self) -> int:
        """One coefficient per candidate system, when this benchmark's sample is used."""
        return len(self.rows) if self.adaptive else 0

    def _features(self, task: str) -> FloatArray:
        """Each item of a task described by the candidates' scores on it: [item, source]."""
        return np.asarray(self.suite[task].scores[self.rows], dtype=np.float64).T

    def select(
        self, positions: npt.ArrayLike, scores: npt.ArrayLike, known: Known | None = None
    ) -> Selected:
        """Select history systems for each system and fit its model; see the module docstring."""
        opt = self.options
        arrays = [values for _, values in (known or {}).values()]
        if opt.fit_on != "both" and arrays:
            kept_arrays = self._last.get("arrays", [])
            same = len(kept_arrays) == len(arrays) and all(
                a is b for a, b in zip(kept_arrays, arrays, strict=True)
            )
            if same and self._last.get("tasks") == tuple(known or {}):
                selected: Selected = self._last["selected"]
                return selected
        found = self._select(positions, scores, known)
        if opt.fit_on != "both" and arrays:
            self._last.update(arrays=arrays, tasks=tuple(known or {}), selected=found)
        return found

    def _select(
        self, positions: npt.ArrayLike, scores: npt.ArrayLike, known: Known | None = None
    ) -> Selected:
        opt = self.options
        rng = np.random.default_rng(opt.seed)
        blocks: list[tuple[str, FloatArray, FloatArray]] = []  # (benchmark, features, responses)
        for task, (where_raw, values_raw) in (known or {}).items():
            if task == self.task:
                continue  # this benchmark's own items come in through `positions`
            features = self._features(task)
            where, values = check_observed(where_raw, values_raw, len(features))
            if opt.max_items is not None and len(where) > opt.max_items:
                pick = np.sort(rng.choice(len(where), size=opt.max_items, replace=False))
                where, values = where[pick], values[:, pick]
            if len(where):
                blocks.append((task, features[where], values))
        own = self._features(self.task)
        where, values = check_observed(positions, scores, len(own))
        if opt.fit_on == "both" and len(where):
            blocks.append((self.task, own[where], values))
        if not blocks:
            raise ValueError(
                "SelectedSources needs the system's results on at least one other benchmark of "
                f"suite '{self.suite.name}' (pass them as `known`)"
            )
        if len({len(block[2]) for block in blocks} | {len(values)}) != 1:
            raise ValueError("every benchmark must give scores for the same systems")

        x = np.concatenate([block[1] for block in blocks])
        y = np.concatenate([block[2] for block in blocks], axis=1)
        labels = np.concatenate([np.full(len(block[1]), g) for g, block in enumerate(blocks)])
        weights = None
        if opt.balance:  # every benchmark counts the same, whatever its size
            sizes = np.bincount(labels)
            weights = (len(labels) / (len(blocks) * sizes))[labels]

        allowed: BoolArray | None = None
        if opt.screen is not None and opt.screen < x.shape[1]:
            xc = x - x.mean(axis=0)
            yc = y - y.mean(axis=1, keepdims=True)
            spread = np.sqrt((xc**2).sum(axis=0))[None, :] * np.sqrt((yc**2).sum(axis=1))[:, None]
            with np.errstate(invalid="ignore", divide="ignore"):
                association = np.nan_to_num(np.abs(yc @ xc) / spread)
            top = np.argsort(-association, axis=1, kind="stable")[:, : opt.screen]
            allowed = np.zeros(association.shape, dtype=bool)
            np.put_along_axis(allowed, top, True, axis=1)

        if len(blocks) >= 2:
            groups, validated_by = labels, "benchmarks"
        else:
            groups, validated_by = (
                rng.permutation(len(labels)) % min(opt.folds, len(labels)),
                "items",
            )
        loose = 1e-5  # the path and the resamples need the pattern of zeros, not many digits
        alpha, losses = choose_alpha(
            x,
            y,
            opt.alphas,
            groups,
            1.0,
            weights=weights,
            allowed=allowed,
            max_iter=opt.max_iter,
            tol=loose,
        )
        grid = np.asarray(sorted(opt.alphas))
        loss = losses[np.arange(len(y)), np.searchsorted(grid, alpha)]

        counts = np.zeros((len(y), x.shape[1]))
        for _ in range(opt.resamples):
            half = np.zeros(len(labels), dtype=bool)
            for g in range(len(blocks)):
                members = np.flatnonzero(labels == g)
                half[rng.choice(members, size=max(1, len(members) // 2), replace=False)] = True
            fit = fit_logistic(
                x[half],
                y[:, half],
                alpha,
                1.0,
                weights=None if weights is None else weights[half],
                allowed=allowed,
                max_iter=opt.max_iter,
                tol=loose,
            )
            counts += fit.coefficients != 0
        frequency = counts / opt.resamples
        kept = frequency >= opt.threshold
        final = fit_logistic(x, y, opt.refit_alpha, 0.0, weights=weights, allowed=kept)
        return Selected(
            sources=tuple(self.suite.systems[i] for i in self.rows),
            kept=kept,
            frequency=frequency,
            alpha=alpha,
            loss=loss,
            validated_by=validated_by,
            rows={block[0]: len(block[1]) for block in blocks},
            fit=final,
        )

    def predict(
        self, positions: npt.ArrayLike, scores: npt.ArrayLike, known: Known | None = None
    ) -> FloatArray:
        return self.select(positions, scores, known).fit.predict(self._features(self.task))


@dataclass(frozen=True)
class SelectedSources:
    """Predict a system from the history systems that predicted it on other benchmarks.

    fit_on       "other_benchmarks": the model is fitted on the system's results elsewhere
                 (`known`), and this benchmark's own scores are not used, so the predictions
                 are fixed before any of its items is run. "both": the observed items of this
                 benchmark are added as one more benchmark
    sources      how many history systems are candidates, drawn with `seed`; None uses all
    focus        draw the candidates mostly from one part of the history's ranking (`Focus`)
    screen       for each system, keep only this many candidates, those most correlated with
                 it on its known items; None keeps all
    alphas       the lasso strengths tried
    resamples    random halves of the items on which the lasso is refitted
    threshold    a history system is kept if selected in at least this share of the resamples
    refit_alpha  ridge strength of the final fit on the kept systems
    balance      every known benchmark counts the same, whatever its number of items
    max_items    use at most this many known items per benchmark, drawn with `seed`; None uses all
    folds        folds over items, used only when a single benchmark is known
    max_iter     iteration limit of each lasso fit
    """

    fit_on: Literal["other_benchmarks", "both"] = "other_benchmarks"
    sources: int | None = 200
    focus: Focus | Mapping[str, Any] | None = None
    screen: int | None = None
    alphas: tuple[float, ...] = (3.0, 10.0, 30.0, 100.0)
    resamples: int = 10
    threshold: float = 0.6
    refit_alpha: float = 1.0
    balance: bool = True
    max_items: int | None = 500
    folds: int = 5
    max_iter: int = 400
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "focus", Focus.of(self.focus))
        object.__setattr__(self, "alphas", tuple(float(a) for a in self.alphas))
        if self.fit_on not in ("other_benchmarks", "both"):
            raise ValueError(f"fit_on must be 'other_benchmarks' or 'both', got '{self.fit_on}'")
        if not self.alphas or min(self.alphas) <= 0 or self.refit_alpha <= 0:
            raise ValueError("alphas and refit_alpha must be positive")
        if self.resamples < 1 or not 0 < self.threshold <= 1:
            raise ValueError("resamples must be at least 1 and threshold must lie in (0, 1]")
        for name in ("sources", "screen", "max_items"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.folds < 2 or self.max_iter < 1:
            raise ValueError("folds must be at least 2 and max_iter at least 1")

    def fit(self, frame: ItemFrame, *, history: ScoreMatrix | None) -> _FittedSelectedSources:
        past = need_history(history, frame, "SelectedSources")
        link = suite_of(past)
        if link is None:
            raise ValueError(
                "SelectedSources learns across benchmarks: its history must be a task of a Suite"
            )
        suite, task = link
        if not all(matrix.complete for matrix in suite.tasks.values()):
            raise ValueError("SelectedSources needs history systems with a score on every item")
        focus = self.focus
        assert focus is None or isinstance(focus, Focus)
        overall = np.mean(list(suite.truth().values()), axis=0)  # rank by the mean over benchmarks
        rows = draw_systems(
            past, self.sources, np.random.default_rng(self.seed), focus=focus, scores=overall
        )
        return _FittedSelectedSources(suite, task, rows, self)
