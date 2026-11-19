"""The IRT-based estimators of tinyBenchmarks: p-IRT and gp-IRT.

Maia Polo et al. (ICML 2024), following `acc.py` and `experiments.py` in
github.com/felipemaiapolo/efficbench. For a new system evaluated on n of the N items:

    theta      its ability, fitted by maximum likelihood to its answers on the n items
    p-IRT      (n / N) * mean of its n scores
               + (1 - n / N) * mean over the N - n unseen items of the model's predicted chance
    gp-IRT     lam * (weighted mean of its n scores) + (1 - lam) * p-IRT
    lam        b^2 / (v / (4 n) + b^2)       (v / n in place of v / (4 n) for a random sample)
                 b   the model's prediction error on held-out systems, from validation
                 v   mean, over training systems, of the variance of a system's scores

The weighted mean in gp-IRT uses the anchors' weights (a plain mean when the selection has
none). Both are point estimates. The IRT model comes from the selection when the selector
fitted one (`IRTAnchors`), and is otherwise fitted from the history with the `irt` settings.

Which answers theta is fitted to is the estimator's `ability` option:

    ability: task    the system's answers on this task's n items (the default)
    ability: suite   its answers on the chosen items of every task of a suite. This needs a
                     model fitted over the suite (irt: {scope: suite}) and a suite plan, which
                     supplies the shared theta. The estimate is still one per task.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
import numpy.typing as npt
from scipy import stats

from efficient_evals.data.frame import ItemFrame
from efficient_evals.models.irt import IRTModel, IRTSettings, irt_for, positions_in
from efficient_evals.select.base import Selection

from .base import FloatArray, Result, Results, check_score_matrix, check_scores

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix

Kind = Literal["p_irt", "gp_irt"]
Ability = Literal["task", "suite"]


@dataclass(frozen=True)
class FittedIRT:
    selection: Selection
    model: IRTModel
    kind: Kind
    seen: npt.NDArray[np.intp]  # positions of the chosen items in the model
    unseen: npt.NDArray[np.intp]
    weights: FloatArray  # of the chosen items; equal when the selection has none
    blend: float  # gp-IRT's weight on the weighted mean (unused by p-IRT)
    assume_srs: bool
    interval: Literal["t", "z"]
    fpc: bool
    ability: Ability = "task"

    def responses(self, scores: npt.ArrayLike) -> FloatArray:
        """The right/wrong answers the ability is fitted to: graded scores cut at the threshold."""
        values = check_score_matrix(scores, self.selection)
        threshold = self.model.info.get("threshold")
        return values if threshold is None else (values > threshold).astype(np.float64)

    def estimate_many(
        self,
        scores: npt.ArrayLike,
        *,
        level: float = 0.95,
        method: str = "",
        thetas: npt.ArrayLike | None = None,
    ) -> Results:
        """Estimates for several systems. `thetas` [system, dims] are abilities fitted elsewhere
        (by a suite plan, across tasks); without them each system's ability is fitted here."""
        sel = self.selection
        values = check_score_matrix(scores, sel)
        n, big_n = sel.n, sel.N
        if thetas is None:
            if self.ability == "suite":
                raise ValueError(
                    "this estimator fits one ability across the tasks of a suite "
                    "(ability: suite); estimate through a suite plan (plan_suite)"
                )
            thetas = self.model.abilities(self.responses(values), self.seen)
        else:
            thetas = np.asarray(thetas, dtype=np.float64)
            if thetas.shape != (len(values), self.model.dims):
                raise ValueError("thetas must be [system, dims], one row per row of scores")
        share = n / big_n
        predicted = self.model.mean_probability(thetas, self.unseen) if len(self.unseen) else 0.0
        p_irt = share * values.mean(axis=1) + (1 - share) * predicted
        weighted = values @ self.weights
        estimate = (
            p_irt if self.kind == "p_irt" else self.blend * weighted + (1 - self.blend) * p_irt
        )
        details: dict[str, Any] = {
            "design": sel.parts[0].design,
            "dims": self.model.dims,
            "assumed_srs": self.assume_srs,
            "ability": self.ability,
        }
        if self.kind == "gp_irt":
            details["blend"] = self.blend
        name = method or self.kind
        if not self.assume_srs:
            return Results(estimate=estimate, n=n, N=big_n, method=name, details=details)
        # forced interval: the method's estimate, with the standard error the chosen items
        # would have as a (weighted) random sample; see WeightedMean
        w = self.weights
        spread = (((values - weighted[:, None]) ** 2) @ w) * n / (n - 1)
        se = np.sqrt((1 - (share if self.fpc else 0.0)) * spread * (w**2).sum())
        if self.interval == "t":
            quantile = float(stats.t.ppf(0.5 + level / 2, n - 1))
        else:
            quantile = float(stats.norm.ppf(0.5 + level / 2))
        return Results(
            estimate=estimate,
            n=n,
            N=big_n,
            method=name,
            lower=np.clip(estimate - quantile * se, 0.0, 1.0),
            upper=np.clip(estimate + quantile * se, 0.0, 1.0),
            interval_kind="assumed",
            level=level,
            se=se,
            details={**details, "interval": self.interval, "fpc": self.fpc},
        )

    def estimate(self, y: FloatArray, *, level: float = 0.95, method: str = "") -> Result:
        values = check_scores(y, self.selection)
        return self.estimate_many(values[None, :], level=level, method=method).result(0)


@dataclass(frozen=True)
class PIRT:
    """p-IRT: the system's scores on the chosen items, plus the model's prediction for the rest.

    irt         how to fit the IRT model when the selection does not bring one (see
                `IRTSettings`); a mapping in a config
    assume_srs  attach an interval anyway, labelled `interval_kind = "assumed"`: the estimate
                plus or minus a quantile times the standard error the chosen items would have
                as a random sample (weighted, if the selection has weights). It ignores both
                the accuracy the model adds and the bias it can bring. It exists so that replay
                can measure how it behaves.
    interval    "t" or "z"; used only with `assume_srs`
    fpc         apply the finite-population correction to that standard error
    ability     "task": theta from the system's answers on this task's chosen items.
                "suite": one theta from its answers on every task of a suite (see the module
                docstring); the estimate remains one per task
    """

    irt: IRTSettings | Mapping[str, Any] | None = field(default_factory=IRTSettings)
    assume_srs: bool = False
    interval: Literal["t", "z"] = "t"
    fpc: bool = True
    ability: Ability = "task"
    kind: Kind = field(default="p_irt", init=False)
    uses_history: ClassVar[bool] = True  # it fits an IRT model when the selection brings none

    def __post_init__(self) -> None:
        object.__setattr__(self, "irt", IRTSettings.of(self.irt))
        if self.interval not in ("t", "z"):
            raise ValueError(f"unknown interval '{self.interval}'; this estimator takes 't' or 'z'")
        if self.ability not in ("task", "suite"):
            raise ValueError(f"ability must be 'task' or 'suite', got '{self.ability}'")

    def supports(self, selection: Selection) -> bool:
        return len(selection.parts) == 1

    def fit(
        self, selection: Selection, frame: ItemFrame, *, history: ScoreMatrix | None
    ) -> FittedIRT:
        part = selection.parts[0]
        model = part.meta.get("irt")
        if model is None:
            if history is None:
                raise ValueError(
                    f"{type(self).__name__} needs the results of past systems (history)"
                )
            model = irt_for(history, self.irt)
        if model.item_ids != frame.item_ids:
            raise ValueError("the IRT model was fitted on a different item frame")
        if self.ability == "suite" and "suite" not in model.info:
            raise ValueError(
                "ability: suite needs an IRT model fitted over a suite of tasks "
                "(irt: {scope: suite})"
            )
        if self.assume_srs and selection.n < 2:
            raise ValueError("an interval needs at least 2 items")
        seen = positions_in(model, selection.item_ids)
        unseen = np.setdiff1d(np.arange(frame.N), seen)
        given = part.meta.get("weights")
        weights = (
            np.full(selection.n, 1.0 / selection.n)
            if given is None
            else np.asarray(given, dtype=np.float64)
        )
        return FittedIRT(
            selection,
            model,
            self.kind,
            seen,
            unseen,
            weights,
            self._blend(model, selection.n, given is not None),
            self.assume_srs,
            self.interval,
            self.fpc,
            self.ability,
        )

    def _blend(self, model: IRTModel, n: int, anchored: bool) -> float:
        return 0.0


@dataclass(frozen=True)
class GPIRT(PIRT):
    """gp-IRT: a blend of the weighted mean of the chosen items and p-IRT.

    The weight on the weighted mean is b^2 / (v / (4 n) + b^2) for anchor selections and
    b^2 / (v / n + b^2) for selections without weights, with b and v taken from the fitted
    model (see the module docstring). Options as for `PIRT`.
    """

    kind: Kind = field(default="gp_irt", init=False)

    def _blend(self, model: IRTModel, n: int, anchored: bool) -> float:
        try:
            b, v = float(model.info["validation_error"]), float(model.info["score_variance"])
        except KeyError as missing:
            raise ValueError(
                "gp-IRT needs the model's validation error and score variance; fit it with fit_irt"
            ) from missing
        noise = v / (4 * n) if anchored else v / n
        return b * b / (noise + b * b)
