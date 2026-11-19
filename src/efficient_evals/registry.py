"""Build methods from plain dicts (as loaded from YAML), by the names selectors register under.

method:
  name: my-fixed-subset
  selectors:
    - {kind: ids, ids: ["12", "40", "41"]}
  estimator: {kind: mean}

A method that uses predictions names a predictor too, and may divide its budget between a
seed and a random sample of the rest:

method:
  name: bestrand-plus-random
  selectors:
    - {kind: bestrand, share: 0.6}
    - {kind: srs, share: 0.4}
  predictor: {kind: irt}
  estimator: {kind: prediction_powered, predictor_fit: seed}
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from typing import Any

from efficient_evals.estimate.base import Estimator
from efficient_evals.estimate.irt import GPIRT, PIRT
from efficient_evals.estimate.mean import Mean
from efficient_evals.estimate.powered import PlugIn, PredictionPowered
from efficient_evals.estimate.srs import SRSMean
from efficient_evals.estimate.weighted import WeightedMean
from efficient_evals.method import Method
from efficient_evals.predict import (
    DifficultyCurve,
    FactorModel,
    IRTPredictor,
    ItemMean,
    LogisticScoreVectorRegression,
    ScoreVectorRegression,
    SelectedSources,
)
from efficient_evals.predict.base import Predictor
from efficient_evals.select.anchors import AnchorPointsOriginal, AnchorPointsScoreVector
from efficient_evals.select.base import Selector
from efficient_evals.select.bestrand import BestRand
from efficient_evals.select.fixed import Custom, FixedIds
from efficient_evals.select.irt_anchors import IRTAnchors
from efficient_evals.select.srs import SRS

SELECTORS: dict[str, Callable[..., Selector]] = {}
ESTIMATORS: dict[str, Callable[..., Estimator]] = {}
PREDICTORS: dict[str, Callable[..., Predictor]] = {}
# estimator kinds that take the method's predictor
USES_PREDICTOR: set[str] = set()


def register_selector(kind: str, factory: Callable[..., Selector]) -> None:
    if kind in SELECTORS:
        raise ValueError(f"selector kind '{kind}' is already registered")
    SELECTORS[kind] = factory


def register_estimator(
    kind: str, factory: Callable[..., Estimator], *, uses_predictor: bool = False
) -> None:
    """`uses_predictor`: the factory takes the method's predictor as `predictor=`."""
    if kind in ESTIMATORS:
        raise ValueError(f"estimator kind '{kind}' is already registered")
    ESTIMATORS[kind] = factory
    if uses_predictor:
        USES_PREDICTOR.add(kind)


def register_predictor(kind: str, factory: Callable[..., Predictor]) -> None:
    if kind in PREDICTORS:
        raise ValueError(f"predictor kind '{kind}' is already registered")
    PREDICTORS[kind] = factory


def build_predictor(config: Mapping[str, Any]) -> Predictor:
    """A predictor from a dict such as `{kind: factor_model, rank: 16}`."""
    predictor: Predictor = _build(PREDICTORS, config, "predictor")
    return predictor


def _custom(function: str, design: str = "custom", needs_history: bool = False) -> Custom:
    """`function` is an import string, "package.module:function"."""
    module, _, name = function.partition(":")
    if not name:
        raise ValueError("a custom selector needs function: 'package.module:function'")
    return Custom(getattr(importlib.import_module(module), name), design, needs_history)


def _build(table: Mapping[str, Callable[..., Any]], spec: Mapping[str, Any], what: str) -> Any:
    args = dict(spec)
    kind = args.pop("kind", None)
    if kind not in table:
        raise ValueError(f"unknown {what} kind {kind!r}; known: {sorted(table)}")
    return table[kind](**args)


def _powered(expect: str | None = None, **defaults: Any) -> Callable[..., Estimator]:
    """A factory for `PredictionPowered`; `lambda` in a config is its `lam`."""

    def factory(**args: Any) -> Estimator:
        if "lambda" in args:
            args["lam"] = args.pop("lambda")
        return PredictionPowered(**{**defaults, **args}, expect=expect)  # type: ignore[arg-type]

    return factory


def build_method(config: Mapping[str, Any]) -> Method:
    """A `Method` from a dict with `name`, `selectors` (a list), `estimator` and `predictor`.

    Each selector may carry `share`, its part of the budget when there are several selectors;
    then all of them must, and the shares must sum to 1. Or some selectors carry `n`, a size
    of their own whatever the budget, and the one selector without it takes the budget.
    `predictor` is for estimators that use one (see `USES_PREDICTOR`).
    """
    unknown = set(config) - {"name", "selectors", "estimator", "predictor"}
    if unknown:
        raise ValueError(f"unknown keys in method config: {sorted(unknown)}")
    specs = [dict(spec) for spec in config["selectors"]]
    shares = [spec.pop("share", None) for spec in specs]
    if any(share is not None for share in shares) and any(share is None for share in shares):
        raise ValueError("give every selector a share of the budget, or none of them")
    # `n` on a selector is a size of its own, whatever the budget (an extra sample of 50, say)
    fixed = [spec.pop("n", None) for spec in specs]
    selectors = tuple(_build(SELECTORS, spec, "selector") for spec in specs)

    estimator_spec = dict(config.get("estimator", {"kind": "mean"}))
    kind = estimator_spec.get("kind")
    predictor_spec = config.get("predictor")
    if kind in USES_PREDICTOR:
        if predictor_spec is None:
            raise ValueError(
                f"estimator '{kind}' needs a predictor: add `predictor: {{kind: ...}}`"
            )
        estimator_spec["predictor"] = build_predictor(predictor_spec)
    elif predictor_spec is not None:
        raise ValueError(
            f"estimator '{kind}' does not use a predictor; estimators that do: "
            f"{sorted(USES_PREDICTOR)}"
        )
    estimator = _build(ESTIMATORS, estimator_spec, "estimator")
    return Method(
        str(config["name"]),
        selectors,
        estimator,
        None if shares[0] is None else tuple(float(share) for share in shares),
        None
        if all(size is None for size in fixed)
        else tuple(None if size is None else int(size) for size in fixed),
    )


register_selector("ids", FixedIds)
register_selector("custom", _custom)
register_selector("srs", SRS)
register_selector("bestrand", BestRand)
register_selector("anchor_points_original", AnchorPointsOriginal)
register_selector("anchor_points_score_vector", AnchorPointsScoreVector)
register_selector("anchor_points_irt", IRTAnchors)
register_estimator("mean", Mean)
register_estimator("srs_mean", SRSMean)
register_estimator("weighted_mean", WeightedMean)
register_estimator("p_irt", PIRT)
register_estimator("gp_irt", GPIRT)
# one estimator that works out from the selection and the predictor which one it is ...
register_estimator("prediction_powered", _powered(), uses_predictor=True)
register_estimator("ppi", _powered(), uses_predictor=True)
register_estimator("ppi_plus_plus", _powered(lam="estimate"), uses_predictor=True)
# ... and its outcomes by name: the setup must then be that estimator, or it is an error
for _cell in ("difference", "classic_ppi", "greg", "cross_fitted_difference", "cross_ppi"):
    register_estimator(_cell, _powered(_cell), uses_predictor=True)
register_estimator("plug_in", PlugIn, uses_predictor=True)
register_predictor("item_mean", ItemMean)
register_predictor("irt", IRTPredictor)
register_predictor("score_vector_regression", ScoreVectorRegression)
register_predictor("factor_model", FactorModel)
register_predictor("difficulty_curve", DifficultyCurve)
register_predictor("logistic_score_vector_regression", LogisticScoreVectorRegression)
register_predictor("selected_sources", SelectedSources)
