"""Build methods from plain dicts (as loaded from YAML), by the names selectors register under.

method:
  name: my-fixed-subset
  selectors:
    - {kind: ids, ids: ["12", "40", "41"]}
  estimator: {kind: mean}
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from typing import Any

from efficient_evals.estimate.base import Estimator
from efficient_evals.estimate.irt import GPIRT, PIRT
from efficient_evals.estimate.mean import Mean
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


def register_selector(kind: str, factory: Callable[..., Selector]) -> None:
    if kind in SELECTORS:
        raise ValueError(f"selector kind '{kind}' is already registered")
    SELECTORS[kind] = factory


def register_estimator(kind: str, factory: Callable[..., Estimator]) -> None:
    if kind in ESTIMATORS:
        raise ValueError(f"estimator kind '{kind}' is already registered")
    ESTIMATORS[kind] = factory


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


def build_method(config: Mapping[str, Any]) -> Method:
    """A `Method` from a dict with `name`, `selectors` (a list) and `estimator`."""
    unknown = set(config) - {"name", "selectors", "estimator"}
    if unknown:
        raise ValueError(f"unknown keys in method config: {sorted(unknown)}")
    selectors = tuple(_build(SELECTORS, s, "selector") for s in config["selectors"])
    estimator = _build(ESTIMATORS, config.get("estimator", {"kind": "mean"}), "estimator")
    return Method(str(config["name"]), selectors, estimator)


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
register_predictor("item_mean", ItemMean)
register_predictor("irt", IRTPredictor)
register_predictor("score_vector_regression", ScoreVectorRegression)
register_predictor("factor_model", FactorModel)
register_predictor("difficulty_curve", DifficultyCurve)
register_predictor("logistic_score_vector_regression", LogisticScoreVectorRegression)
register_predictor("selected_sources", SelectedSources)
