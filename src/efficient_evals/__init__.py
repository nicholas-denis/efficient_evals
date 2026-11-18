"""Efficient benchmark evaluation through subsetting and statistical inference."""

from .method import Method, Plan
from .registry import build_method, build_predictor
from .suite import SuitePlan, plan_suite

__all__ = ["Method", "Plan", "SuitePlan", "build_method", "build_predictor", "plan_suite"]
