"""Efficient benchmark evaluation through subsetting and statistical inference."""

from .method import Method, Plan
from .registry import build_method
from .suite import SuitePlan, plan_suite

__all__ = ["Method", "Plan", "SuitePlan", "build_method", "plan_suite"]
