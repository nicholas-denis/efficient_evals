"""Efficient benchmark evaluation through subsetting and statistical inference."""

from .method import Method, Plan
from .registry import build_method

__all__ = ["Method", "Plan", "build_method"]
