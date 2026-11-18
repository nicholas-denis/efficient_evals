from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import norm, t as t_distribution, spearmanr

from .interfaces import Estimator
from .types import EstimationResult, Observation


def _critical(confidence_level: float, df: int | None = None) -> float:
    if confidence_level <= 0.0 or confidence_level >= 1.0:
        raise ValueError("confidence_level must be in (0, 1)")
    alpha = 1.0 - confidence_level
    if df is not None and df > 0:
        return float(t_distribution.ppf(1.0 - alpha / 2.0, df))
    return float(norm.ppf(1.0 - alpha / 2.0))


class MeanEstimator(Estimator):
    """Simple SRS estimator with finite-population correction when population size is supplied."""

    def __init__(self, confidence_level: float = 0.95, use_t: bool = True):
        self.confidence_level = confidence_level
        self.use_t = use_t

    def estimate(self, observations: Sequence[Observation], *, metric_min: float | None = None,
                 metric_max: float | None = None, population_size: int | None = None,
                 confidence_level: float | None = None) -> EstimationResult:
        if not observations:
            raise ValueError("observations cannot be empty")
        values = np.asarray([obs.value for obs in observations], dtype=float)
        point = float(np.mean(values))
        n = len(values)
        sample_variance = float(np.var(values, ddof=1)) if n > 1 else 0.0
        if population_size is None:
            se = float(np.sqrt(sample_variance / n)) if n > 1 else 0.0
        else:
            if population_size < n:
                raise ValueError("population_size cannot be smaller than sample size")
            finite_correction = max(0.0, 1.0 - n / population_size)
            se = float(np.sqrt(finite_correction * sample_variance / n))

        level = self.confidence_level if confidence_level is None else confidence_level
        critical = _critical(level, n - 1 if self.use_t else None)
        lo = point - critical * se
        hi = point + critical * se
        if metric_min is not None:
            lo = max(lo, metric_min)
        if metric_max is not None:
            hi = min(hi, metric_max)
        return EstimationResult(observations[0].benchmark_name, observations[0].metric_name,
                                point, (float(lo), float(hi)), se, n, metric_min, metric_max)


class FinitePopulationMeanEstimator(MeanEstimator):
    """Explicit finite-population mean estimator: se²=(1-n/N)s²/n."""


class StratifiedMeanEstimator(Estimator):
    def __init__(self, confidence_level: float = 0.95, use_t: bool = True):
        self.confidence_level = confidence_level
        self.use_t = use_t

    def estimate(self, observations: Sequence[Observation], *, metric_min: float | None = None,
                 metric_max: float | None = None, population_size: int | None = None,
                 stratum_sizes: dict[str | int, int] | None = None,
                 confidence_level: float | None = None) -> EstimationResult:
        if not observations:
            raise ValueError("observations cannot be empty")
        if stratum_sizes is None:
            raise ValueError("stratum_sizes are required")

        N = int(sum(stratum_sizes.values())) if population_size is None else population_size
        if sum(stratum_sizes.values()) != N:
            raise ValueError("stratum_sizes must sum to population_size")

        point_parts = []
        variance_terms = []
        dfs = []
        by_stratum: dict[str | int, list[float]] = {}
        for obs in observations:
            stratum = obs.metadata.get("stratum")
            if stratum is None:
                raise ValueError("stratified observations require metadata['stratum']")
            by_stratum.setdefault(stratum, []).append(float(obs.value))

        for stratum, Nh in stratum_sizes.items():
            values = by_stratum.get(stratum, [])
            nh = len(values)
            if nh == 0:
                raise ValueError(f"stratum {stratum!r} has no observations")
            mean_h = float(np.mean(values))
            point_parts.append(Nh * mean_h)
            if nh > 1:
                sh2 = float(np.var(values, ddof=1))
                variance_terms.append((Nh / N) ** 2 * (1.0 - nh / Nh) * sh2 / nh)
                dfs.append(nh - 1)
            else:
                # One observation gives no unbiased within-stratum variance estimate.
                variance_terms.append(0.0)

        point = float(sum(point_parts) / N)
        se = float(np.sqrt(sum(variance_terms)))
        level = self.confidence_level if confidence_level is None else confidence_level
        df = int(max(sum(dfs), 1)) if self.use_t else None
        critical = _critical(level, df)
        lo, hi = point - critical * se, point + critical * se
        if metric_min is not None:
            lo = max(lo, metric_min)
        if metric_max is not None:
            hi = min(hi, metric_max)
        return EstimationResult(observations[0].benchmark_name, observations[0].metric_name,
                                point, (float(lo), float(hi)), se, len(observations), metric_min, metric_max)


class SequentialStoppingEstimator(Estimator):
    """Anytime-valid Hoeffding confidence sequence for bounded outcomes, also valid under data-dependent stopping."""

    def __init__(self, confidence_level: float = 0.95, min_samples: int = 1,
                 boundary: str = "hoeffding"):
        if min_samples < 1:
            raise ValueError("min_samples must be positive")
        if confidence_level <= 0.0 or confidence_level >= 1.0:
            raise ValueError("confidence_level must be in (0, 1)")
        self.confidence_level = confidence_level
        self.min_samples = min_samples
        self.boundary = boundary

    def _radius(self, n: int, metric_min: float, metric_max: float) -> float:
        alpha = 1.0 - self.confidence_level
        range_width = metric_max - metric_min
        # Spend alpha across every possible stopping size n using
        # alpha_n = alpha / [n(n+1)].  A stopping-time union bound then gives
        # P(exists n: |mean_n-mu| > radius_n) <= alpha.
        alpha_n = alpha / (n * (n + 1.0))
        return range_width * float(np.sqrt(np.log(2.0 / alpha_n) / (2.0 * n)))

    def estimate(self, observations: Sequence[Observation], *, metric_min: float | None = None,
                 metric_max: float | None = None, population_size: int | None = None,
                 confidence_level: float | None = None) -> EstimationResult:
        if not observations:
            raise ValueError("observations cannot be empty")
        lo_bound = 0.0 if metric_min is None else metric_min
        hi_bound = 1.0 if metric_max is None else metric_max
        values = np.asarray([obs.value for obs in observations], dtype=float)
        point = float(np.mean(values))
        level = self.confidence_level if confidence_level is None else confidence_level
        if level != self.confidence_level:
            old = self.confidence_level
            self.confidence_level = level
            radius = self._radius(len(values), lo_bound, hi_bound)
            self.confidence_level = old
        else:
            radius = self._radius(len(values), lo_bound, hi_bound)
        se = radius
        lo = max(point - radius, lo_bound)
        hi = min(point + radius, hi_bound)
        return EstimationResult(observations[0].benchmark_name, observations[0].metric_name,
                                point, (float(lo), float(hi)), se, len(values), lo_bound, hi_bound)

    def should_stop(self, observations: Sequence[Observation], target_margin: float,
                    *, metric_min: float | None = None, metric_max: float | None = None) -> bool:
        if len(observations) < self.min_samples:
            return False
        result = self.estimate(observations, metric_min=metric_min, metric_max=metric_max)
        margin = (result.confidence_interval[1] - result.confidence_interval[0]) / 2.0
        return margin <= target_margin


class SpearmanCorrelationEstimator(Estimator):
    """Fixed-budget Fisher-z interval for Spearman correlation.

    Assumptions: sampled complete pairs are independent and identically distributed,
    n >= 4, and the pair population is sufficiently continuous with finite variance.
    This is an asymptotic interval for the large-sample correlation; it is not a
    finite-population correction or an exact guarantee for tied/ranking-heavy STS data.
    """

    def __init__(self, confidence_level: float = 0.95):
        if confidence_level <= 0.0 or confidence_level >= 1.0:
            raise ValueError("confidence_level must be in (0, 1)")
        self.confidence_level = confidence_level

    def estimate(self, observations: Sequence[Observation], *, metric_min: float | None = -1.0,
                 metric_max: float | None = 1.0, population_size: int | None = None,
                 confidence_level: float | None = None) -> EstimationResult:
        if len(observations) < 4:
            raise ValueError("Spearman Fisher-z estimator requires at least 4 pairs")
        labels = np.asarray([obs.metadata["label"] for obs in observations], dtype=float)
        predictions = np.asarray([obs.metadata["prediction"] for obs in observations], dtype=float)
        rho = float(spearmanr(labels, predictions).correlation)
        if not np.isfinite(rho):
            rho = 0.0
        rho = float(np.clip(rho, -0.999999, 0.999999))

        level = self.confidence_level if confidence_level is None else confidence_level
        z = float(np.arctanh(rho))
        se_z = 1.0 / np.sqrt(max(len(observations) - 3, 1))
        critical = _critical(level)
        lo = float(np.tanh(z - critical * se_z))
        hi = float(np.tanh(z + critical * se_z))
        if metric_min is not None:
            lo = max(lo, metric_min)
        if metric_max is not None:
            hi = min(hi, metric_max)
        return EstimationResult(observations[0].benchmark_name, "cosine_spearman",
                                rho, (lo, hi), float(se_z), len(observations),
                                metric_min, metric_max)


FinitePopulationEstimator = FinitePopulationMeanEstimator
StratifiedEstimator = StratifiedMeanEstimator
SequentialStoppingMethod = SequentialStoppingEstimator

__all__ = ["MeanEstimator", "FinitePopulationMeanEstimator", "FinitePopulationEstimator",
           "StratifiedMeanEstimator", "StratifiedEstimator", "SequentialStoppingEstimator",
           "SequentialStoppingMethod", "SpearmanCorrelationEstimator"]
