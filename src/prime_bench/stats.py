from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .interfaces import Estimator
from .types import EstimationResult, Observation


class MeanEstimator(Estimator):
    """Simple estimator for a benchmark metric mean with normal-approximation CI."""

    def estimate(
        self,
        observations: Sequence[Observation],
        *,
        metric_min: float | None = None,
        metric_max: float | None = None,
    ) -> EstimationResult:
        if not observations:
            raise ValueError("observations cannot be empty")

        values = np.asarray([obs.value for obs in observations], dtype=float)
        point_estimate = float(np.mean(values))
        if values.size > 1:
            standard_error = float(np.std(values, ddof=1) / np.sqrt(values.size))
        else:
            standard_error = 0.0

        z_value = 1.96
        ci_lo = point_estimate - z_value * standard_error
        ci_hi = point_estimate + z_value * standard_error

        if metric_min is not None:
            ci_lo = max(ci_lo, metric_min)
        if metric_max is not None:
            ci_hi = min(ci_hi, metric_max)

        return EstimationResult(
            benchmark_name=observations[0].benchmark_name,
            metric_name=observations[0].metric_name,
            point_estimate=point_estimate,
            confidence_interval=(float(ci_lo), float(ci_hi)),
            standard_error=standard_error,
            sample_size=int(len(observations)),
            metric_min=metric_min,
            metric_max=metric_max,
        )


__all__ = ["MeanEstimator"]
