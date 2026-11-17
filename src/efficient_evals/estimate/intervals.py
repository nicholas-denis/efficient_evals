"""Confidence bounds for a proportion estimated from a simple random sample.

All functions are vectorised over `x`, the number of successes seen in a sample of size `n`.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import numpy.typing as npt
from scipy import stats

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

TIE_TOLERANCE = 1e-9  # relative slack when comparing a tail probability with alpha/2


@lru_cache(maxsize=256)
def hypergeometric_bounds(pool: int, n: int, level: float = 0.95) -> tuple[IntArray, IntArray]:
    """Exact bounds on the number of successes K in a finite pool, for every possible x.

    A sample of n is drawn without replacement from `pool` items, K of which are successes.
    Returns (lower, upper), each of length n + 1 and indexed by the observed count x:

        lower[x]  the smallest K for which seeing x or more successes has probability > alpha/2
        upper[x]  the largest K for which seeing x or fewer successes has probability > alpha/2

    The interval [lower[x], upper[x]] contains the true K with probability at least `level`,
    whatever K is. A probability that equals alpha/2 up to rounding counts as exceeding it, which
    keeps the bounds stable and can only widen the interval. Results are cached, because they
    depend only on (pool, n, level).
    """
    if not 1 <= n <= pool:
        raise ValueError(f"need 1 <= n <= pool, got n={n}, pool={pool}")
    if not 0 < level < 1:
        raise ValueError("level must lie strictly between 0 and 1")
    threshold = (1 - level) / 2 * (1 - TIE_TOLERANCE)
    x = np.arange(n + 1, dtype=np.int64)
    least, most = x, pool - n + x  # K cannot be below x or above pool - (n - x)

    # lower: P(X >= x | K) grows with K; find the smallest K where it exceeds alpha/2
    lo, hi = least.copy(), most.copy()
    while np.any(lo < hi):
        mid = (lo + hi) // 2
        ok = stats.hypergeom.sf(x - 1, pool, mid, n) > threshold
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid + 1)
    lower = lo

    # upper: P(X <= x | K) shrinks with K; find the largest K where it exceeds alpha/2
    lo, hi = least.copy(), most.copy()
    while np.any(lo < hi):
        mid = (lo + hi + 1) // 2
        ok = stats.hypergeom.cdf(x, pool, mid, n) > threshold
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid - 1)
    upper = lo

    lower.setflags(write=False)
    upper.setflags(write=False)
    return lower, upper


def clopper_pearson(x: npt.ArrayLike, n: int, level: float = 0.95) -> tuple[FloatArray, FloatArray]:
    """Exact binomial bounds on a proportion: the limit of the hypergeometric bounds for a huge pool."""
    count = np.asarray(x, dtype=np.float64)
    alpha = 1 - level
    with np.errstate(invalid="ignore"):
        lower = np.where(count > 0, stats.beta.ppf(alpha / 2, count, n - count + 1), 0.0)
        upper = np.where(count < n, stats.beta.ppf(1 - alpha / 2, count + 1, n - count), 1.0)
    return np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)


def wilson(
    x: npt.ArrayLike, n: int, level: float = 0.95, *, pool: int | None = None
) -> tuple[FloatArray, FloatArray]:
    """Wilson score bounds on a proportion.

    With `pool` given, the sample is treated as drawn without replacement from that many items:
    the variance p(1-p)/n is multiplied by (pool - n) / (pool - 1), which is the same as using
    an effective sample size n (pool - 1) / (pool - n). A sample of the whole pool gives a
    zero-width interval.
    """
    count = np.asarray(x, dtype=np.float64)
    p = count / n
    if pool is not None and n >= pool:
        return p.copy(), p.copy()
    n_eff = n if pool is None else n * (pool - 1) / (pool - n)
    z = float(stats.norm.ppf(0.5 + level / 2))
    centre = (p + z * z / (2 * n_eff)) / (1 + z * z / n_eff)
    half = z / (1 + z * z / n_eff) * np.sqrt(p * (1 - p) / n_eff + z * z / (4 * n_eff * n_eff))
    lower = np.where(count == 0, 0.0, np.clip(centre - half, 0.0, 1.0))
    upper = np.where(count == n, 1.0, np.clip(centre + half, 0.0, 1.0))
    return np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
