"""Estimators that combine scores on a few items with predictions for every item.

The target is one system's mean score over all N items of a benchmark. A predictor
(`efficient_evals.predict`) supplies a prediction f_i for every item; the system's scores y_i
are known on the chosen items only. Which estimator that makes depends on two things, and the
user does not have to name it: `PredictionPowered` works it out from the selection and the
predictor, and records its choice in `Results.details["resolved"]`.

                                        a random part is present      a seed only
    predictions do not depend on the
    answers being corrected             difference                    classic_ppi
    the predictor is fitted on the
    observed answers                    greg                          cross_ppi
    ... and cross-fitted                cross_fitted_difference       cross_ppi

Notation. C: the seed, c items taken with certainty. R: the other N - c items. s: a simple
random sample of r items from R. A: C and s together. e = y - f.

    difference   ( sum_C y + (N - c) * (mean_R f + mean_s e) ) / N
                 variance ((N - c) / N)^2 * (1 - r / (N - c)) * var_s(e) / r
    with lambda  mean_R f + mean_s e  becomes  mean_s y + lambda * (mean_R f - mean_s f),
                 and e becomes y - lambda * f. lambda = 1 is the line above, 0 the plain mean
    greg         weighted least squares of y on (1, f) over A, weights 1 / inclusion
                 probability; the estimate is the mean of the fitted line over all N items,
                 which equals the calibrated weighted mean (1/N) sum_A w g y; variance from
                 the g-weighted residuals of the random part
    classic_ppi  mean_U f + mean_C e, variance (1 - c / N) * var_C(e) / c: the difference
                 estimator computed as if the seed were a simple random sample

The seed's scores enter every estimate exactly, so only the random part contributes variance.
With a random part the intervals are design-based: exactly for `difference` with a fixed
lambda, approximately for the others. With a seed only they are labelled "assumed": they are
right if the seed items are exchangeable with the rest, which nothing guarantees.

Full derivations and the reasons for each choice: docs/estimator_plan.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import numpy as np
import numpy.typing as npt
from scipy import stats

from efficient_evals.data.frame import ItemFrame
from efficient_evals.predict.base import FittedPredictor, Known, Predictor, imputed_score
from efficient_evals.select.base import Selection
from efficient_evals.select.srs import SRS_DESIGN

from .base import (
    Bounds,
    FloatArray,
    IntervalKind,
    Result,
    Results,
    check_score_matrix,
    check_scores,
    interval_names,
)

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix

Cell = Literal["difference", "classic_ppi", "greg", "cross_fitted_difference", "cross_ppi"]
PredictorFit = Literal["observed", "seed", "cross_fit"]
CELLS: tuple[Cell, ...] = (
    "difference",
    "classic_ppi",
    "greg",
    "cross_fitted_difference",
    "cross_ppi",
)
POWERED_INTERVALS = ("t", "z", "ppi_paper")
MEANING: dict[str, str] = {
    "difference": "a random part corrects predictions that do not depend on it",
    "classic_ppi": "a seed only, with a predictor that does not use the system's answers",
    "greg": "a random part, with the predictor fitted on all observed answers",
    "cross_fitted_difference": "a random part, with the predictor cross-fitted over it",
    "cross_ppi": "a seed only, with the predictor cross-fitted over it",
}
# Predictions whose variance over the answers being corrected is below this (a standard
# deviation of 0.0001 on scores in [0, 1]) are treated as constant: a slope on them would
# be a ratio of two rounding errors, and can be astronomically large.
FLAT = 1e-8
# GREG's variance is trustworthy when the predictor fits few numbers per system compared with
# the answers it is fitted on. Below this many observed answers per fitted number, a
# predictor fitted on the observed answers is cross-fitted unless the user says otherwise.
# In simulation, the factor model with 16 numbers per system gave 95% intervals covering 84%
# at 60 answers and 93% at 200; the difficulty curve (2 numbers) covered 94% at 60.
ANSWERS_PER_NUMBER = 20


def too_many_numbers(numbers_per_system: int, observed: int) -> bool:
    """Whether a predictor fits too many numbers per system for `observed` answers."""
    return numbers_per_system * ANSWERS_PER_NUMBER > observed


def resolve(
    *,
    has_seed: bool,
    has_random: bool,
    uses_answers: bool,
    many_parameters: bool = False,
    predictor_fit: PredictorFit | None = None,
) -> tuple[Cell, PredictorFit | None]:
    """Which estimator a setup is, and which answers the predictor is fitted on.

    has_seed         items taken with certainty are part of the selection
    has_random       a simple random sample of the remaining items is part of it
    uses_answers     the predictor uses the system's own answers on this benchmark
    many_parameters  it fits many numbers per system compared with the answers observed
                     (see `too_many_numbers`), so that its residuals on the items it was
                     fitted to are too small to trust
    predictor_fit    what the user asked for; None takes the default
    """
    if not has_seed and not has_random:
        raise ValueError("a selection needs a seed part, a random part, or both")
    if not uses_answers:  # nothing to fit to the system, so `predictor_fit` does not apply
        return ("difference" if has_random else "classic_ppi"), None
    mode: PredictorFit = predictor_fit or ("cross_fit" if many_parameters else "observed")
    if mode == "seed":
        if not (has_seed and has_random):
            raise ValueError(
                "predictor_fit: seed needs a seed part to fit the predictor on and a random "
                "part to correct it"
            )
        return "difference", "seed"
    if mode == "observed" and has_random:
        return "greg", "observed"
    # a seed only: fitting and correcting on the same answers is never done in-sample
    return ("cross_fitted_difference" if has_random else "cross_ppi"), "cross_fit"


def layout(selection: Selection) -> tuple[int, int] | None:
    """(seed items, randomly sampled items) of a selection, or None if it is neither shape.

    The shapes handled: take-all parts only (a seed); or take-all parts followed by one simple
    random sample of everything they left (possibly with no take-all part at all).
    """
    parts = selection.parts
    if all(part.kind == "take_all" for part in parts):
        return selection.n, 0
    *fixed, sample = parts
    c = sum(part.n for part in fixed)
    fits = (
        all(part.kind == "take_all" for part in fixed)
        and sample.kind == "probability"
        and sample.design == SRS_DESIGN
        and sample.pool_size == selection.N - c
        and bool(np.allclose(sample.pi, sample.n / sample.pool_size))
    )
    return (c, sample.n) if fits else None


# The history-side fit of a predictor does not depend on the selection, and a study asks for
# it once per replication. The last few are kept: enough for the tasks of a suite, each of
# which has a history of its own.
_FITS: list[tuple[Predictor, Any, FittedPredictor]] = []


def fitted_predictor(
    predictor: Predictor, frame: ItemFrame, history: ScoreMatrix | None
) -> FittedPredictor:
    """`predictor.fit(frame, history=history)`, reused when asked again for the same history."""
    for known, past, fitted in _FITS:
        if past is history and (known is predictor or known == predictor):
            return fitted
    fitted = predictor.fit(frame, history=history)
    _FITS.append((predictor, history, fitted))
    del _FITS[:-16]
    return fitted


def _variance(values: FloatArray, lost: int) -> FloatArray:
    """Variance of each row about its mean, with divisor (number of values - lost)."""
    centred = values - values.mean(axis=1, keepdims=True)
    out: FloatArray = (centred**2).sum(axis=1) / (values.shape[1] - lost)
    return out


def _slope(y: FloatArray, f: FloatArray) -> FloatArray:
    """cov(y, f) / var(f) for each row; 0 where the predictions do not vary."""
    df = f - f.mean(axis=1, keepdims=True)
    sff = (df**2).sum(axis=1)
    sfy = (df * (y - y.mean(axis=1, keepdims=True))).sum(axis=1)
    varies = sff > FLAT * f.shape[1]
    out: FloatArray = np.divide(sfy, sff, out=np.zeros_like(sfy), where=varies)
    return out


@dataclass(frozen=True)
class _FittedPowered:
    takes_known: ClassVar[bool] = True  # results on other benchmarks go to the predictor

    selection: Selection
    positions: npt.NDArray[np.intp]  # the chosen items as positions in the frame: seed first
    seed: int  # c
    sampled: int  # r; 0 with a seed only
    cell: Cell
    mode: PredictorFit | None
    predictor: FittedPredictor
    lam: float | Literal["estimate"]
    folds: int
    intervals: tuple[str, ...]

    def predictions(self, values: FloatArray, known: Known | None = None) -> FloatArray:
        """The prediction for every item of the frame, per system: [system, N]."""
        where = self.positions
        if self.mode == "cross_fit":
            corrected = np.arange(self.seed if self.sampled else 0, len(where))
            k = min(self.folds, len(corrected))
            fold_of = np.arange(len(corrected)) % k
            total: FloatArray | None = None
            held_out = np.empty((len(values), len(corrected)))
            for fold in range(k):
                held = corrected[fold_of == fold]
                keep = np.setdiff1d(np.arange(len(where)), held)
                one = np.asarray(
                    self.predictor.predict(where[keep], values[:, keep], known), dtype=np.float64
                )
                held_out[:, fold_of == fold] = one[:, where[held]]
                total = one.copy() if total is None else total + one
            assert total is not None
            f = total / k  # unobserved items: the average of the k fits
            f[:, where[corrected]] = held_out  # corrected items: the fit that did not see them
            return f
        if self.mode == "seed":
            seed = slice(0, self.seed)
            return np.asarray(
                self.predictor.predict(where[seed], values[:, seed], known), dtype=np.float64
            )
        return np.asarray(self.predictor.predict(where, values, known), dtype=np.float64)

    def _lambda(self, y: FloatArray, f: FloatArray) -> FloatArray:
        if self.lam == "estimate":
            return _slope(y, f)
        return np.full(len(y), float(self.lam))

    def estimate_many(
        self,
        scores: npt.ArrayLike,
        *,
        level: float = 0.95,
        method: str = "",
        known: Known | None = None,
    ) -> Results:
        sel = self.selection
        values = check_score_matrix(scores, sel)
        f = self.predictions(values, known)
        if f.shape != (len(values), sel.N):
            raise ValueError(
                f"the predictor returned shape {f.shape}, expected {(len(values), sel.N)}"
            )
        if self.sampled:
            estimate, se, dof, low, high = self._with_random(values, f)
            kind: IntervalKind = "design"
        else:
            estimate, se, dof, low, high = self._seed_only(values, f)
            kind = "assumed"

        bounds: dict[str, Bounds] = {}
        for name in self.intervals:
            if name == "ppi_paper":
                bounds[name] = self._paper(values, f, level)
                continue
            quantile = (
                float(stats.t.ppf(0.5 + level / 2, dof))
                if name == "t"
                else float(stats.norm.ppf(0.5 + level / 2))
            )
            bounds[name] = Bounds(
                np.clip(estimate - quantile * se, low, high),
                np.clip(estimate + quantile * se, low, high),
                kind,
            )
        main = bounds[self.intervals[0]]
        return Results(
            estimate=estimate,
            n=sel.n,
            N=sel.N,
            method=method or self.cell,
            lower=main.lower,
            upper=main.upper,
            interval_kind=main.kind,
            level=level,
            se=se,
            intervals=bounds,
            details={
                "resolved": self.cell,
                "predictor_fit": self.mode,
                "lambda": self.lam,
                "interval": self.intervals[0],
                "intervals": self.intervals,
                "seed": self.seed,
                "sampled": self.sampled,
                "folds": min(self.folds, self.sampled or self.seed)
                if self.mode == "cross_fit"
                else None,
            },
        )

    def _with_random(
        self, values: FloatArray, f: FloatArray
    ) -> tuple[FloatArray, FloatArray, int, FloatArray, FloatArray]:
        """Estimate, standard error, degrees of freedom and the range the truth must lie in."""
        c, r, big_n = self.seed, self.sampled, self.selection.N
        rest = big_n - c  # N_R
        where = self.positions
        fixed_total = values[:, :c].sum(axis=1)
        y, fs = values[:, c:], f[:, where[c:]]
        if self.cell == "greg":
            w = np.concatenate([np.ones(c), np.full(r, rest / r)])  # sums to N
            fa = f[:, where]
            mf = (fa * w).sum(axis=1) / big_n
            my = (values * w).sum(axis=1) / big_n
            df = fa - mf[:, None]
            sff = (w * df**2).sum(axis=1)
            sfy = (w * df * (values - my[:, None])).sum(axis=1)
            varies = sff > FLAT * big_n  # the weights sum to N
            slope = np.divide(sfy, sff, out=np.zeros_like(sfy), where=varies)
            intercept = my - slope * mf
            f_mean = f.mean(axis=1)
            estimate = intercept + slope * f_mean  # the fitted line averaged over all N items
            shift = np.divide(big_n * (f_mean - mf), sff, out=np.zeros_like(sff), where=varies)
            g = 1 + shift[:, None] * df[:, c:]
            residual = g * (y - intercept[:, None] - slope[:, None] * fs)
            lost = 2
        else:
            lam = self._lambda(y, fs)
            f_rest = (f.sum(axis=1) - f[:, where[:c]].sum(axis=1)) / rest
            mean_rest = y.mean(axis=1) + lam * (f_rest - fs.mean(axis=1))
            estimate = (fixed_total + rest * mean_rest) / big_n
            residual = y - lam[:, None] * fs
            lost = 2 if self.lam == "estimate" else 1
        se = (rest / big_n) * np.sqrt((1 - r / rest) * _variance(residual, lost) / r)
        return estimate, se, r - lost, fixed_total / big_n, (fixed_total + rest) / big_n

    def _seed_only(
        self, values: FloatArray, f: FloatArray
    ) -> tuple[FloatArray, FloatArray, int, FloatArray, FloatArray]:
        c, big_n = self.seed, self.selection.N
        fc = f[:, self.positions]
        lam = self._lambda(values, fc)
        estimate = values.mean(axis=1) + lam * (f.mean(axis=1) - fc.mean(axis=1))
        lost = 2 if self.lam == "estimate" else 1
        se = np.sqrt((1 - c / big_n) * _variance(values - lam[:, None] * fc, lost) / c)
        total = values.sum(axis=1)
        return estimate, se, c - lost, total / big_n, (total + big_n - c) / big_n

    def _paper(self, values: FloatArray, f: FloatArray, level: float) -> Bounds:
        """The interval of the PPI papers, for the mean of the distribution the items come from.

        Labelled items: the seed. Unlabelled items: all the others. Estimate
        lambda * mean_unlabelled f + mean_labelled (y - lambda f), variance
        lambda^2 var_unlabelled(f) / (N - c) + var_labelled(y - lambda f) / c, Normal quantile.
        With `lambda: estimate` it uses the papers' own tuning, cov(y, f) / ((1 + c / (N - c))
        var(f)), with the variance of f taken over all items.
        """
        c, big_n = self.seed, self.selection.N
        rest = big_n - c
        unlabelled = np.ones(big_n, dtype=bool)
        unlabelled[self.positions] = False
        fc, fu = f[:, self.positions], f[:, unlabelled]
        if self.lam == "estimate":
            centred = fc - fc.mean(axis=1, keepdims=True)
            cov = (centred * (values - values.mean(axis=1, keepdims=True))).sum(axis=1) / (c - 1)
            spread = (1 + c / rest) * f.var(axis=1, ddof=1)
            lam = np.divide(cov, spread, out=np.zeros_like(cov), where=spread > FLAT)
        else:
            lam = np.full(len(values), float(self.lam))
        rectifier = values - lam[:, None] * fc
        centre = lam * fu.mean(axis=1) + rectifier.mean(axis=1)
        variance = lam**2 * fu.var(axis=1, ddof=1) / rest + rectifier.var(axis=1, ddof=1) / c
        half = float(stats.norm.ppf(0.5 + level / 2)) * np.sqrt(variance)
        return Bounds(np.clip(centre - half, 0.0, 1.0), np.clip(centre + half, 0.0, 1.0), "assumed")

    def estimate(self, y: FloatArray, *, level: float = 0.95, method: str = "") -> Result:
        values = check_scores(y, self.selection)
        return self.estimate_many(values[None, :], level=level, method=method).result(0)


@dataclass(frozen=True)
class PredictionPowered:
    """Scores on the chosen items plus a predictor's predictions for every item.

    The selection and the predictor decide which estimator this is (see the module docstring
    and `resolve`); `Results.details["resolved"]` says which one was used.

    predictor      a predictor from `efficient_evals.predict`
    predictor_fit  which of the system's answers its predictor is fitted on, for a predictor
                   that uses them. Ignored for one that does not (the item mean).
                     observed   every observed answer. With a random part this is GREG
                     seed       the seed answers only; the random part then corrects
                                predictions that do not depend on it (difference estimator,
                                exactly unbiased). Needs a seed part and a random part
                     cross_fit  folds of the answers being corrected
                   Left out: `observed`, except when the predictor fits many numbers per
                   system for the answers observed (fewer than 20 answers per number; see
                   `too_many_numbers`), which gets `cross_fit`. With a seed only,
                   `observed` also means cross-fitting: predictions are never corrected with
                   the very answers they were fitted to.
    lam            the coefficient on the predictions (`lambda` in a config). 1 is the
                   estimator itself, 0 the plain mean, "estimate" chooses it from the answers
                   being corrected (PPI++; with a random part, the regression estimator on the
                   prediction). Not for GREG, which fits its own slope.
    folds          number of folds for cross-fitting
    intervals      one name, a list, or nothing for all that apply: "t", "z", and for classic
                   PPI "ppi_paper" (the interval of the PPI papers, whose target is the mean of
                   the distribution the items come from, not of this benchmark)
    expect         the estimator the setup must turn out to be; anything else is an error.
                   Set by the explicit names in the registry (`difference`, `greg`, ...).

    Selections handled: a simple random sample of all items; take-all parts followed by a
    simple random sample of what they left; take-all parts only. Not frames with item weights.
    """

    uses_predictor: ClassVar[bool] = True
    needs_history: ClassVar[bool] = True

    predictor: Predictor | None = None
    predictor_fit: PredictorFit | None = None
    lam: float | Literal["estimate"] = 1.0
    folds: int = 5
    intervals: str | Sequence[str] | None = None
    expect: Cell | None = None

    def __post_init__(self) -> None:
        if self.predictor is None:
            raise ValueError("a prediction-powered estimator needs a predictor")
        if self.predictor_fit not in (None, "observed", "seed", "cross_fit"):
            raise ValueError(
                f"unknown predictor_fit '{self.predictor_fit}'; use 'observed', 'seed' or 'cross_fit'"
            )
        if self.lam != "estimate":
            if isinstance(self.lam, (bool, str)) or not np.isfinite(float(self.lam)):
                raise ValueError("lambda must be a number or 'estimate'")
            object.__setattr__(self, "lam", float(self.lam))
        if self.folds < 2:
            raise ValueError("cross-fitting needs at least 2 folds")
        if self.expect is not None and self.expect not in CELLS:
            raise ValueError(f"unknown estimator '{self.expect}'; known: {list(CELLS)}")
        if self.intervals is not None and not isinstance(self.intervals, str):
            object.__setattr__(self, "intervals", tuple(self.intervals))
        interval_names(self.intervals, POWERED_INTERVALS)

    def supports(self, selection: Selection) -> bool:
        return layout(selection) is not None

    def fit(
        self, selection: Selection, frame: ItemFrame, *, history: ScoreMatrix | None
    ) -> _FittedPowered:
        shape = layout(selection)
        if shape is None:
            raise ValueError(
                "the selection is neither a seed, a random sample, nor a seed plus one"
            )
        c, r = shape
        fitted = fitted_predictor(cast(Predictor, self.predictor), frame, history)
        cell, mode = resolve(
            has_seed=c > 0,
            has_random=r > 0,
            uses_answers=bool(fitted.adaptive),
            many_parameters=too_many_numbers(
                int(getattr(fitted, "numbers_per_system", 0)), selection.n
            ),
            predictor_fit=self.predictor_fit,
        )
        if self.expect is not None and cell != self.expect:
            raise ValueError(
                f"this setup is the '{cell}' estimator ({MEANING[cell]}), not '{self.expect}' "
                f"({MEANING[self.expect]}). Use kind: prediction_powered to let the setup decide"
            )
        if cell == "greg" and self.lam != 1.0:
            raise ValueError("GREG fits its own slope on the predictions; leave `lambda` out")

        names, asked = interval_names(self.intervals, POWERED_INTERVALS)
        if cell != "classic_ppi" and "ppi_paper" in names:
            if asked:
                raise ValueError(
                    "the 'ppi_paper' interval exists for classic PPI only: a seed, no random "
                    f"part, and a predictor that does not use the system's answers; this is '{cell}'"
                )
            names = tuple(name for name in names if name != "ppi_paper")
        corrected = r if r else c
        lost = 2 if cell == "greg" or self.lam == "estimate" else 1
        if corrected - lost < 1:
            what = "random part" if r else "seed"
            raise ValueError(
                f"'{cell}' needs a {what} of at least {lost + 1} items, got {corrected}"
            )
        if "ppi_paper" in names and selection.N - c < 2:
            raise ValueError("the 'ppi_paper' interval needs at least 2 items outside the seed")
        return _FittedPowered(
            selection=selection,
            positions=np.asarray(frame.positions(selection.item_ids), dtype=np.intp),
            seed=c,
            sampled=r,
            cell=cell,
            mode=mode,
            predictor=fitted,
            lam=self.lam,
            folds=self.folds,
            intervals=names,
        )


@dataclass(frozen=True)
class _FittedPlugIn:
    takes_known: ClassVar[bool] = True

    selection: Selection
    positions: npt.NDArray[np.intp]
    predictor: FittedPredictor

    def estimate_many(
        self,
        scores: npt.ArrayLike,
        *,
        level: float = 0.95,
        method: str = "",
        known: Known | None = None,
    ) -> Results:
        values = check_score_matrix(scores, self.selection)
        predictions = self.predictor.predict(self.positions, values, known)
        return Results(
            estimate=imputed_score(predictions, self.positions, values),
            n=self.selection.n,
            N=self.selection.N,
            method=method or "plug_in",
            details={"resolved": "plug_in"},
        )

    def estimate(self, y: FloatArray, *, level: float = 0.95, method: str = "") -> Result:
        values = check_scores(y, self.selection)
        return self.estimate_many(values[None, :], level=level, method=method).result(0)


@dataclass(frozen=True)
class PlugIn:
    """The observed scores, plus the predictor's prediction for every other item.

    (sum of the observed scores + sum of the predictions on the unobserved items) / N, with the
    predictor fitted on all observed answers. With the IRT predictor this is p-IRT. It works on
    any selection and has no interval: it is as good as the predictions, and nothing corrects
    them.
    """

    uses_predictor: ClassVar[bool] = True
    needs_history: ClassVar[bool] = True

    predictor: Predictor | None = None

    def __post_init__(self) -> None:
        if self.predictor is None:
            raise ValueError("the plug-in estimator needs a predictor")

    def supports(self, selection: Selection) -> bool:
        return True

    def fit(
        self, selection: Selection, frame: ItemFrame, *, history: ScoreMatrix | None
    ) -> _FittedPlugIn:
        fitted = fitted_predictor(cast(Predictor, self.predictor), frame, history)
        positions = np.asarray(frame.positions(selection.item_ids), dtype=np.intp)
        return _FittedPlugIn(selection, positions, fitted)
