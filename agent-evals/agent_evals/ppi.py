"""Prediction-powered estimation for simple random samples of a fixed benchmark."""

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import t

from efficient_evals.data import ItemFrame, ScoreMatrix
from efficient_evals.estimate.base import FloatArray, Result, check_scores
from efficient_evals.predict import ItemMean
from efficient_evals.predict.base import Predictor
from efficient_evals.registry import ESTIMATORS, build_predictor, register_estimator
from efficient_evals.select.base import Selection
from efficient_evals.select.srs import SRS_DESIGN


@dataclass(frozen=True)
class FittedPPI:
    selection: Selection
    prediction_mean: float
    sampled_predictions: FloatArray

    def estimate(self, y: FloatArray, *, level: float = 0.95, method: str = "ppi") -> Result:
        scores = check_scores(y, self.selection)
        n, population = self.selection.n, self.selection.N
        if n == population:
            mean = float(scores.mean())
            return Result(mean, n, population, method, (mean, mean), "design", level, 0.0)

        residuals = scores - self.sampled_predictions
        estimate = self.prediction_mean + float(residuals.mean())
        se = float(np.sqrt((1 - n / population) * residuals.var(ddof=1) / n))
        half_width = float(t.ppf((1 + level) / 2, n - 1)) * se
        return Result(
            estimate,
            n,
            population,
            method,
            (estimate - half_width, estimate + half_width),
            "design",
            level,
            se,
            details={"interval": "t", "fpc": True},
        )


@dataclass(frozen=True)
class PPI:
    """Correct a fixed full-frame prediction using residuals from a random sample."""

    predictor: Predictor = field(default_factory=ItemMean)
    uses_history = True

    def supports(self, selection: Selection) -> bool:
        if len(selection.parts) != 1:
            return False
        part = selection.parts[0]
        return (
            part.kind == "probability"
            and part.design == SRS_DESIGN
            and part.pool_size == selection.N
            and bool(np.allclose(part.pi, selection.n / selection.N))
        )

    def fit(
        self, selection: Selection, frame: ItemFrame, *, history: ScoreMatrix | None
    ) -> FittedPPI:
        if not self.supports(selection):
            raise ValueError("PPI requires one simple random sample from the full frame")
        if frame.weights is not None:
            raise ValueError("PPI currently requires an unweighted item mean")
        if selection.n == frame.N:
            return FittedPPI(selection, 0.0, np.zeros(selection.n))
        if selection.n < 2:
            raise ValueError("PPI needs at least two sampled items for an interval")
        fitted = self.predictor.fit(frame, history=history)
        if fitted.adaptive:
            raise ValueError(
                "PPI requires a predictor that is independent of the correction sample"
            )
        predictions = np.asarray(fitted.predict([], np.empty((1, 0))), dtype=np.float64)
        if predictions.shape != (1, frame.N) or not np.isfinite(predictions).all():
            raise ValueError("PPI requires one finite prediction for every benchmark item")
        if np.any((predictions < 0.0) | (predictions > 1.0)):
            raise ValueError("PPI predictions must be in [0, 1]")
        row = predictions[0]
        return FittedPPI(selection, float(row.mean()), row[frame.positions(selection.item_ids)])


def build_ppi(predictor: dict | None = None) -> PPI:
    return PPI() if predictor is None else PPI(predictor=build_predictor(predictor))


def register_ppi() -> None:
    """Expose PPI to the shared YAML method loader."""
    if "ppi" not in ESTIMATORS:
        register_estimator("ppi", build_ppi)
