"""Predictors: a system's expected score on every item, from the history and a few of its scores."""

import numpy as np
import pytest

from efficient_evals import Method, build_predictor
from efficient_evals.data import ItemFrame, ScoreMatrix, simulate_irt
from efficient_evals.estimate import PIRT
from efficient_evals.models import IRTModel
from efficient_evals.predict import (
    FactorModel,
    IRTPredictor,
    ItemMean,
    ScoreVectorRegression,
    imputed_score,
)
from efficient_evals.predict.base import check_observed
from efficient_evals.select import Custom, Part

SIM = simulate_irt(160, 240, dims=2, seed=17)
MATRIX = SIM.matrix
HISTORY = MATRIX.subset(systems=MATRIX.systems[:120])
TARGETS = MATRIX.subset(systems=MATRIX.systems[120:])
FRAME = MATRIX.frame
SEEN = np.sort(
    np.random.default_rng(0).choice(240, size=60, replace=False)
)  # a random sample of items
SCORES = TARGETS.scores[:, SEEN].astype(float)
TRUE = IRTModel(
    FRAME.item_ids,
    SIM.discrimination,
    SIM.difficulty / 2,
    {"validation_error": 0.02, "score_variance": 0.2, "threshold": None, "dims": 2},
)


@pytest.fixture
def given_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every request for a fitted IRT model returns the generating one."""
    import efficient_evals.estimate.irt as estimators
    import efficient_evals.predict.simple as predictors

    monkeypatch.setattr(predictors, "irt_for", lambda history, settings=None: TRUE)
    monkeypatch.setattr(estimators, "irt_for", lambda history, settings=None: TRUE)


def brier(predictions: np.ndarray) -> float:
    """Mean squared distance between predictions and the true chance of a right answer."""
    return float(((predictions - SIM.probability[120:]) ** 2).mean())


def test_item_mean_is_the_same_for_every_system() -> None:
    fitted = ItemMean().fit(FRAME, history=HISTORY)
    predictions = fitted.predict(SEEN, SCORES)
    assert predictions.shape == (40, 240) and fitted.adaptive is False
    assert np.allclose(predictions, HISTORY.scores.mean(axis=0)[None, :])
    assert np.array_equal(predictions, fitted.predict(SEEN, 1 - SCORES))  # the scores play no part
    assert fitted.predict([], np.empty((3, 0))).shape == (3, 240)  # nothing observed is fine
    with pytest.raises(ValueError, match="history"):
        ItemMean().fit(FRAME, history=None)
    with pytest.raises(ValueError, match="same item frame"):
        ItemMean().fit(ItemFrame.of(["a", "b"]), history=HISTORY)


def test_observed_scores_are_checked() -> None:
    where, values = check_observed([3, 1], [0.0, 1.0], 5)
    assert where.tolist() == [3, 1] and values.shape == (1, 2)  # one system given as a row
    for positions, scores in (
        ([0, 1], [[1.0]]),
        ([0, 9], [[1, 0]]),
        ([2, 2], [[1, 0]]),
        ([0], [[np.nan]]),
    ):
        with pytest.raises(ValueError):
            check_observed(positions, scores, 5)


def test_irt_predictor_is_the_prediction_inside_p_irt(given_model: None) -> None:
    fitted = IRTPredictor().fit(FRAME, history=HISTORY)
    predictions = fitted.predict(SEEN, SCORES)
    assert predictions.shape == (40, 240) and fitted.adaptive is True
    theta = TRUE.ability(SCORES[3], SEEN)
    assert np.allclose(predictions[3], TRUE.probability(theta))
    assert ((predictions > 0) & (predictions < 1)).all()

    # observed scores kept, the rest predicted: exactly the p-IRT estimate on the same items
    ids = tuple(FRAME.item_ids[j] for j in SEEN)
    chosen = Custom(lambda f, n, h, r, e: Part.take_all(ids, design="given", pool_size=f.N))
    plan = Method("p", (chosen,), PIRT()).plan(FRAME, history=HISTORY)
    assert np.allclose(
        imputed_score(predictions, SEEN, SCORES), plan.estimate_many(SCORES).estimate
    )
    # with the right model the predictions are close to the true chances, far closer than the item mean
    assert brier(predictions) < 0.4 * brier(
        ItemMean().fit(FRAME, history=HISTORY).predict(SEEN, SCORES)
    )


def test_score_vector_regression_is_ridge_on_the_history_scores() -> None:
    linear_model = pytest.importorskip("sklearn.linear_model")
    fitted = ScoreVectorRegression(alpha=10.0, clip=False).fit(FRAME, history=HISTORY)
    predictions = fitted.predict(SEEN, SCORES)
    assert predictions.shape == (40, 240) and fitted.adaptive is True
    features = HISTORY.scores.T.astype(float)  # one row per item: the history systems' scores on it
    for system in (0, 7):
        ridge = linear_model.Ridge(alpha=10.0).fit(features[SEEN], SCORES[system])
        assert np.allclose(predictions[system], ridge.predict(features), atol=1e-8)
    # the unpenalised intercept: on the items it was fitted to, the mean prediction is the mean score
    assert np.allclose(predictions[:, SEEN].mean(axis=1), SCORES.mean(axis=1))

    clipped = ScoreVectorRegression().fit(FRAME, history=HISTORY).predict(SEEN, SCORES)
    assert clipped.min() >= 0 and clipped.max() <= 1
    assert np.allclose(clipped, np.clip(predictions, 0, 1))
    # fewer source systems, drawn with a seed; and a focus on the strongest ones
    few = ScoreVectorRegression(sources=20, seed=1).fit(FRAME, history=HISTORY)
    assert few.features.shape == (240, 20)
    top = ScoreVectorRegression(sources=20, seed=1, focus={"at": 1.0}).fit(FRAME, history=HISTORY)
    assert top.features.mean() > few.features.mean()  # stronger systems as features
    # How well single items are predicted depends on the penalty. With 120 history systems as
    # features and 60 observed items, the paper's alpha of 10 lets the fit follow the sample
    # closely: it predicts single items worse than a stronger penalty does (and, here, worse
    # than the plain item mean). The benchmark score it implies is still better than the mean
    # of the 60 observed scores, because the intercept ties it to that mean.
    baseline = brier(ItemMean().fit(FRAME, history=HISTORY).predict(SEEN, SCORES))
    stronger = ScoreVectorRegression(alpha=100.0).fit(FRAME, history=HISTORY).predict(SEEN, SCORES)
    assert brier(stronger) < 0.6 * baseline and brier(stronger) < brier(clipped)
    truth = TARGETS.truth()
    plain = np.abs(SCORES.mean(axis=1) - truth).mean()
    assert np.abs(imputed_score(clipped, SEEN, SCORES) - truth).mean() < plain
    assert np.abs(imputed_score(stronger, SEEN, SCORES) - truth).mean() < plain
    with pytest.raises(ValueError, match="at least one observed item"):
        fitted.predict([], np.empty((2, 0)))
    with pytest.raises(ValueError, match="alpha"):
        ScoreVectorRegression(alpha=0)


def test_factor_model() -> None:
    pytest.importorskip("torch")
    predictor = FactorModel(rank=3, steps=400, seed=0)
    fitted = predictor.fit(FRAME, history=HISTORY)
    assert fitted.items.shape == (240, 3) and fitted.prior_mean.shape == (3,) and fitted.adaptive
    assert predictor.fit(FRAME, history=HISTORY).items is fitted.items  # fitted once per history

    predictions = fitted.predict(SEEN, SCORES)
    assert predictions.shape == (40, 240) and ((predictions > 0) & (predictions < 1)).all()
    vectors = fitted.vectors(SEEN, SCORES)
    assert np.allclose(predictions, 1 / (1 + np.exp(-vectors @ fitted.items.T)))

    # the map vector maximises prior x likelihood: no nearby vector does better
    precision = np.linalg.inv(fitted.prior_covariance)

    def log_posterior(u: np.ndarray, y: np.ndarray) -> float:
        p = 1 / (1 + np.exp(-fitted.items[SEEN] @ u))
        prior = -0.5 * (u - fitted.prior_mean) @ precision @ (u - fitted.prior_mean)
        return float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum() + prior)

    rng = np.random.default_rng(0)
    best = log_posterior(vectors[5], SCORES[5])
    assert all(
        best >= log_posterior(vectors[5] + 0.05 * rng.normal(size=3), SCORES[5]) for _ in range(20)
    )
    # with no answers, a system is the average history system
    assert np.allclose(fitted.vectors([], np.empty((2, 0))), fitted.prior_mean)

    # it predicts the true chances better than the item mean, and so does the one-at-a-time update
    baseline = brier(ItemMean().fit(FRAME, history=HISTORY).predict(SEEN, SCORES))
    assert brier(predictions) < 0.6 * baseline
    one_at_a_time = FactorModel(rank=3, steps=400, seed=0, inference="sequential").fit(
        FRAME, history=HISTORY
    )
    assert one_at_a_time.items is fitted.items  # the same fit; only the update differs
    sequential = one_at_a_time.predict(SEEN, SCORES)
    assert (
        brier(sequential) < 0.8 * baseline
        and np.corrcoef(sequential.ravel(), predictions.ravel())[0, 1] > 0.9
    )
    # the benchmark score implied by the predictions beats the plain mean of the 60 observed items
    truth = TARGETS.truth()
    assert (
        np.abs(imputed_score(predictions, SEEN, SCORES) - truth).mean()
        < np.abs(SCORES.mean(axis=1) - truth).mean()
    )
    for bad in ({"rank": 0}, {"steps": 0}, {"inference": "kalman"}, {"focus": {"at": 2}}):
        with pytest.raises(ValueError):
            FactorModel(**bad)  # type: ignore[arg-type]


def test_predictors_from_config() -> None:
    assert build_predictor({"kind": "item_mean"}) == ItemMean()
    assert build_predictor(
        {"kind": "score_vector_regression", "alpha": 3.0, "sources": 50}
    ) == ScoreVectorRegression(alpha=3.0, sources=50)
    factor = build_predictor({"kind": "factor_model", "rank": 8, "focus": {"at": 0.9}})
    assert isinstance(factor, FactorModel) and factor.rank == 8 and factor.focus.at == 0.9  # type: ignore[union-attr]
    assert build_predictor({"kind": "irt", "irt": {"dims": 5}}).irt.dims == 5  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="unknown predictor kind"):
        build_predictor({"kind": "oracle"})


def test_predictors_need_complete_history() -> None:
    mask = np.ones(HISTORY.scores.shape, dtype=bool)
    mask[0, 0] = False
    partial = ScoreMatrix(HISTORY.systems, FRAME, HISTORY.scores, mask)
    for predictor in (ItemMean(), ScoreVectorRegression(), FactorModel(steps=1)):
        with pytest.raises(ValueError, match="score on every item"):
            predictor.fit(FRAME, history=partial)
