"""Selected sources: which history systems predict a given system, learned across benchmarks."""

import numpy as np
import pytest

from efficient_evals import build_predictor
from efficient_evals.data import ScoreMatrix, Suite, simulate_irt
from efficient_evals.predict import ItemMean, SelectedSources
from efficient_evals.predict.logistic import sigmoid

# one simulated matrix cut into three benchmarks: the same systems, and so the same abilities
SIM = simulate_irt(140, 360, dims=2, seed=23)
COLUMNS = {"alpha": np.arange(0, 150), "beta": np.arange(150, 270), "gamma": np.arange(270, 360)}
HISTORY_ROWS = np.arange(100)


def cut(matrix: ScoreMatrix) -> dict[str, ScoreMatrix]:
    return {
        task: matrix.subset(item_ids=[matrix.frame.item_ids[j] for j in columns])
        for task, columns in COLUMNS.items()
    }


HISTORY = Suite.of("sim", cut(SIM.matrix.subset(systems=SIM.matrix.systems[:100])))
# the systems to predict: 12 ordinary ones, and three "twins", each a history system with one
# answer in ten flipped
RNG = np.random.default_rng(0)
TWIN_OF = [7, 42, 88]
ORDINARY = SIM.matrix.scores[100:112].astype(float)
TWINS = np.array(
    [
        np.where(RNG.random(360) < 0.1, 1 - SIM.matrix.scores[j], SIM.matrix.scores[j])
        for j in TWIN_OF
    ],
    dtype=float,
)
TARGETS = np.vstack([TWINS, ORDINARY])  # [15, 360]; rows 0..2 are the twins
KNOWN = {
    task: (np.arange(len(COLUMNS[task])), TARGETS[:, COLUMNS[task]]) for task in ("alpha", "beta")
}
NOTHING = ([], np.empty((15, 0)))  # no item of the new benchmark has been run
FAST = {"sources": None, "alphas": (3.0, 10.0, 30.0), "resamples": 6, "max_iter": 300}


def fitted(**options: object):  # type: ignore[no-untyped-def]
    return SelectedSources(**{**FAST, **options}).fit(
        HISTORY["gamma"].frame, history=HISTORY["gamma"]
    )  # type: ignore[arg-type]


def test_it_finds_the_history_system_a_system_is_a_copy_of() -> None:
    predictor = fitted()
    assert predictor.adaptive is False
    chosen = predictor.select(*NOTHING, known=KNOWN)
    assert chosen.kept.shape == (15, 100) and chosen.frequency.shape == (15, 100)
    assert chosen.validated_by == "benchmarks" and dict(chosen.rows) == {"alpha": 150, "beta": 120}
    assert set(chosen.alpha.tolist()) <= {3.0, 10.0, 30.0} and (chosen.loss > 0).all()
    for row, source in enumerate(TWIN_OF):
        assert chosen.kept[row, source] and chosen.frequency[row, source] == 1.0
        assert chosen.names(row)[0][0] == HISTORY.systems[source]  # it is the first one named
        assert chosen.kept[row].sum() <= 12  # a handful of the 100, not all of them
    # the final model uses the kept systems only
    assert (chosen.fit.coefficients[~chosen.kept] == 0).all()

    # the new benchmark, predicted before any of its items is run
    predictions = predictor.predict(*NOTHING, known=KNOWN)
    assert predictions.shape == (15, 90) and ((predictions > 0) & (predictions < 1)).all()
    gamma = TARGETS[:, COLUMNS["gamma"]]
    for row, source in enumerate(TWIN_OF):
        agree = ((predictions[row] > 0.5) == (gamma[row] == 1)).mean()
        assert agree > 0.8  # the twin answers like its source nine times in ten
    # and by hand, from the fitted coefficients and the kept systems' scores on the new benchmark
    features = HISTORY["gamma"].scores.T.astype(float)
    by_hand = sigmoid(
        chosen.fit.intercept[:, None] + chosen.fit.coefficients @ (features - chosen.fit.centre).T
    )
    assert np.allclose(predictions, by_hand)


def test_predictions_do_not_depend_on_the_new_benchmarks_sample() -> None:
    predictor = fitted()
    before = predictor.predict(*NOTHING, known=KNOWN)
    seen = np.arange(0, 90, 3)
    after = predictor.predict(seen, 1 - TARGETS[:, COLUMNS["gamma"]][:, seen], known=KNOWN)
    assert np.array_equal(before, after)  # whatever was observed on this benchmark changes nothing

    # with fit_on: both, the observed items of this benchmark join in, and the predictor says so
    both = fitted(fit_on="both")
    assert both.adaptive is True
    joined = both.select(seen, TARGETS[:, COLUMNS["gamma"]][:, seen], known=KNOWN)
    assert dict(joined.rows) == {"alpha": 150, "beta": 120, "gamma": 30}
    changed = both.predict(seen, 1 - TARGETS[:, COLUMNS["gamma"]][:, seen], known=KNOWN)
    assert not np.allclose(
        changed, both.predict(seen, TARGETS[:, COLUMNS["gamma"]][:, seen], known=KNOWN)
    )


def test_it_predicts_ordinary_systems_better_than_the_item_mean() -> None:
    predictions = fitted().predict(*NOTHING, known=KNOWN)[3:]
    truth = SIM.probability[100:112][:, COLUMNS["gamma"]]  # the true chances of a right answer
    baseline = (
        ItemMean().fit(HISTORY["gamma"].frame, history=HISTORY["gamma"]).predict(*NOTHING)[3:]
    )
    assert ((predictions - truth) ** 2).mean() < 0.7 * ((baseline - truth) ** 2).mean()


def test_options() -> None:
    one_known = {"alpha": KNOWN["alpha"]}
    single = fitted().select(*NOTHING, known=one_known)
    assert single.validated_by == "items" and dict(single.rows) == {
        "alpha": 150
    }  # nothing to leave out

    screened = fitted(screen=15).select(*NOTHING, known=KNOWN)
    assert screened.kept.sum(axis=1).max() <= 15
    assert all(screened.kept[row, source] for row, source in enumerate(TWIN_OF))

    fewer = fitted(max_items=60).select(*NOTHING, known=KNOWN)
    assert dict(fewer.rows) == {"alpha": 60, "beta": 60}
    drawn = SelectedSources(**{**FAST, "sources": 30, "focus": {"at": 1.0}}).fit(  # type: ignore[arg-type]
        HISTORY["gamma"].frame, history=HISTORY["gamma"]
    )
    assert len(drawn.rows) == 30 and drawn.select(*NOTHING, known=KNOWN).kept.shape == (15, 30)
    # a stricter threshold keeps fewer systems
    strict = fitted(threshold=1.0).select(*NOTHING, known=KNOWN)
    loose = fitted(threshold=0.3).select(*NOTHING, known=KNOWN)
    assert strict.kept.sum() < loose.kept.sum()

    built = build_predictor({"kind": "selected_sources", "sources": 50, "fit_on": "both"})
    assert isinstance(built, SelectedSources) and built.sources == 50 and built.fit_on == "both"
    for bad in (
        {"fit_on": "sample"},
        {"alphas": ()},
        {"threshold": 0},
        {"resamples": 0},
        {"screen": 0},
        {"folds": 1},
    ):
        with pytest.raises(ValueError):
            SelectedSources(**bad)  # type: ignore[arg-type]


def test_what_it_needs() -> None:
    alone = SIM.matrix.subset(systems=SIM.matrix.systems[:100])
    with pytest.raises(ValueError, match="task of a Suite"):
        SelectedSources().fit(alone.frame, history=alone)
    with pytest.raises(ValueError, match="at least one other benchmark"):
        fitted().predict(*NOTHING)
    with pytest.raises(ValueError, match="at least one other benchmark"):
        fitted().predict(*NOTHING, known={"gamma": (np.arange(90), TARGETS[:, COLUMNS["gamma"]])})
    with pytest.raises(KeyError, match="not in suite"):
        fitted().predict(*NOTHING, known={"delta": KNOWN["alpha"]})
    with pytest.raises(ValueError, match="same systems"):
        fitted().predict(*NOTHING, known={"alpha": (KNOWN["alpha"][0], KNOWN["alpha"][1][:4])})
