"""IRT as tinyBenchmarks uses it: the model, ability estimation, IRT anchors, p-IRT and gp-IRT."""

from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import efficient_evals.models.irt as irt_module
from efficient_evals import Method, build_method
from efficient_evals.data import ItemFrame, ScoreMatrix, SystemKey, simulate_irt
from efficient_evals.estimate import GPIRT, PIRT, WeightedMean
from efficient_evals.evaluate import replay, summarise
from efficient_evals.models import IRTModel, IRTSettings, fit_irt, irt_for
from efficient_evals.models.irt import binarise, fit_2pl, positions_in, prediction_error
from efficient_evals.select import SRS, Custom, IRTAnchors, Part

SIM = simulate_irt(120, 240, dims=2, seed=11)
MATRIX = SIM.matrix
HISTORY = MATRIX.subset(systems=MATRIX.systems[:90])
TARGETS = MATRIX.subset(systems=MATRIX.systems[90:])
# the generating model in tinyBenchmarks' form: sum_d (a_d theta_d - b), so b = difficulty / dims
TRUE = IRTModel(
    MATRIX.frame.item_ids,
    SIM.discrimination,
    SIM.difficulty / 2,
    {"validation_error": 0.02, "score_variance": 0.2, "threshold": None, "dims": 2},
)


def with_model(
    ids: tuple[str, ...], model: IRTModel = TRUE, weights: np.ndarray | None = None
) -> Custom:
    """A selector returning these items, carrying a fitted model (and weights) as IRTAnchors does."""
    meta = {"irt": model} if weights is None else {"irt": model, "weights": weights}
    return Custom(
        lambda f, n, h, r, e: Part.take_all(ids, design="given", pool_size=f.N, meta=meta)
    )


# ---------------------------------------------------------------- the model


def test_probability_is_the_authors_item_curve() -> None:
    theta = np.array([0.4, -1.1])
    a, b = TRUE.discrimination, TRUE.difficulty
    by_hand = 1 / (1 + np.exp(-np.clip(a * theta[None, :] - b[:, None], -30, 30).sum(axis=1)))
    assert np.allclose(TRUE.probability(theta), by_hand)
    assert np.allclose(TRUE.probability(theta, [5, 2]), by_hand[[5, 2]])
    # the same chances that generated the simulated data
    assert np.allclose(TRUE.probability(SIM.ability[3]), SIM.probability[3], atol=1e-9)
    thetas = SIM.ability[:7]
    means = TRUE.mean_probability(thetas, np.arange(100, 240))
    assert np.allclose(means, [TRUE.probability(t, np.arange(100, 240)).mean() for t in thetas])
    assert TRUE.dims == 2 and TRUE.item_features().shape == (240, 3)
    assert np.array_equal(TRUE.item_features()[:, 2], TRUE.difficulty)


def test_model_shapes_are_checked() -> None:
    with pytest.raises(ValueError, match="discrimination"):
        IRTModel(("a", "b"), np.ones((3, 2)), np.ones(2))
    with pytest.raises(ValueError, match="difficulty"):
        IRTModel(("a", "b"), np.ones((2, 2)), np.ones(3))
    assert positions_in(TRUE, MATRIX.frame.item_ids[4:7]).tolist() == [4, 5, 6]


def test_ability_is_the_maximum_likelihood_fit_of_the_authors_code() -> None:
    seen = np.arange(0, 240, 3)
    y = MATRIX.scores[100, seen].astype(float)
    ours = TRUE.ability(y, seen)

    def their_loss(x: np.ndarray) -> float:  # as written in efficbench/irt.py
        p = TRUE.probability(x, seen)
        return -float(np.sum(y * np.log(p + 1e-10) + (1 - y) * np.log(1 - p + 1e-10)))

    theirs = minimize(their_loss, np.zeros(2), method="BFGS").x
    assert np.allclose(ours, theirs, atol=2e-3) and their_loss(ours) <= their_loss(theirs) + 1e-6
    with pytest.raises(ValueError, match="one response per position"):
        TRUE.ability(y[:5], seen)


def test_abilities_recover_the_generating_abilities_in_what_matters() -> None:
    """With many items, the fitted ability predicts the system's score on unseen items well."""
    seen, unseen = np.arange(0, 240, 2), np.arange(1, 240, 2)
    thetas = TRUE.abilities(TARGETS.scores[:, seen], seen)
    assert thetas.shape == (30, 2)
    predicted = TRUE.mean_probability(thetas, unseen)
    actual = TARGETS.scores[:, unseen].mean(axis=1)
    assert np.abs(predicted - actual).mean() < 0.04
    assert np.corrcoef(predicted, actual)[0, 1] > 0.95
    assert (
        prediction_error(TRUE.discrimination, TRUE.difficulty, TARGETS.scores, TARGETS.scores)
        < 0.04
    )
    # a model whose odd-numbered items are all much harder than it claims predicts badly
    wrong = TRUE.difficulty.copy()
    wrong[1::2] -= 1.0
    assert prediction_error(TRUE.discrimination, wrong, TARGETS.scores, TARGETS.scores) > 0.15


def test_binarise() -> None:
    binary, threshold = binarise(MATRIX.scores)
    assert threshold is None and np.array_equal(binary, MATRIX.scores) and binary.dtype == np.uint8
    graded = np.random.default_rng(1).beta(2, 3, size=(40, 200))
    responses, threshold = binarise(graded)
    assert threshold is not None and set(np.unique(responses)) <= {0, 1}
    grid = np.linspace(0.01, 0.99, 1000)
    gaps = [np.mean(np.abs((graded > c).mean(axis=1) - graded.mean(axis=1))) for c in grid]
    assert threshold == pytest.approx(grid[int(np.argmin(gaps))])
    assert abs(responses.mean() - graded.mean()) < 0.05  # the share right stays near the mean score


def test_settings() -> None:
    assert IRTSettings().epochs == 2000 and IRTSettings().candidates == (2, 5, 10, 15)
    assert IRTSettings.of({"dims": 10, "candidates": [2, 5]}) == IRTSettings(
        dims=10, candidates=(2, 5)
    )
    assert IRTSettings.of(None) == IRTSettings() and hash(IRTSettings(dims=3)) == hash(
        IRTSettings(dims=3)
    )
    for bad in ({"dims": 0}, {"candidates": ()}, {"systems": 5}, {"epochs": 0}, {"lr": 0.0}):
        with pytest.raises(ValueError):
            IRTSettings(**bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------- p-IRT and gp-IRT


def test_p_irt_formula() -> None:
    ids = MATRIX.frame.item_ids[:60]
    plan = Method("p", (with_model(ids),), PIRT()).plan(MATRIX.frame)
    system = TARGETS.systems[4]
    y = TARGETS.values(ids, [system])[0]
    result = plan.estimate(y)
    theta = TRUE.ability(y, np.arange(60))
    by_hand = (
        60 / 240 * y.mean() + (1 - 60 / 240) * TRUE.probability(theta, np.arange(60, 240)).mean()
    )
    assert result.estimate == pytest.approx(by_hand)
    assert result.interval is None and result.interval_kind == "none" and result.method == "p"
    assert result.details["dims"] == 2 and (result.n, result.N) == (60, 240)
    truth = TARGETS.truth()[4]
    assert abs(result.estimate - truth) < 0.08
    many = plan.estimate_many(TARGETS.values(ids, TARGETS.systems[:5]))
    assert many.result(4) == result


def test_p_irt_with_every_item_is_the_truth() -> None:
    plan = Method("p", (with_model(MATRIX.frame.item_ids),), PIRT()).plan(MATRIX.frame)
    y = TARGETS.values(MATRIX.frame.item_ids, [TARGETS.systems[0]])[0]
    assert plan.estimate(y).estimate == pytest.approx(TARGETS.truth()[0])


def test_gp_irt_blends_the_weighted_mean_and_p_irt() -> None:
    ids = MATRIX.frame.item_ids[:40]
    rng = np.random.default_rng(3)
    weights = rng.dirichlet(np.ones(40))
    y = TARGETS.values(ids, [TARGETS.systems[2]])[0]
    p_irt = Method("p", (with_model(ids, weights=weights),), PIRT()).plan(MATRIX.frame).estimate(y)
    gp = Method("g", (with_model(ids, weights=weights),), GPIRT()).plan(MATRIX.frame).estimate(y)
    b, v = 0.02, 0.2
    blend = b**2 / (v / (4 * 40) + b**2)  # anchors: v / (4 n)
    assert gp.details["blend"] == pytest.approx(blend)
    assert gp.estimate == pytest.approx(blend * float(weights @ y) + (1 - blend) * p_irt.estimate)

    # a selection without weights is treated as a random sample: v / n, and a plain mean
    plain = Method("g", (with_model(ids),), GPIRT()).plan(MATRIX.frame).estimate(y)
    blend_random = b**2 / (v / 40 + b**2)
    p_plain = Method("p", (with_model(ids),), PIRT()).plan(MATRIX.frame).estimate(y)
    assert plain.details["blend"] == pytest.approx(blend_random) and blend_random < blend
    assert plain.estimate == pytest.approx(
        blend_random * y.mean() + (1 - blend_random) * p_plain.estimate
    )

    bare = IRTModel(TRUE.item_ids, TRUE.discrimination, TRUE.difficulty, {})
    with pytest.raises(ValueError, match="validation error"):
        Method("g", (with_model(ids, bare),), GPIRT()).plan(MATRIX.frame)


def test_forced_interval_of_the_irt_estimators() -> None:
    ids = MATRIX.frame.item_ids[:40]
    weights = np.random.default_rng(3).dirichlet(np.ones(40))
    y = TARGETS.values(ids, [TARGETS.systems[2]])[0]
    for estimator in (PIRT, GPIRT):
        point = (
            Method("m", (with_model(ids, weights=weights),), estimator())
            .plan(MATRIX.frame)
            .estimate(y)
        )
        forced = (
            Method("m", (with_model(ids, weights=weights),), estimator(assume_srs=True))
            .plan(MATRIX.frame)
            .estimate(y)
        )
        # centred on the method's estimate, with the standard error of the weighted mean
        reference = (
            Method("w", (with_model(ids, weights=weights),), WeightedMean(assume_srs=True))
            .plan(MATRIX.frame)
            .estimate(y)
        )
        assert forced.estimate == pytest.approx(point.estimate) and forced.se == pytest.approx(
            reference.se
        )
        half = stats.t.ppf(0.975, 39) * forced.se
        assert forced.interval == pytest.approx(
            (max(forced.estimate - half, 0), min(forced.estimate + half, 1))
        )
        assert forced.interval_kind == "assumed" and forced.details["assumed_srs"] is True
    z = (
        Method("m", (with_model(ids),), PIRT(assume_srs=True, interval="z"))
        .plan(MATRIX.frame)
        .estimate(y)
    )
    t = Method("m", (with_model(ids),), PIRT(assume_srs=True)).plan(MATRIX.frame).estimate(y)
    assert z.interval[1] - z.interval[0] < t.interval[1] - t.interval[0]
    with pytest.raises(ValueError, match="'t' or 'z'"):
        PIRT(interval="exact")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 2"):
        Method("m", (with_model(ids[:1]),), PIRT(assume_srs=True)).plan(MATRIX.frame)


def test_irt_estimators_refuse_what_they_cannot_handle() -> None:
    ids = MATRIX.frame.item_ids[:10]
    with pytest.raises(ValueError, match="cannot handle"):  # two parts
        Method("m", (with_model(ids), SRS()), PIRT()).plan(
            MATRIX.frame, [None, 5], rng=np.random.default_rng(0)
        )
    other = IRTModel(
        tuple(f"x{j}" for j in range(240)), TRUE.discrimination, TRUE.difficulty, dict(TRUE.info)
    )
    with pytest.raises(ValueError, match="different item frame"):
        Method("m", (with_model(ids, other),), PIRT()).plan(MATRIX.frame)


# ---------------------------------------------------------------- IRT anchors (with a given model)


@pytest.fixture
def given_model(monkeypatch: pytest.MonkeyPatch) -> list[IRTSettings]:
    """Make every request for a fitted model return the generating one, and record the requests."""
    import efficient_evals.estimate.irt as estimators
    import efficient_evals.select.irt_anchors as selectors

    asked: list[IRTSettings] = []

    def fake(history: ScoreMatrix, settings: object = None) -> IRTModel:
        asked.append(IRTSettings.of(settings))  # type: ignore[arg-type]
        return TRUE

    monkeypatch.setattr(selectors, "irt_for", fake)
    monkeypatch.setattr(estimators, "irt_for", fake)
    return asked


def test_irt_anchors_cluster_the_item_parameters(given_model: list[IRTSettings]) -> None:
    selector = IRTAnchors(irt={"dims": 2, "systems": 50}, trials=3)
    part = selector.select(MATRIX.frame, 20, history=HISTORY, rng=np.random.default_rng(0))
    assert given_model == [IRTSettings(dims=2, systems=50)]
    assert part.n == 20 and len(set(part.item_ids)) == 20 and part.design == "anchor_points_irt"
    assert part.kind == "take_all" and part.meta["irt"] is TRUE and part.meta["dims"] == 2
    weights = part.meta["weights"]
    assert weights.sum() == pytest.approx(1.0) and (weights > 0).all()
    # each item belongs to its nearest anchor in parameter space, or close to it: the weights are cluster shares
    features = TRUE.item_features()
    anchors = MATRIX.frame.positions(part.item_ids)
    nearest = (
        ((features[:, None, :] - features[anchors][None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    )
    assert np.abs(np.bincount(nearest, minlength=20) / 240 - weights).max() < 0.05
    again = selector.select(MATRIX.frame, 20, history=HISTORY, rng=np.random.default_rng(0))
    assert again.item_ids == part.item_ids

    taken = frozenset(MATRIX.frame.item_ids[:100])
    rest = selector.select(
        MATRIX.frame, 10, history=HISTORY, rng=np.random.default_rng(0), exclude=taken
    )
    assert not set(rest.item_ids) & taken and rest.pool_size == 140
    with pytest.raises(ValueError, match="past systems"):
        selector.select(MATRIX.frame, 10, history=None, rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="number of items"):
        selector.select(MATRIX.frame, None, history=HISTORY, rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="trials"):
        IRTAnchors(trials=0)


def test_tinybenchmarks_methods_from_config_and_in_replay(given_model: list[IRTSettings]) -> None:
    irt = {"dims": 2, "systems": 50, "epochs": 100}
    methods = {
        kind: build_method(
            {
                "name": f"tiny-{kind}",
                "selectors": [{"kind": "anchor_points_irt", "irt": irt, "trials": 2}],
                "estimator": estimator,
            }
        )
        for kind, estimator in (
            ("weighted", {"kind": "weighted_mean", "assume_srs": True}),
            ("p_irt", {"kind": "p_irt", "assume_srs": True}),
            ("gp_irt", {"kind": "gp_irt", "assume_srs": True, "interval": "z"}),
        )
    }
    assert methods["p_irt"].selectors[0].irt == IRTSettings(dims=2, systems=50, epochs=100)
    rows = {}
    for kind, method in methods.items():
        out = replay(method, TARGETS, [30], history=HISTORY, replications=4, seed=1)
        (rows[kind],) = summarise(out)
        assert out.interval_kind == "assumed" and 0 <= rows[kind].coverage <= 1
    # with the true model, predicting the unseen items beats the weighted mean of 30 anchors
    assert rows["p_irt"].rmse < rows["weighted"].rmse
    assert (
        min(rows["p_irt"].rmse, rows["weighted"].rmse) - 1e-9
        <= rows["gp_irt"].rmse
        <= max(rows["p_irt"].rmse, rows["weighted"].rmse) + 1e-9
    )

    # p-IRT on a plain random sample: the estimator asks for the model itself
    given_model.clear()
    random_p = build_method(
        {
            "name": "srs-p",
            "selectors": [{"kind": "srs"}],
            "estimator": {"kind": "p_irt", "irt": irt},
        }
    )
    out = replay(random_p, TARGETS, [30], history=HISTORY, replications=4, seed=1)
    assert given_model and given_model[0] == IRTSettings(dims=2, systems=50, epochs=100)
    assert summarise(out)[0].rmse < 0.08
    with pytest.raises(ValueError, match="needs the results of past systems"):
        random_p.plan(MATRIX.frame, 10, rng=np.random.default_rng(0))


# ---------------------------------------------------------------- fitting with py-irt


def test_fitting_with_py_irt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("py_irt")
    small = simulate_irt(40, 60, dims=1, seed=2).matrix
    a, b, theta = fit_2pl(small.scores, 2, epochs=80, seed=5)
    assert a.shape == (60, 2) and b.shape == (60,) and theta.shape == (40, 2)
    again = fit_2pl(small.scores, 2, epochs=80, seed=5)
    assert np.allclose(a, again[0]) and np.allclose(b, again[1])  # the same seed gives the same fit
    with pytest.raises(ValueError, match="0s and 1s"):
        fit_2pl(small.scores * 0.5, 2, epochs=5)

    settings = IRTSettings(dims=2, systems=30, epochs=80, cache_dir=str(tmp_path))
    model = fit_irt(small, settings)
    assert model.item_ids == small.frame.item_ids and model.dims == 2
    assert set(model.info) >= {
        "dims",
        "validation_error",
        "validation_errors",
        "score_variance",
        "threshold",
        "systems",
    }
    assert (
        model.info["systems"] == 30
        and model.info["threshold"] is None
        and model.info["validation_error"] > 0
    )
    assert len(list(tmp_path.glob("irt-*.npz"))) == 1

    # the same request again is read from the folder, not fitted
    def no_fit(*args: object, **kwargs: object) -> None:
        raise AssertionError("fitted again")

    monkeypatch.setattr(irt_module, "fit_2pl", no_fit)
    loaded = fit_irt(small, settings)
    assert np.array_equal(loaded.discrimination, model.discrimination) and dict(
        loaded.info
    ) == dict(model.info)
    assert irt_for(small, settings) is irt_for(small, settings)  # and kept in memory per history
    with pytest.raises(AssertionError, match="fitted again"):
        fit_irt(small, IRTSettings(dims=3, systems=30, epochs=80, cache_dir=str(tmp_path)))


@pytest.mark.sim
def test_py_irt_fit_predicts_held_out_systems() -> None:
    """A real fit, at reduced size: the fitted model predicts unseen systems' scores."""
    pytest.importorskip("py_irt")
    sim = simulate_irt(160, 300, dims=2, seed=3).matrix
    history, targets = sim.subset(systems=sim.systems[:120]), sim.subset(systems=sim.systems[120:])
    model = fit_irt(history, IRTSettings(candidates=(1, 2), systems=None, epochs=600))
    assert model.info["dims"] in (1, 2) and model.info["validation_error"] < 0.05
    error = prediction_error(model.discrimination, model.difficulty, targets.scores, targets.scores)
    assert error < 0.05
    # easier items (higher share right) get lower fitted difficulty
    share_right = history.scores.mean(axis=0)
    intercept = model.dims * model.difficulty
    assert stats.spearmanr(share_right, -intercept).statistic > 0.7

    method = Method(
        "tiny", (IRTAnchors(irt=IRTSettings(dims=model.dims, systems=None, epochs=600)),), GPIRT()
    )
    row = summarise(replay(method, targets, [30], history=history, replications=5, seed=0))[0]
    assert row.rmse < 0.08


def test_graded_scores_are_thresholded_for_the_ability_fit() -> None:
    graded = np.clip(
        SIM.probability + np.random.default_rng(0).normal(0, 0.05, SIM.probability.shape), 0, 1
    )
    systems = tuple(SystemKey("g", f"s{i}") for i in range(120))
    matrix = ScoreMatrix(systems, ItemFrame.of(MATRIX.frame.item_ids), graded.astype(np.float32))
    model = IRTModel(
        TRUE.item_ids, TRUE.discrimination, TRUE.difficulty, {**TRUE.info, "threshold": 0.5}
    )
    ids = MATRIX.frame.item_ids[:80]
    plan = Method("p", (with_model(ids, model),), PIRT()).plan(matrix.frame)
    y = matrix.values(ids, [systems[100]])[0]
    theta = model.ability((y > 0.5).astype(float), np.arange(80))
    by_hand = (
        80 / 240 * y.mean() + (1 - 80 / 240) * model.probability(theta, np.arange(80, 240)).mean()
    )
    assert plan.estimate(y).estimate == pytest.approx(by_hand)


# ---------------------------------------------------------------- the two computations of the fit


def test_fast_path_computes_the_same_logits() -> None:
    """One matrix product, or a lookup per observation: the same logits either way."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("py_irt")
    from efficient_evals.models._pyro_2pl import TinyBenchmarks2PL

    n_systems, n_items, dims = 5, 7, 3
    generator = torch.Generator().manual_seed(0)
    ability = torch.randn(n_systems, dims, generator=generator, dtype=torch.float64)
    disc = torch.randn(n_items, dims, generator=generator, dtype=torch.float64)
    diff = torch.randn(n_items, 1, generator=generator, dtype=torch.float64)
    subjects = torch.arange(n_systems).repeat_interleave(n_items)
    items = torch.arange(n_items).repeat(n_systems)
    # the formula written out: sum over dimensions of (a * theta - b), for every pair
    by_hand = (disc[None, :, :] * ability[:, None, :] - diff[None, :, :]).sum(dim=-1).reshape(-1)

    model = TinyBenchmarks2PL(num_items=n_items, num_subjects=n_systems, dims=dims)
    assert model._is_full_grid(subjects, items)
    fast = model.logits(ability, disc, diff, subjects, items)
    model.fast_path = False
    slow = model.logits(ability, disc, diff, subjects, items)
    assert torch.allclose(fast, by_hand, atol=1e-12) and torch.allclose(slow, by_hand, atol=1e-12)

    # any other order, or only some of the pairs, is computed per observation
    model.fast_path = True
    order = torch.randperm(n_systems * n_items, generator=generator)
    for chosen in (order, order[:20], torch.arange(n_systems * n_items - 1)):
        some_subjects, some_items = subjects[chosen], items[chosen]
        assert not model._is_full_grid(some_subjects, some_items)
        got = model.logits(ability, disc, diff, some_subjects, some_items)
        assert torch.allclose(got, by_hand[chosen], atol=1e-12)


def test_fast_path_gives_the_same_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same data and seed, both computations: the fitted parameters agree to rounding."""
    pytest.importorskip("py_irt")
    from efficient_evals.models._pyro_2pl import TinyBenchmarks2PL

    y = simulate_irt(40, 60, dims=2, seed=6).matrix.scores
    fast = fit_2pl(y, 2, epochs=60, seed=7)
    monkeypatch.setattr(TinyBenchmarks2PL, "fast_path", False)
    slow = fit_2pl(y, 2, epochs=60, seed=7)
    for one, other in zip(fast, slow, strict=True):
        assert np.abs(one - other).max() < 1e-4


# ---------------------------------------------------------------- incomplete history


def missing(shape: tuple[int, ...], share: float = 0.2, seed: int = 4) -> np.ndarray:
    """A mask of observed cells with about `share` of them missing."""
    return np.random.default_rng(seed).random(shape) > share


def test_binarise_with_missing_scores() -> None:
    mask = missing(MATRIX.scores.shape)
    junk = np.where(mask, MATRIX.scores, 7)  # unobserved cells hold something that is not a score
    binary, threshold = binarise(junk, mask)
    assert threshold is None and np.array_equal(binary, np.where(mask, MATRIX.scores, 0))

    graded = np.random.default_rng(1).beta(2, 3, size=(40, 200))
    seen = missing(graded.shape)
    responses, threshold = binarise(graded, seen)
    assert threshold is not None
    assert not responses[~seen].any()
    assert np.array_equal(responses[seen], (graded > threshold)[seen])
    # the rule, over each system's observed items only
    grid = np.linspace(0.01, 0.99, 1000)
    means = np.array([graded[i, seen[i]].mean() for i in range(40)])
    gaps = [
        np.mean(np.abs(np.array([(graded[i, seen[i]] > c).mean() for i in range(40)]) - means))
        for c in grid
    ]
    chosen = int(np.argmin(np.abs(grid - threshold)))
    assert gaps[chosen] == pytest.approx(min(gaps), abs=1e-12)
    # a mask with nothing missing changes nothing
    assert binarise(graded, np.ones(graded.shape, dtype=bool))[1] == binarise(graded)[1]
    with pytest.raises(ValueError, match="shape"):
        binarise(graded, seen[:, :5])


def test_prediction_error_with_missing_scores() -> None:
    a, b = TRUE.discrimination, TRUE.difficulty
    scores = TARGETS.scores[:8]
    mask = missing(scores.shape, 0.3)
    even, odd = np.arange(0, 240, 2), np.arange(1, 240, 2)
    by_hand = []
    for i in range(8):
        seen, unseen = even[mask[i, even]], odd[mask[i, odd]]
        theta = TRUE.ability(scores[i, seen], seen)
        by_hand.append(abs(TRUE.probability(theta, unseen).mean() - scores[i, unseen].mean()))
    assert prediction_error(a, b, scores, scores, mask) == pytest.approx(np.mean(by_hand))
    # nothing missing: the same number as without a mask
    full = np.ones(scores.shape, dtype=bool)
    assert prediction_error(a, b, scores, scores, full) == prediction_error(a, b, scores, scores)
    # a system with no score on one half of the items is left out
    partly = mask.copy()
    partly[0, even] = False
    assert prediction_error(a, b, scores, scores, partly) == pytest.approx(np.mean(by_hand[1:]))
    with pytest.raises(ValueError, match="both halves"):
        prediction_error(a, b, scores, scores, np.zeros(scores.shape, dtype=bool))


def test_fitting_with_missing_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    """Complete data takes the matrix computation, incomplete data the per-observation one."""
    pytest.importorskip("py_irt")
    from efficient_evals.models._pyro_2pl import TinyBenchmarks2PL

    paths: list[bool] = []
    check = TinyBenchmarks2PL._is_full_grid

    def recording(self: object, subjects: object, items: object) -> bool:
        paths.append(bool(check(self, subjects, items)))
        return paths[-1]

    monkeypatch.setattr(TinyBenchmarks2PL, "_is_full_grid", recording)
    y = simulate_irt(40, 60, dims=1, seed=2).matrix.scores
    mask = missing(y.shape)

    a, b, theta = fit_2pl(y, 2, mask=mask, epochs=80, seed=5)
    assert a.shape == (60, 2) and b.shape == (60,) and theta.shape == (40, 2)
    assert paths and not any(paths)
    # the unobserved cells play no part: flip every one of them and the fit is the same
    flipped = fit_2pl(np.where(mask, y, 1 - y), 2, mask=mask, epochs=80, seed=5)
    assert np.allclose(a, flipped[0]) and np.allclose(b, flipped[1])

    paths.clear()
    complete = fit_2pl(y, 2, epochs=80, seed=5)
    assert paths and all(paths)
    assert not np.allclose(a, complete[0])  # dropping a fifth of the data does change the fit
    # a mask with nothing missing is the complete fit, on the same computation
    paths.clear()
    same = fit_2pl(y, 2, mask=np.ones(y.shape, dtype=bool), epochs=80, seed=5)
    assert all(paths) and np.allclose(complete[0], same[0]) and np.allclose(complete[1], same[1])

    no_scores = mask.copy()
    no_scores[:, 3] = False
    with pytest.raises(ValueError, match="1 items and 0 systems have no observed response"):
        fit_2pl(y, 2, mask=no_scores, epochs=5)
    with pytest.raises(ValueError, match="0s and 1s"):
        fit_2pl(np.where(mask, y, 7), 2, epochs=5)  # without the mask, the 7s are read as scores
    with pytest.raises(ValueError, match="shape"):
        fit_2pl(y, 2, mask=mask[:, :10], epochs=5)


def test_fit_irt_on_incomplete_history(tmp_path: Path) -> None:
    pytest.importorskip("py_irt")
    small = simulate_irt(40, 60, dims=1, seed=2).matrix
    mask = missing(small.scores.shape)
    partial = ScoreMatrix(small.systems, small.frame, np.where(mask, small.scores, 0), mask)
    assert not partial.complete
    settings = IRTSettings(dims=2, systems=None, epochs=80, cache_dir=str(tmp_path))
    model = irt_for(partial, settings)
    assert model.item_ids == small.frame.item_ids and model.dims == 2
    assert model.info["complete"] is False
    assert model.info["observed"] == pytest.approx(mask.mean())
    assert model.info["validation_error"] > 0
    # the variance of a system's scores is taken over the items it was observed on
    by_hand = np.mean([small.scores[i, mask[i]].var() for i in range(40)])
    assert model.info["score_variance"] == pytest.approx(by_hand)

    # the same scores with other cells observed are a different fit, kept in a different file
    other = missing(small.scores.shape, seed=9)
    again = fit_irt(
        ScoreMatrix(small.systems, small.frame, np.where(mask, small.scores, 0), other), settings
    )
    assert len(list(tmp_path.glob("irt-*.npz"))) == 2
    assert not np.allclose(again.discrimination, model.discrimination)

    # selection and estimation take the model as they do for complete history
    part = IRTAnchors(irt=settings).select(
        partial.frame, 8, history=partial, rng=np.random.default_rng(0)
    )
    assert part.n == 8 and part.meta["irt"] is model
    complete = fit_irt(small, IRTSettings(dims=2, systems=None, epochs=80))
    assert complete.info["complete"] is True and complete.info["observed"] == 1.0


# ---------------------------------------------------------------- selection and estimation are separate


def test_irt_anchors_with_a_plain_mean_and_no_model_at_estimation(
    given_model: list[IRTSettings],
) -> None:
    """The IRT model chooses the items; the estimate is then the mean of their scores, nothing else."""
    selector = {"kind": "anchor_points_irt", "trials": 2, "irt": {"dims": 2}}
    point = build_method(
        {"name": "tiny-mean", "selectors": [selector], "estimator": {"kind": "mean"}}
    )
    forced = build_method(
        {
            "name": "tiny-mean-ci",
            "selectors": [selector],
            "estimator": {"kind": "srs_mean", "interval": "t", "assume_srs": True},
        }
    )
    plan = point.plan(MATRIX.frame, 30, history=HISTORY, rng=np.random.default_rng(4))
    y = TARGETS.values(plan.item_ids)
    results = plan.estimate_many(y)
    assert np.allclose(results.estimate, y.mean(axis=1))  # no weights, no predictions
    assert results.lower is None and results.interval_kind == "none"

    same = forced.plan(MATRIX.frame, 30, history=HISTORY, rng=np.random.default_rng(4))
    assert (
        same.item_ids == plan.item_ids
    )  # the same anchors: the estimator does not affect selection
    with_interval = same.estimate_many(y)
    assert np.allclose(with_interval.estimate, y.mean(axis=1))
    # the interval a simple random sample of 30 of the 240 items would get
    half = stats.t.ppf(0.975, 29) * np.sqrt((1 - 30 / 240) * y.var(axis=1, ddof=1) / 30)
    assert np.allclose(with_interval.upper, np.minimum(y.mean(axis=1) + half, 1.0))
    assert with_interval.interval_kind == "assumed"
    # the plain mean differs from the anchor-weighted one, which uses the cluster shares
    weighted = Method("w", (IRTAnchors(irt={"dims": 2}, trials=2),), WeightedMean()).plan(
        MATRIX.frame, 30, history=HISTORY, rng=np.random.default_rng(4)
    )
    assert weighted.item_ids == plan.item_ids
    assert not np.allclose(weighted.estimate_many(y).estimate, y.mean(axis=1))


def test_which_estimator_goes_with_which_selector(given_model: list[IRTSettings]) -> None:
    """Every selector with every estimator: it either plans and estimates, or refuses when planned.

    This is the table in docs/methods.md. The selector decides which items; the estimator
    decides what is computed from their scores. They are combined freely, within what each
    estimator can justify.
    """
    irt = {"dims": 2}
    selectors = {
        "srs": {"kind": "srs"},
        "bestrand": {"kind": "bestrand", "probes": 3},
        "anchor_points_original": {"kind": "anchor_points_original", "sources": 10},
        "anchor_points_score_vector": {
            "kind": "anchor_points_score_vector",
            "sources": 20,
            "trials": 2,
        },
        "anchor_points_irt": {"kind": "anchor_points_irt", "irt": irt, "trials": 2},
        "ids": {"kind": "ids", "ids": list(MATRIX.frame.item_ids[:25])},
    }
    estimators = {
        "mean": {"kind": "mean"},
        "srs_mean": {"kind": "srs_mean"},
        "srs_mean, assume_srs": {"kind": "srs_mean", "assume_srs": True},
        "weighted_mean": {"kind": "weighted_mean"},
        "p_irt": {"kind": "p_irt", "irt": irt},
        "gp_irt": {"kind": "gp_irt", "irt": irt},
    }
    anchors = {"anchor_points_original", "anchor_points_score_vector", "anchor_points_irt"}
    expected = {
        "mean": set(selectors),  # the plain mean of whatever was chosen
        "srs_mean": {"srs"},  # a design-based interval: only for a simple random sample
        "srs_mean, assume_srs": set(selectors),  # the same formulas, forced; labelled "assumed"
        "weighted_mean": anchors,  # needs the weights an anchor selector records
        "p_irt": set(
            selectors
        ),  # the model predicts the items not chosen, however they were chosen
        "gp_irt": set(selectors),
    }
    for estimator_name, estimator in estimators.items():
        for selector_name, selector in selectors.items():
            method = build_method({"name": "m", "selectors": [selector], "estimator": estimator})
            n = None if selector_name == "ids" else 25
            works = selector_name in expected[estimator_name]
            try:
                plan = method.plan(MATRIX.frame, n, history=HISTORY, rng=np.random.default_rng(0))
            except ValueError as refusal:
                assert not works, f"{selector_name} with {estimator_name} should work: {refusal}"
                assert "cannot handle the selection" in str(refusal)
                continue
            assert works, f"{selector_name} with {estimator_name} should be refused"
            results = plan.estimate_many(TARGETS.values(plan.item_ids))
            assert results.estimate.shape == (30,) and np.isfinite(results.estimate).all()
            kinds = {"srs_mean": "design", "srs_mean, assume_srs": "assumed"}
            assert results.interval_kind == kinds.get(estimator_name, "none")
