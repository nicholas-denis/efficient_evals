"""Anchor points: the clustering, the two selectors, the weighted mean and its forced interval."""

import itertools
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from scipy.cluster.vq import kmeans2

from efficient_evals import Method, build_method
from efficient_evals.data import ItemFrame, ResultCache, ScoreMatrix, SystemKey, simulate_irt
from efficient_evals.data.result_cache import BlockRow
from efficient_evals.estimate import Mean, ScoreTypeError, SRSMean, WeightedMean
from efficient_evals.evaluate import StudyConfig, replay, run_study, summarise
from efficient_evals.evaluate.coverage import as_if_srs_coverage, sufficient
from efficient_evals.select import (
    SRS,
    AnchorPointsOriginal,
    AnchorPointsScoreVector,
    Custom,
    FixedIds,
    Part,
)
from efficient_evals.select.clustering import (
    correlation_features,
    kmeans,
    kmedoids_correlation,
    unique_rows,
)

SIM = simulate_irt(90, 300, seed=4, clusters=6).matrix
HISTORY = SIM.subset(systems=SIM.systems[:60])
TARGETS = SIM.subset(systems=SIM.systems[60:])
BOTH = (AnchorPointsOriginal, AnchorPointsScoreVector)


def matrix(scores: np.ndarray) -> ScoreMatrix:
    """A score matrix [system, item] with made-up names."""
    systems = tuple(SystemKey("p", f"s{i:03d}") for i in range(scores.shape[0]))
    return ScoreMatrix(systems, ItemFrame.of(f"i{j:04d}" for j in range(scores.shape[1])), scores)


def planted(
    sizes: list[int], sources: int, seed: int, *, affine: bool
) -> tuple[ScoreMatrix, np.ndarray]:
    """Graded scores [source, item] where the items of a group share one pattern across sources.

    affine=False  the items of a group have identical scores
    affine=True   each item is its group's pattern rescaled and shifted (correlation 1 with
                  the others of its group, but a different level and spread)
    Returns the matrix and each item's group.
    """
    rng = np.random.default_rng(seed)
    base = rng.random((len(sizes), sources))
    group = np.repeat(np.arange(len(sizes)), sizes)
    scores = base[group]  # [item, source]
    if affine:
        scale = rng.uniform(0.2, 0.5, size=(len(group), 1))
        shift = rng.uniform(0.0, 0.5, size=(len(group), 1))
        scores = scale * scores + shift
    order = rng.permutation(len(group))
    return matrix(np.ascontiguousarray(scores[order].T)), group[order]


def weighted(ids: tuple[str, ...], weights: np.ndarray) -> Custom:
    """A selector returning these items with these weights."""
    return Custom(
        lambda f, n, h, r, e: Part.take_all(
            ids, design="w", pool_size=f.N, meta={"weights": weights}
        )
    )


# ---------------------------------------------------------------- clustering helpers


def test_unique_rows() -> None:
    rows = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    patterns, inverse, counts = unique_rows(rows)
    assert len(patterns) == 2 and sorted(counts.tolist()) == [1, 3]
    assert np.array_equal(patterns[inverse], rows)
    with pytest.raises(ValueError):
        unique_rows(np.empty((0, 3)))


def test_kmeans_recovers_planted_clusters_and_matches_scipy() -> None:
    rng = np.random.default_rng(0)
    centres = rng.normal(scale=10, size=(5, 4))
    group = rng.integers(0, 5, size=400)
    x = centres[group] + rng.normal(scale=0.3, size=(400, 4))
    found, labels, inertia = kmeans(x, 5, np.random.default_rng(1), trials=3)
    # the same partition as the planted one, whatever the numbering
    assert len({(a, b) for a, b in zip(group, labels, strict=True)}) == 5
    assert inertia == pytest.approx(((x - found[labels]) ** 2).sum())
    _, theirs = kmeans2(x, 5, minit="++", seed=3)
    reference = sum(((x[theirs == c] - x[theirs == c].mean(axis=0)) ** 2).sum() for c in range(5))
    assert inertia <= reference * 1.0001


def test_kmeans_with_counts_equals_kmeans_on_repeated_rows() -> None:
    rng = np.random.default_rng(2)
    distinct = np.vstack([rng.normal(loc=c * 8, size=(6, 3)) for c in range(4)])
    counts = rng.integers(1, 6, size=len(distinct))
    repeated = np.repeat(distinct, counts, axis=0)
    _, _, with_counts = kmeans(distinct, 4, np.random.default_rng(0), weights=counts, trials=4)
    _, _, on_repeats = kmeans(repeated, 4, np.random.default_rng(0), trials=4)
    assert with_counts == pytest.approx(on_repeats, rel=1e-9)


def test_kmeans_edges() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(7, 2))
    centres, labels, inertia = kmeans(x, 7, rng)
    assert inertia == pytest.approx(0.0, abs=1e-12) and sorted(labels.tolist()) == list(range(7))
    one, labels, inertia = kmeans(x, 1, rng, weights=np.arange(1.0, 8.0))
    assert np.allclose(one[0], np.average(x, axis=0, weights=np.arange(1.0, 8.0)))
    # repeated points can leave a cluster empty during the iterations; it is refilled
    lumpy = np.vstack([np.zeros((9, 2)), np.ones((1, 2))])
    _, labels, inertia = kmeans(lumpy, 2, np.random.default_rng(5))
    assert len(set(labels.tolist())) == 2 and inertia == pytest.approx(0.0, abs=1e-12)
    for bad in (0, 8):
        with pytest.raises(ValueError, match="cannot form"):
            kmeans(x, bad, rng)
    with pytest.raises(ValueError, match="trials"):
        kmeans(x, 2, rng, trials=0)


def test_correlation_features_reproduce_pearson_correlation() -> None:
    rng = np.random.default_rng(3)
    rows = rng.random((12, 8))
    z = correlation_features(rows)
    assert np.allclose(z @ z.T, np.corrcoef(rows), atol=1e-12)
    assert np.allclose((z**2).sum(axis=1), 1.0)
    # squared Euclidean distance between two rows is 2 (1 - correlation)
    assert ((z[0] - z[5]) ** 2).sum() == pytest.approx(2 * (1 - np.corrcoef(rows)[0, 5]))
    # level and spread do not matter; the sign of the slope does
    same = correlation_features(np.vstack([rows[0], 0.3 * rows[0] + 0.5, -2 * rows[0] + 1]))
    assert same[0] @ same[1] == pytest.approx(1.0) and same[0] @ same[2] == pytest.approx(-1.0)


def test_rows_without_variation_form_their_own_two_groups() -> None:
    rows = np.array(
        [[1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 1, 0]], dtype=float
    )
    z = correlation_features(rows)
    corr = z @ z.T
    assert corr[0, 1] == 1.0 and corr[2, 3] == 1.0  # same kind: perfectly correlated
    assert corr[0, 2] == 0.0 and corr[0, 4] == 0.0 and corr[2, 4] == 0.0  # otherwise unrelated
    assert np.isfinite(z).all()


def test_kmedoids_reaches_the_exhaustive_optimum_on_a_small_case() -> None:
    rng = np.random.default_rng(1)
    z = correlation_features(rng.random((13, 6)))
    distance = 1 - z @ z.T
    optimum = min(
        distance[:, list(c)].min(axis=1).mean() for c in itertools.combinations(range(13), 3)
    )
    medoids, labels, loss = kmedoids_correlation(z, 3, np.random.default_rng(0), trials=20)
    assert loss == pytest.approx(optimum, abs=1e-12)
    # what it reports is the objective of k-medoids on 1 - correlation, for its own medoids
    assert loss == pytest.approx(distance[:, medoids].min(axis=1).mean())
    assert np.array_equal(labels, distance[:, medoids].argmin(axis=1))
    # one run from one random start is already a swap-local optimum: no single swap helps
    medoids, _, loss = kmedoids_correlation(z, 3, np.random.default_rng(7))
    for out, new in itertools.product(range(3), range(13)):
        if new not in medoids:
            trial = medoids.copy()
            trial[out] = new
            assert distance[:, trial].min(axis=1).mean() >= loss - 1e-12


def test_kmedoids_weights_edges_and_errors() -> None:
    rng = np.random.default_rng(4)
    distinct = correlation_features(rng.random((30, 12)))
    counts = rng.integers(1, 5, size=30)
    repeated = np.repeat(distinct, counts, axis=0)
    best_counts = min(
        kmedoids_correlation(distinct, 6, np.random.default_rng(s), weights=counts)[2]
        for s in range(6)
    )
    best_repeats = min(
        kmedoids_correlation(repeated, 6, np.random.default_rng(s))[2] for s in range(6)
    )
    assert best_counts == pytest.approx(best_repeats, abs=0.01)
    random_medoids = rng.choice(30, 6, replace=False)
    random_loss = np.average(
        (1 - distinct @ distinct[random_medoids].T).min(axis=1), weights=counts
    )
    assert best_counts < random_loss

    everything, labels, loss = kmedoids_correlation(distinct, 30, rng)
    assert sorted(everything.tolist()) == list(range(30)) and loss == pytest.approx(0.0, abs=1e-12)
    single, labels, _ = kmedoids_correlation(distinct, 1, rng)
    assert len(single) == 1 and set(labels.tolist()) == {0}
    for bad in (0, 31):
        with pytest.raises(ValueError, match="cannot choose"):
            kmedoids_correlation(distinct, bad, rng)
    with pytest.raises(ValueError, match="trials"):
        kmedoids_correlation(distinct, 3, rng, trials=0)


# ---------------------------------------------------------------- the two selectors


@pytest.mark.parametrize("selector", BOTH)
def test_one_anchor_per_planted_group_weighted_by_its_size(selector: type) -> None:
    sizes = [10, 20, 30, 40]
    history, group = planted(sizes, sources=12, seed=1, affine=False)
    part = selector(sources=None).select(
        history.frame, 4, history=history, rng=np.random.default_rng(0)
    )
    chosen = history.frame.positions(part.item_ids)
    assert sorted(group[chosen].tolist()) == [0, 1, 2, 3]  # one from each group
    weights = part.meta["weights"]
    assert weights.sum() == pytest.approx(1.0)
    assert weights[np.argsort(group[chosen])] == pytest.approx(np.array(sizes) / 100)
    assert part.kind == "take_all" and part.pool_size == 100 and part.meta["distinct_patterns"] == 4


def test_the_original_groups_items_that_move_together_whatever_their_level() -> None:
    """Items that are rescaled, shifted copies of one pattern have correlation 1."""
    sizes = [15, 25, 60]
    history, group = planted(sizes, sources=20, seed=2, affine=True)
    part = AnchorPointsOriginal(sources=None, trials=5).select(
        history.frame, 3, history=history, rng=np.random.default_rng(0)
    )
    chosen = history.frame.positions(part.item_ids)
    assert sorted(group[chosen].tolist()) == [0, 1, 2] and part.meta["loss"] == pytest.approx(
        0.0, abs=1e-9
    )
    assert part.meta["weights"][np.argsort(group[chosen])] == pytest.approx(np.array(sizes) / 100)
    # the raw score vectors of a group differ in level, so the Euclidean version need not agree
    other = AnchorPointsScoreVector(sources=None).select(
        history.frame, 3, history=history, rng=np.random.default_rng(0)
    )
    assert other.meta["inertia"] > 1e-4


def test_the_original_follows_the_official_recipe_step_by_step() -> None:
    """Correlate items across the sources; anchors are medoids of 1 - correlation; each item
    goes to the anchor it is most correlated with; weights are cluster shares."""
    rng = np.random.default_rng(6)
    history = matrix(rng.random((25, 120)))  # graded scores: no ties, no constant items
    selector = AnchorPointsOriginal(sources=10)
    part = selector.select(history.frame, 8, history=history, rng=np.random.default_rng(3))
    sources = np.sort(np.random.default_rng(3).choice(25, size=10, replace=False))  # the same draw
    corr = np.corrcoef(history.scores[sources], rowvar=False)  # items x items, as the official code
    anchors = history.frame.positions(part.item_ids)
    nearest = np.argmax(corr[anchors, :], axis=0)
    assert part.meta["weights"] == pytest.approx(np.bincount(nearest, minlength=8) / 120)
    assert part.meta["loss"] == pytest.approx(float(np.mean(1 - corr[anchors, :].max(axis=0))))
    assert part.meta["sources"] == 10 and part.design == "anchor_points_original"
    # and the anchors are good medoids: far better than random items on the same objective
    random_loss = np.mean(
        [
            np.mean(1 - corr[np.random.default_rng(s).choice(120, 8, replace=False), :].max(axis=0))
            for s in range(20)
        ]
    )
    assert part.meta["loss"] < random_loss


def test_the_score_vector_version_follows_tinybenchmarks_step_by_step() -> None:
    """k-means on the raw score vectors; the anchor is the item nearest each centre; the weight
    is the share of items in that k-means cluster."""
    rng = np.random.default_rng(8)
    centres = rng.random((5, 30))
    group = np.repeat(np.arange(5), [10, 15, 20, 25, 30])
    items = np.clip(centres[group] + rng.normal(scale=0.01, size=(100, 30)), 0, 1)
    history = matrix(np.ascontiguousarray(items.T))
    part = AnchorPointsScoreVector(sources=None, trials=5).select(
        history.frame, 5, history=history, rng=np.random.default_rng(0)
    )
    anchors = history.frame.positions(part.item_ids)
    assert (
        sorted(group[anchors].tolist()) == [0, 1, 2, 3, 4]
        and part.design == "anchor_points_score_vector"
    )
    for anchor, weight in zip(anchors, part.meta["weights"], strict=True):
        members = np.flatnonzero(group == group[anchor])
        centre = items[members].mean(axis=0)  # the k-means centre of a well-separated cluster
        assert anchor == members[np.argmin(((items[members] - centre) ** 2).sum(axis=1))]
        assert weight == pytest.approx(len(members) / 100)
    assert part.meta["inertia"] == pytest.approx(
        sum(((items[group == g] - items[group == g].mean(axis=0)) ** 2).sum() for g in range(5))
        / 100
    )


@pytest.mark.parametrize("selector", BOTH)
def test_more_anchors_than_distinct_patterns(selector: type) -> None:
    """With few binary sources many items look identical; extra anchors are spread by size."""
    history = HISTORY
    part = selector(sources=4).select(
        history.frame, 60, history=history, rng=np.random.default_rng(2)
    )
    sources = np.sort(np.random.default_rng(2).choice(history.n_systems, size=4, replace=False))
    patterns, inverse, counts = unique_rows(np.asarray(history.scores[sources], dtype=float).T)
    assert part.meta["distinct_patterns"] == len(patterns) <= 16 < 60
    assert part.n == 60 and len(set(part.item_ids)) == 60
    anchors = history.frame.positions(part.item_ids)
    weights = part.meta["weights"]
    assert weights.sum() == pytest.approx(1.0) and (weights > 0).all()
    for p in range(len(patterns)):  # the anchors of a pattern share that pattern's weight equally
        mine = weights[inverse[anchors] == p]
        assert len(mine) >= 1 and mine.sum() == pytest.approx(counts[p] / history.frame.N)
        assert np.allclose(mine, mine[0])
    held = np.bincount(inverse[anchors], minlength=len(patterns))
    assert (held <= counts).all()
    big, small = int(np.argmax(counts)), int(np.argmin(counts))
    assert held[big] >= held[small]

    everything = selector(sources=4).select(
        history.frame, history.frame.N, history=history, rng=np.random.default_rng(2)
    )
    assert set(everything.item_ids) == set(history.frame.item_ids)
    assert everything.meta["weights"] == pytest.approx(
        np.full(history.frame.N, 1 / history.frame.N)
    )


@pytest.mark.parametrize("selector", BOTH)
def test_selection_is_seeded_and_respects_exclude(selector: type) -> None:
    def run(seed: int, **kwargs: object) -> Part:
        return selector(sources=20).select(
            SIM.frame, 25, history=HISTORY, rng=np.random.default_rng(seed), **kwargs
        )

    assert run(0).item_ids == run(0).item_ids and run(0).item_ids != run(1).item_ids
    assert np.array_equal(run(0).meta["weights"], run(0).meta["weights"])
    part = run(0)
    assert part.n == 25 and len(set(part.item_ids)) == 25 and part.meta["sources"] == 20
    assert (
        part.meta["weights"].sum() == pytest.approx(1.0)
        and not part.meta["weights"].flags.writeable
    )

    taken = frozenset(SIM.frame.item_ids[:200])
    rest = run(0, exclude=taken)
    assert not set(rest.item_ids) & taken and rest.pool_size == 100
    assert rest.meta["weights"].sum() == pytest.approx(1.0)  # shares of the 100 items left
    assert (
        selector(sources=None)
        .select(SIM.frame, 10, history=HISTORY, rng=np.random.default_rng(0))
        .meta["sources"]
        == HISTORY.n_systems
    )


@pytest.mark.parametrize("selector", BOTH)
def test_selector_errors(selector: type) -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="past systems"):
        selector().select(SIM.frame, 10, history=None, rng=rng)
    with pytest.raises(ValueError, match="number of items"):
        selector().select(SIM.frame, None, history=HISTORY, rng=rng)
    with pytest.raises(ValueError, match="cannot choose 301"):
        selector().select(SIM.frame, 301, history=HISTORY, rng=rng)
    mask = np.ones(HISTORY.scores.shape, dtype=bool)
    mask[0, 0] = False
    holey = ScoreMatrix(HISTORY.systems, HISTORY.frame, HISTORY.scores, mask)
    with pytest.raises(ValueError, match="every item"):
        selector().select(SIM.frame, 10, history=holey, rng=rng)
    with pytest.raises(ValueError, match="trials"):
        selector(trials=0)
    with pytest.raises(ValueError, match="needs the results of past systems"):
        Method("a", (selector(),), WeightedMean()).plan(SIM.frame, 10, rng=rng)


def test_a_correlation_needs_two_sources() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        AnchorPointsOriginal(sources=1)
    lone = HISTORY.subset(systems=HISTORY.systems[:1])
    with pytest.raises(ValueError, match="at least 2"):
        AnchorPointsOriginal(sources=None).select(
            SIM.frame, 5, history=lone, rng=np.random.default_rng(0)
        )
    assert (
        AnchorPointsScoreVector(sources=1)
        .select(SIM.frame, 2, history=HISTORY, rng=np.random.default_rng(0))
        .n
        == 2
    )  # one source: two patterns (right, wrong), still usable


def test_both_versions_from_config() -> None:
    for kind, design in (
        ("anchor_points_original", "anchor_points_original"),
        ("anchor_points_score_vector", "anchor_points_score_vector"),
    ):
        method = build_method(
            {
                "name": kind,
                "selectors": [{"kind": kind, "sources": 15, "trials": 2}],
                "estimator": {"kind": "weighted_mean", "assume_srs": True, "interval": "z"},
            }
        )
        plan = method.plan(SIM.frame, 20, history=HISTORY, rng=np.random.default_rng(0))
        assert (
            plan.selection.parts[0].design == design
            and plan.selection.parts[0].meta["sources"] == 15
        )
        result = plan.estimate(TARGETS.values(plan.item_ids, [TARGETS.systems[0]])[0])
        assert result.interval_kind == "assumed" and result.details["interval"] == "z"


# ---------------------------------------------------------------- the weighted mean


def test_weighted_mean_is_a_point_estimate_by_default() -> None:
    ids = SIM.frame.item_ids[:4]
    weights = np.array([0.4, 0.3, 0.2, 0.1])
    plan = Method("w", (weighted(ids, weights),), WeightedMean()).plan(SIM.frame)
    y = np.array([1.0, 0.0, 1.0, 1.0])
    result = plan.estimate(y)
    assert result.estimate == pytest.approx(0.7) and result.interval is None
    assert result.interval_kind == "none" and result.se is None
    assert (
        result.details["effective_n"] == pytest.approx(1 / 0.30) and result.details["design"] == "w"
    )
    many = plan.estimate_many(np.vstack([y, 1 - y]))
    assert many.estimate == pytest.approx([0.7, 0.3]) and many.result(0) == result


def test_forced_interval_formula() -> None:
    ids = SIM.frame.item_ids[:5]
    w = np.array([0.35, 0.25, 0.2, 0.15, 0.05])
    y = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
    big_n = SIM.frame.N
    result = (
        Method("w", (weighted(ids, w),), WeightedMean(assume_srs=True)).plan(SIM.frame).estimate(y)
    )
    estimate = float(w @ y)
    variance = 5 / 4 * float(w @ (y - estimate) ** 2)
    se = np.sqrt(variance * (w**2).sum() * (1 - 5 / big_n))
    half = stats.t.ppf(0.975, 4) * se
    assert result.estimate == pytest.approx(estimate) and result.se == pytest.approx(se)
    assert result.interval == pytest.approx((max(estimate - half, 0), min(estimate + half, 1)))
    assert result.interval_kind == "assumed" and result.level == 0.95
    assert result.details["assumed_srs"] is True and result.details["interval"] == "t"

    no_fpc = (
        Method("w", (weighted(ids, w),), WeightedMean(assume_srs=True, fpc=False))
        .plan(SIM.frame)
        .estimate(y)
    )
    assert no_fpc.se == pytest.approx(np.sqrt(variance * (w**2).sum()))
    z = (
        Method("w", (weighted(ids, w),), WeightedMean(assume_srs=True, interval="z"))
        .plan(SIM.frame)
        .estimate(y)
    )
    assert (
        z.se == pytest.approx(se)
        and z.interval[1] - z.interval[0] < result.interval[1] - result.interval[0]
    )


@pytest.mark.parametrize("interval", ["t", "z"])
def test_with_equal_weights_the_forced_interval_is_the_srs_interval(interval: str) -> None:
    ids = SIM.frame.item_ids[40:70]
    y = SIM.values(ids, [SIM.systems[3]])[0]
    forced = Method(
        "w", (weighted(ids, np.full(30, 1 / 30)),), WeightedMean(assume_srs=True, interval=interval)
    )
    as_srs = Method("s", (FixedIds(ids),), SRSMean(assume_srs=True, interval=interval))
    a = forced.plan(SIM.frame).estimate(y)
    b = as_srs.plan(SIM.frame).estimate(y)
    assert a.estimate == pytest.approx(b.estimate) and a.se == pytest.approx(b.se)
    assert a.interval == pytest.approx(b.interval)
    assert a.details["effective_n"] == pytest.approx(30)


def test_weighted_mean_refuses_what_it_cannot_handle() -> None:
    ids = SIM.frame.item_ids[:3]
    with pytest.raises(ValueError, match="cannot handle"):  # no weights recorded
        Method("m", (FixedIds(ids),), WeightedMean()).plan(SIM.frame)
    with pytest.raises(ValueError, match="cannot handle"):  # two parts
        Method("m", (weighted(ids, np.full(3, 1 / 3)), SRS()), WeightedMean()).plan(
            SIM.frame, [None, 5], rng=np.random.default_rng(0)
        )
    with pytest.raises(ValueError, match="sum to 1"):
        Method("m", (weighted(ids, np.array([0.5, 0.2, 0.2])),), WeightedMean()).plan(SIM.frame)
    with pytest.raises(ValueError, match="sum to 1"):
        Method("m", (weighted(ids, np.array([1.2, -0.1, -0.1])),), WeightedMean()).plan(SIM.frame)
    with pytest.raises(ValueError, match="at least 2"):
        Method("m", (weighted(ids[:1], np.array([1.0])),), WeightedMean(assume_srs=True)).plan(
            SIM.frame
        )
    with pytest.raises(ValueError, match="'t' or 'z'"):
        WeightedMean(interval="exact")  # type: ignore[arg-type]
    # the plain mean and the as-if-SRS mean still accept anchors, ignoring the weights
    assert Mean().supports(
        Method("m", (weighted(ids, np.full(3, 1 / 3)),), Mean()).plan(SIM.frame).selection
    )


# ---------------------------------------------------------------- replay


@pytest.mark.parametrize("selector", BOTH)
def test_replay_of_anchor_points_with_the_forced_interval(selector: type) -> None:
    method = Method("anchors", (selector(sources=20),), WeightedMean(assume_srs=True))
    out = replay(method, TARGETS, [30], history=HISTORY, replications=15, seed=1)
    (row,) = summarise(out)
    assert out.interval_kind == "assumed" and out.se is not None and out.binary
    assert 0 < row.rmse < 0.2 and 0 <= row.coverage <= 1 and -1 <= row.tau <= 1
    # the interval can be rebuilt afterwards from the stored standard errors (t and z only)
    rebuilt = as_if_srs_coverage(out, 0, interval="t")
    assert rebuilt.coverage == pytest.approx(out.covered[0].mean(), abs=2e-3)
    assert sufficient(out, 0).successes is None
    assert as_if_srs_coverage(out, 0, interval="z").width < rebuilt.width
    with pytest.raises(ScoreTypeError):
        as_if_srs_coverage(out, 0, interval="exact")

    plain = replay(
        Method("a", (selector(sources=20),), WeightedMean()),
        TARGETS,
        [30],
        history=HISTORY,
        replications=3,
    )
    assert plain.covered is None and plain.se is None
    with pytest.raises(ValueError, match="no standard errors"):
        sufficient(plain, 0)


def test_a_method_can_have_its_own_number_of_replications(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path / "cache")
    cache.add_block(
        "quiz",
        {"harness": "sim"},
        [BlockRow(s) for s in SIM.systems],
        SIM.frame.item_ids,
        SIM.scores,
    )
    cache.close()
    config = {
        "cache_dir": str(tmp_path / "cache"),
        "tasks": [{"task": "quiz"}],
        "budgets": [20],
        "replications": 30,
        "methods": [
            {"name": "srs", "selectors": [{"kind": "srs"}], "estimator": {"kind": "srs_mean"}},
            {
                "name": "anchors",
                "replications": 4,
                "selectors": [{"kind": "anchor_points_score_vector", "sources": 10, "trials": 1}],
                "estimator": {"kind": "weighted_mean", "assume_srs": True},
            },
        ],
    }
    (result,) = run_study(StudyConfig.model_validate(config))
    assert {r.method: r.replications for r in result.summaries} == {"srs": 30, "anchors": 4}
    config["methods"][1]["replications"] = 0
    with pytest.raises(ValueError, match="at least 1"):
        StudyConfig.model_validate(config)
