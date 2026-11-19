"""Step 1: frame, score matrix, splits, simulated data, parts, selections, methods, registry."""

from pathlib import Path

import numpy as np
import pytest

from efficient_evals import Method, build_method
from efficient_evals.data import (
    ItemFrame,
    ResultCache,
    ScoreMatrix,
    SystemKey,
    load_scores,
    simulate_irt,
    split_systems,
)
from efficient_evals.data.result_cache import BlockRow
from efficient_evals.estimate import Mean, Result
from efficient_evals.select import Custom, FixedIds, Part, Selection

CTX = {"harness": "h1"}


def srs_part(frame, n, history, rng, exclude):  # type: ignore[no-untyped-def]
    """A simple random sample of the items not yet taken, written as a custom selector."""
    pool = [i for i in frame.item_ids if i not in exclude]
    chosen = rng.choice(len(pool), size=n, replace=False)
    return Part.probability(
        [pool[j] for j in chosen], n / len(pool), design="srs", pool_size=len(pool)
    )


def first_items(frame, n, history, rng, exclude):  # type: ignore[no-untyped-def]
    return frame.item_ids[:n]


# ---------------------------------------------------------------- frame and matrix


def test_frame_positions_and_hash() -> None:
    frame = ItemFrame.of(["a", "b", "c"])
    assert frame.N == 3 and "b" in frame and "z" not in frame
    assert frame.positions(["c", "a"]).tolist() == [2, 0]
    assert frame.frame_hash != ItemFrame.of(["a", "c", "b"]).frame_hash
    with pytest.raises(KeyError, match="'z'"):
        frame.positions(["z"])
    with pytest.raises(ValueError, match="unique"):
        ItemFrame.of(["a", "a"])


def test_matrix_truth_values_and_subset() -> None:
    sim = simulate_irt(20, 300, seed=1)
    m = sim.matrix
    assert m.scores.dtype == np.uint8 and m.complete
    assert np.allclose(m.truth(), m.scores.mean(axis=1))
    assert m.truth() is m.truth() and not m.truth().flags.writeable  # computed once, read-only
    calls = []
    assert m.cached("k", lambda: calls.append(1) or [1]) is m.cached(
        "k", lambda: calls.append(1) or [2]
    )
    assert calls == [1]  # the second request reused the first result
    ids = [m.frame.item_ids[j] for j in (7, 3, 250)]
    assert np.array_equal(m.values(ids, [m.systems[4]])[0], m.scores[4, [7, 3, 250]])
    sub = m.subset(systems=m.systems[5:8], item_ids=ids)
    assert sub.scores.shape == (3, 3) and sub.frame.item_ids == tuple(ids)

    mask = np.ones(m.scores.shape, dtype=bool)
    mask[0, :100] = False
    partial = ScoreMatrix(m.systems, m.frame, m.scores, mask)
    assert partial.truth()[0] == pytest.approx(m.scores[0, 100:].mean())
    assert np.isnan(partial.values([m.frame.item_ids[0]], [m.systems[0]])[0, 0])


def test_load_scores_from_cache_applies_loading_rules(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path)
    systems = [SystemKey("p", f"m{i}") for i in range(4)]
    scores = np.array([[1, 0, 1], [0, 0, 0], [1, 1, 1], [0, 1, 1]], dtype=np.uint8)
    mask = np.ones((4, 3), dtype=bool)
    mask[3, 0] = False  # m3 is incomplete; m1 scored 0 everywhere (a failed run)
    cache.add_block("t", CTX, [BlockRow(s) for s in systems], ["i1", "i2", "i3"], scores, mask)

    m = load_scores(cache, "t", CTX)
    assert m.systems == (systems[0], systems[2]) and m.mask is None
    assert m.frame.item_ids == ("i1", "i2", "i3") and m.scores.dtype == np.uint8
    assert m.truth().tolist() == pytest.approx([2 / 3, 1.0])

    everything = load_scores(cache, "t", CTX, complete_only=False, drop_failed=False)
    assert everything.n_systems == 4 and not everything.complete

    live = SystemKey("p", "live")
    cache.put("t", live, {"i1": 1.0, "i2": 0.5, "i3": 0.0}, CTX)
    mixed = load_scores(cache, "t", CTX)  # a block plus single results
    assert live in mixed.systems
    assert mixed.values(["i2"], [live])[0, 0] == 0.5
    with pytest.raises(KeyError):
        load_scores(cache, "t", {"harness": "other"})
    cache.close()


def test_system_metadata_round_trip(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path)
    a, b = SystemKey("p", "a"), SystemKey("p", "b")
    cache.set_system_meta({a: {"date": "2024-01-01"}})
    cache.set_system_meta({a: {"family": "x"}, b: {"date": "2025-01-01"}})
    assert cache.system_meta([a]) == {a: {"date": "2024-01-01", "family": "x"}}
    assert set(cache.system_meta()) == {a, b}
    cache.close()


# ---------------------------------------------------------------- splits


def test_splits_are_disjoint_cover_and_repeat() -> None:
    systems = [SystemKey("p", f"m{i:02d}") for i in range(20)]
    s1 = split_systems(systems, targets=0.25, seed=3)
    assert len(s1.targets) == 5 and not set(s1.history) & set(s1.targets)
    assert set(s1.history) | set(s1.targets) == set(systems)
    assert s1 == split_systems(systems, targets=0.25, seed=3)
    assert s1.targets != split_systems(systems, targets=0.25, seed=4).targets

    meta = {s: {"date": f"2024-01-{i + 1:02d}"} for i, s in enumerate(systems[:18])}
    chrono = split_systems(systems, kind="chronological", targets=4, meta=meta)
    assert chrono.targets == tuple(systems[14:18]) and chrono.dropped == tuple(systems[18:])
    newest_history = max(meta[s]["date"] for s in chrono.history)
    assert newest_history < min(meta[s]["date"] for s in chrono.targets)

    truth = np.linspace(0.2, 0.9, 20)
    top = split_systems(systems, kind="top_score", targets=3, truth=truth)
    assert top.targets == tuple(systems[17:])
    with pytest.raises(ValueError):
        split_systems(systems, targets=20)


# ---------------------------------------------------------------- parts and selections


def test_part_validation() -> None:
    with pytest.raises(ValueError, match="probability 1"):
        Part(("a",), "take_all", np.array([0.5]), "x", 10)
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        Part.probability(["a"], 0.0, design="srs", pool_size=10)
    with pytest.raises(ValueError, match="unique"):
        Part.take_all(["a", "a"], design="ids", pool_size=10)
    with pytest.raises(ValueError, match="pool_size"):
        Part.take_all(["a", "b"], design="ids", pool_size=1)


def test_mixed_selection_probabilities_and_coverage() -> None:
    """80 take-all items followed by a random sample of 20 from the 920 left."""
    frame = ItemFrame.of(f"i{j}" for j in range(1000))
    anchors = Part.take_all(frame.item_ids[:80], design="anchors", pool_size=1000)
    audit = Part.probability(frame.item_ids[500:520], 20 / 920, design="srs", pool_size=920)
    sel = Selection((anchors, audit), frame.N)
    sel.check_frame(frame)

    assert sel.n == 100 and sel.covered
    assert np.all(sel.pi[:80] == 1.0) and np.allclose(sel.pi[80:], 20 / 920)
    assert sel.part_index.tolist() == [0] * 80 + [1] * 20
    # every item left by the anchors could be drawn: weights 1/pi recover N
    assert (1 / sel.pi).sum() == pytest.approx(frame.N)

    assert not Selection((anchors,), frame.N).covered  # take-all only: no design-based interval
    assert Selection((Part.take_all(frame.item_ids, design="all", pool_size=1000),), 1000).covered
    partial_pool = Part.probability(frame.item_ids[500:520], 0.2, design="srs", pool_size=100)
    assert not Selection((anchors, partial_pool), frame.N).covered  # pool misses some items
    with pytest.raises(ValueError, match="one part only"):
        Selection((anchors, Part.take_all(["i0"], design="ids", pool_size=920)), frame.N)
    with pytest.raises(ValueError, match="were left"):
        Selection((anchors, Part.probability(["i99"], 0.1, design="srs", pool_size=1000)), 1000)


# ---------------------------------------------------------------- methods


def test_fixed_ids_method_gives_point_estimate() -> None:
    sim = simulate_irt(5, 50, seed=0)
    frame = sim.matrix.frame
    ids = frame.item_ids[10:20]
    plan = Method("fixed", (FixedIds(ids),), Mean()).plan(frame)
    assert plan.item_ids == ids and plan.selection.parts[0].kind == "take_all"

    y = sim.matrix.values(plan.item_ids, [sim.matrix.systems[0]])[0]
    result = plan.estimate(y)
    assert isinstance(result, Result)
    assert result.estimate == pytest.approx(y.mean()) and result.method == "fixed"
    assert result.interval is None and result.interval_kind == "none"
    assert (result.n, result.N) == (10, 50)

    with pytest.raises(ValueError, match="expected 10 scores"):
        plan.estimate(y[:5])
    with pytest.raises(ValueError, match="no score"):
        plan.estimate(np.where(np.arange(10) == 0, np.nan, y))
    with pytest.raises(KeyError):
        Method("bad", (FixedIds(["nope"]),), Mean()).plan(frame)
    with pytest.raises(ValueError, match="asked for 3"):
        Method("fixed", (FixedIds(ids),), Mean()).plan(frame, 3)


def test_custom_selector_seed_and_pairing_rule() -> None:
    sim = simulate_irt(5, 200, seed=0)
    frame = sim.matrix.frame
    srs = Method("srs-custom", (Custom(srs_part, design="srs"),), Mean())
    p1 = srs.plan(frame, 25, rng=np.random.default_rng(7))
    p2 = srs.plan(frame, 25, rng=np.random.default_rng(7))
    assert p1.item_ids == p2.item_ids and p1.selection.covered
    assert np.allclose(p1.selection.pi, 25 / 200)

    # the second selector never sees the first one's items; Mean refuses the mixed selection
    selectors = (FixedIds(frame.item_ids[:30]), Custom(srs_part))
    mixed = Method("mixed", selectors, Mean())
    with pytest.raises(ValueError, match="cannot handle"):
        mixed.plan(frame, [None, 10], rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="one size per selector"):
        mixed.plan(frame, 10)

    class TakesAnything:
        def supports(self, selection: Selection) -> bool:
            return True

        def fit(self, selection, frame, *, history):  # type: ignore[no-untyped-def]
            return Mean().fit(selection, frame, history=history)

    plan = Method("mixed", selectors, TakesAnything()).plan(
        frame, [None, 10], rng=np.random.default_rng(0)
    )
    sel = plan.selection
    assert sel.n == 40 and sel.covered
    assert not set(sel.parts[0].item_ids) & set(sel.parts[1].item_ids)
    assert np.allclose(sel.parts[1].pi, 10 / 170) and sel.parts[1].pool_size == 170


def test_history_is_required_and_checked() -> None:
    sim = simulate_irt(5, 40, seed=0)
    frame = sim.matrix.frame
    needs = Method("h", (Custom(first_items, needs_history=True),), Mean())
    with pytest.raises(ValueError, match="needs the results of past systems"):
        needs.plan(frame, 5)
    assert needs.plan(frame, 5, history=sim.matrix).selection.n == 5
    other = simulate_irt(5, 41, seed=0).matrix
    with pytest.raises(ValueError, match="same item frame"):
        needs.plan(frame, 5, history=other)


def test_build_method_from_config() -> None:
    frame = ItemFrame.of(["a", "b", "c", "d"])
    method = build_method(
        {
            "name": "pick",
            "selectors": [{"kind": "ids", "ids": ["b", "d"]}],
            "estimator": {"kind": "mean"},
        }
    )
    assert method.plan(frame).estimate([1.0, 0.0]).estimate == 0.5
    with pytest.raises(ValueError, match="unknown selector kind"):
        build_method({"name": "x", "selectors": [{"kind": "nope"}]})
    with pytest.raises(ValueError, match="unknown keys"):
        build_method({"name": "x", "selectors": [], "extra": 1})


def test_simulation_is_seeded_and_plausible() -> None:
    a, b = simulate_irt(200, 400, seed=5), simulate_irt(200, 400, seed=5)
    assert np.array_equal(a.matrix.scores, b.matrix.scores)
    assert np.abs(a.matrix.truth() - a.probability.mean(axis=1)).max() < 0.1
    # abler systems score higher
    assert np.corrcoef(a.ability[:, 0], a.matrix.truth())[0, 1] > 0.9
    assert simulate_irt(50, 300, dims=3, clusters=6, seed=1).discrimination.shape == (300, 3)
