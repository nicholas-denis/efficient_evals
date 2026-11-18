"""Focus: drawing history systems mostly from around a place in the ranking. Default: off."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from efficient_evals import build_method
from efficient_evals.data import Focus, ScoreMatrix, draw_systems, simulate_irt
from efficient_evals.data.focus import percentiles
from efficient_evals.models import IRTSettings
from efficient_evals.models.irt import _training_rows
from efficient_evals.select import AnchorPointsScoreVector, BestRand
from efficient_evals.select.bestrand import choose_probes

SIM = simulate_irt(200, 150, seed=13)
HISTORY = SIM.matrix
RANK = percentiles(HISTORY.truth())  # 0 = lowest-scoring system, 1 = highest
TOP = Focus(at=1.0, width=0.15, floor=0.1)


def test_focus_weights() -> None:
    assert Focus(at=0.9) == Focus(0.9, 0.15, 0.1)  # the defaults
    assert Focus.of({"at": 0.5, "width": 0.2, "floor": 0.3}) == Focus(0.5, 0.2, 0.3)
    assert Focus.of(None) is None and Focus.of(TOP) is TOP
    r = np.array([0.0, 0.7, 0.85, 1.0])
    by_hand = 0.1 + 0.9 * np.exp(-0.5 * ((r - 1.0) / 0.15) ** 2)
    assert np.allclose(TOP.weights_at(r), by_hand)
    assert TOP.weights_at(1.0) == pytest.approx(1.0) and TOP.weights_at(0.0) == pytest.approx(
        0.1, abs=1e-6
    )
    # floor 1: every system weighs the same; floor 0: far systems weigh next to nothing, never zero
    assert np.allclose(Focus(0.5, floor=1.0).weights_at(r), 1.0)
    assert 0 < Focus(1.0, width=0.01, floor=0.0).weights_at(0.0) < 1e-9
    # from scores: the weight follows the rank of the score, not its size
    scores = np.array([0.30, 0.90, 0.31, 0.95])
    assert percentiles(scores).tolist() == [0.0, 2 / 3, 1 / 3, 1.0]
    assert np.allclose(TOP.weights(scores), TOP.weights_at([0.0, 2 / 3, 1 / 3, 1.0]))
    assert percentiles([0.4]).tolist() == [1.0]
    for bad in (
        {"at": 1.2},
        {"at": -0.1},
        {"at": 0.5, "width": 0},
        {"at": 0.5, "floor": 1.5},
        {"at": 0.5, "wide": 1},
    ):
        with pytest.raises((ValueError, TypeError)):
            Focus.of(bad)


def test_a_focused_draw_leans_towards_the_place_named_but_excludes_nobody() -> None:
    plain = draw_systems(HISTORY, 40, np.random.default_rng(1))
    assert (
        plain.tolist()
        == np.sort(np.random.default_rng(1).choice(200, size=40, replace=False)).tolist()
    )
    seen: set[int] = set()
    means = []
    for seed in range(200):
        rows = draw_systems(HISTORY, 40, np.random.default_rng(seed), focus=TOP)
        assert len(set(rows.tolist())) == 40 and rows.tolist() == sorted(rows.tolist())
        seen.update(rows.tolist())
        means.append(RANK[rows].mean())
    assert np.mean(means) > 0.70  # an even draw averages 0.5
    assert len(seen) == 200  # every system is drawn sooner or later: the floor keeps all of them in
    middle = [
        RANK[draw_systems(HISTORY, 40, np.random.default_rng(s), focus=Focus(0.5, 0.1, 0.05))].std()
        for s in range(50)
    ]
    even = [RANK[draw_systems(HISTORY, 40, np.random.default_rng(s))].std() for s in range(50)]
    assert np.mean(middle) < 0.75 * np.mean(even)  # gathered around the middle

    # asking for everything returns everything, focus or not
    assert draw_systems(HISTORY, None, np.random.default_rng(0), focus=TOP).tolist() == list(
        range(200)
    )
    # the ranking can be supplied (a suite ranks by the mean over its tasks)
    reversed_rank = draw_systems(
        HISTORY, 40, np.random.default_rng(0), focus=TOP, scores=-HISTORY.truth()
    )
    assert RANK[reversed_rank].mean() < 0.4

    # preferred systems are always in; the focus weights the others
    marked = ScoreMatrix(HISTORY.systems, HISTORY.frame, HISTORY.scores)
    lowest = [HISTORY.systems[i] for i in np.argsort(HISTORY.truth())[:3]]
    marked.prefer(lowest)
    rows = draw_systems(marked, 40, np.random.default_rng(0), focus=TOP)
    assert set(marked.rows(lowest).tolist()) <= set(rows.tolist()) and RANK[rows].mean() > 0.6


def test_irt_settings_carry_a_focus() -> None:
    settings = IRTSettings.of({"systems": 40, "focus": {"at": 1.0, "width": 0.15, "floor": 0.1}})
    assert settings.focus == TOP and settings != IRTSettings(systems=40)
    assert hash(settings) == hash(IRTSettings(systems=40, focus=TOP))
    assert json.loads(json.dumps(asdict(settings)))["focus"] == {
        "at": 1.0,
        "width": 0.15,
        "floor": 0.1,
    }
    assert IRTSettings().focus is None  # off unless asked for
    rows = _training_rows(HISTORY, settings, HISTORY.truth())
    assert len(rows) == 40 and RANK[rows].mean() > 0.65
    assert np.array_equal(rows, _training_rows(HISTORY, settings, HISTORY.truth()))  # seeded
    even = _training_rows(HISTORY, IRTSettings(systems=40), HISTORY.truth())
    assert (
        even.tolist()
        == np.sort(np.random.default_rng(42).choice(200, size=40, replace=False)).tolist()
    )
    with pytest.raises(ValueError, match="percentile"):
        IRTSettings(focus={"at": 3})


def test_fitting_an_irt_model_on_a_focused_draw() -> None:
    pytest.importorskip("py_irt")
    from efficient_evals.models import fit_irt

    small = simulate_irt(60, 50, seed=2).matrix
    settings = IRTSettings(dims=2, systems=20, epochs=40, focus=TOP)
    model = fit_irt(small, settings)
    assert model.info["systems"] == 20 and model.info["settings"]["focus"]["at"] == 1.0
    even = fit_irt(small, IRTSettings(dims=2, systems=20, epochs=40))
    assert model.info["fit"] != even.info["fit"]  # other systems, so another fit


def test_anchor_sources_and_bestrand_probes_follow_the_focus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import efficient_evals.select.anchors as anchors

    asked: list[Focus | None] = []
    real = anchors.draw_systems

    def recording(history, k, rng, *, focus=None, scores=None):  # type: ignore[no-untyped-def]
        asked.append(focus)
        return real(history, k, rng, focus=focus, scores=scores)

    monkeypatch.setattr(anchors, "draw_systems", recording)
    plain = AnchorPointsScoreVector(sources=30, trials=1)
    focused = AnchorPointsScoreVector(sources=30, trials=1, focus={"at": 1.0})
    a = plain.select(HISTORY.frame, 10, history=HISTORY, rng=np.random.default_rng(0))
    b = focused.select(HISTORY.frame, 10, history=HISTORY, rng=np.random.default_rng(0))
    assert asked == [None, Focus(1.0)] and a.item_ids != b.item_ids and b.n == 10

    # BestRand: probes spaced so that each stands for an equal share of the focus weight
    truth = HISTORY.truth()
    rng = np.random.default_rng(0)
    top = choose_probes(HISTORY, 5, "score", rng, TOP)
    even = choose_probes(HISTORY, 5, "rank", rng)
    assert len(set(top.tolist())) == 5 and RANK[top].mean() > RANK[even].mean() + 0.15
    assert RANK[top].min() < 0.6  # the floor still puts a probe lower down
    # with equal weights the focus spacing is the "rank" spacing
    flat = choose_probes(HISTORY, 5, "score", rng, Focus(0.5, floor=1.0))
    assert np.allclose(np.sort(truth[flat]), np.sort(truth[even]), atol=0.02)
    assert np.array_equal(top, choose_probes(HISTORY, 5, "score", rng, TOP))  # no randomness
    assert BestRand().focus is None and BestRand(focus={"at": 0.9}).focus == Focus(0.9)

    method = build_method(
        {
            "name": "bestrand-top",
            "selectors": [{"kind": "bestrand", "probes": 5, "focus": {"at": 1.0, "width": 0.2}}],
            "estimator": {"kind": "srs_mean", "assume_srs": True},
        }
    )
    plan = method.plan(HISTORY.frame, 20, history=HISTORY, rng=np.random.default_rng(0))
    assert len(plan.item_ids) == 20
    with pytest.raises(ValueError, match="percentile"):
        build_method(
            {
                "name": "x",
                "selectors": [{"kind": "bestrand", "focus": {"at": 2}}],
                "estimator": {"kind": "mean"},
            }
        )
