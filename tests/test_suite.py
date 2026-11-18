"""Suites: several tasks on the same systems, an IRT model fitted across them, shared abilities."""

from pathlib import Path

import numpy as np
import pytest

import efficient_evals.models.irt as irt_module
from efficient_evals import Method, SuitePlan, build_method, plan_suite
from efficient_evals.data import ItemFrame, ScoreMatrix, Suite, simulate_irt, suite_of
from efficient_evals.estimate import GPIRT, PIRT, SRSMean
from efficient_evals.evaluate import replay, replay_suite, summarise
from efficient_evals.models import (
    IRTModel,
    IRTSettings,
    fit_irt,
    fit_irt_suite,
    irt_for,
    joint_abilities,
)
from efficient_evals.models.irt import binarise, fit_2pl, prediction_error, prediction_errors
from efficient_evals.select import SRS, IRTAnchors

# one simulated matrix cut into three tasks: the same systems, and so the same abilities
SIM = simulate_irt(130, 300, dims=2, seed=21)
COLUMNS = {"alpha": np.arange(0, 140), "beta": np.arange(140, 240), "gamma": np.arange(240, 300)}
VALIDATION_ERROR = {"alpha": 0.02, "beta": 0.03, "gamma": 0.05}


def cut(matrix: ScoreMatrix) -> dict[str, ScoreMatrix]:
    return {
        task: matrix.subset(item_ids=[matrix.frame.item_ids[j] for j in columns])
        for task, columns in COLUMNS.items()
    }


FULL = Suite.of("sim", cut(SIM.matrix))
HISTORY = FULL.subset(FULL.systems[:100])
TARGETS = FULL.subset(FULL.systems[100:])
# the generating model, task by task, in tinyBenchmarks' form (b = difficulty / dims), marked as
# the parts of one joint fit
TRUE = {
    task: IRTModel(
        FULL[task].frame.item_ids,
        SIM.discrimination[columns],
        SIM.difficulty[columns] / 2,
        {
            "validation_error": VALIDATION_ERROR[task],
            "score_variance": 0.2,
            "threshold": None,
            "dims": 2,
            "fit": "generating-model",
            "suite": {"name": "sim", "task": task},
        },
    )
    for task, columns in COLUMNS.items()
}
JOINT = IRTModel(SIM.matrix.frame.item_ids, SIM.discrimination, SIM.difficulty / 2, {})


@pytest.fixture
def given_models(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, IRTSettings]]:
    """Every request for a fitted model returns the generating one for that task."""
    import efficient_evals.estimate.irt as estimators
    import efficient_evals.select.irt_anchors as selectors

    asked: list[tuple[str, IRTSettings]] = []

    def fake(history: ScoreMatrix, settings: object = None) -> IRTModel:
        link = suite_of(history)
        assert link is not None, "the history should be a task of a suite"
        asked.append((link[1], IRTSettings.of(settings)))  # type: ignore[arg-type]
        return TRUE[link[1]]

    monkeypatch.setattr(selectors, "irt_for", fake)
    monkeypatch.setattr(estimators, "irt_for", fake)
    return asked


# ---------------------------------------------------------------- the suite itself


def test_suite_aligns_tasks_on_shared_systems() -> None:
    parts = cut(SIM.matrix)
    systems = SIM.matrix.systems
    ragged = {
        "alpha": parts["alpha"].subset(systems=systems[5:]),
        "beta": parts["beta"].subset(systems=systems[::-1][10:]),  # another order, others missing
        "gamma": parts["gamma"],
    }
    suite = Suite.of("ragged", ragged)
    assert suite.systems == systems[5:120]  # those in all three, in the first task's order
    assert suite.task_names == ("alpha", "beta", "gamma") and suite.n_systems == 115
    assert suite.n_items == 300 and suite.frames["beta"].N == 100
    for task, columns in COLUMNS.items():
        assert np.array_equal(suite[task].scores, SIM.matrix.scores[5:120][:, columns])
        assert suite_of(suite[task]) == (suite, task)
        assert np.allclose(suite.truth()[task], SIM.matrix.scores[5:120][:, columns].mean(axis=1))
    assert suite_of(ragged["gamma"]) is None  # the matrix handed in stays on its own

    fewer = suite.subset(suite.systems[:7])
    assert fewer.n_systems == 7 and suite_of(fewer["alpha"]) == (fewer, "alpha")
    with pytest.raises(ValueError, match="same systems"):
        Suite("bad", {"alpha": parts["alpha"], "beta": parts["beta"].subset(systems=systems[:9])})
    with pytest.raises(ValueError, match="no system in common"):
        Suite.of(
            "bad",
            {
                "a": parts["alpha"].subset(systems=systems[:3]),
                "b": parts["beta"].subset(systems=systems[3:6]),
            },
        )
    with pytest.raises(ValueError, match="at least one task"):
        Suite("empty", {})
    with pytest.raises(KeyError, match="not in suite"):
        suite["delta"]
    assert suite.cached("once", lambda: object()) is suite.cached("once", lambda: object())


# ---------------------------------------------------------------- pieces of the joint recipe


def test_prediction_errors_are_per_task_with_one_ability_from_all_tasks() -> None:
    a, b = JOINT.discrimination, JOINT.difficulty
    scores = SIM.matrix.scores[100:112]
    groups = list(COLUMNS.values())
    even = np.arange(0, 300, 2)
    thetas = JOINT.abilities(scores[:, even], even)  # every second item, whatever its task
    by_hand = []
    for columns in groups:
        odd = columns[columns % 2 == 1]
        gaps = [
            abs(JOINT.probability(thetas[i], odd).mean() - scores[i, odd].mean()) for i in range(12)
        ]
        by_hand.append(np.mean(gaps))
    found = prediction_errors(a, b, scores, scores, groups)
    assert found.shape == (3,) and np.allclose(found, by_hand)
    assert prediction_error(a, b, scores, scores) == pytest.approx(
        prediction_errors(a, b, scores, scores, [np.arange(300)])[0]
    )

    mask = np.random.default_rng(3).random(scores.shape) > 0.25
    mask[0, COLUMNS["gamma"]] = False  # system 0 has nothing on the last task
    by_hand_masked = []
    for columns in groups:
        gaps = []
        for i in range(12):
            seen = even[mask[i, even]]
            odd = columns[(columns % 2 == 1) & mask[i, columns]]
            if len(odd):
                theta = JOINT.ability(scores[i, seen], seen)
                gaps.append(abs(JOINT.probability(theta, odd).mean() - scores[i, odd].mean()))
        by_hand_masked.append(np.mean(gaps))
    assert np.allclose(prediction_errors(a, b, scores, scores, groups, mask), by_hand_masked)
    with pytest.raises(ValueError, match="at least two items"):
        prediction_errors(a, b, scores, scores, [np.array([4])])


def test_joint_abilities_use_every_tasks_answers() -> None:
    chosen = {
        "alpha": np.arange(0, 140, 7),
        "beta": np.arange(3, 100, 9),
        "gamma": np.arange(0, 60, 6),
    }
    responses = {task: TARGETS[task].scores[:6][:, where] for task, where in chosen.items()}
    thetas = joint_abilities([(TRUE[t], chosen[t], responses[t]) for t in TRUE])
    assert thetas.shape == (6, 2)
    # the same as one model holding all the items
    everywhere = np.concatenate([COLUMNS[t][chosen[t]] for t in TRUE])
    by_hand = JOINT.abilities(np.concatenate([responses[t] for t in TRUE], axis=1), everywhere)
    assert np.allclose(thetas, by_hand, atol=1e-8)
    # and not the ability one task alone would give
    alone = TRUE["alpha"].abilities(responses["alpha"], chosen["alpha"])
    assert not np.allclose(thetas, alone, atol=1e-3)

    other = IRTModel(
        TRUE["beta"].item_ids,
        TRUE["beta"].discrimination,
        TRUE["beta"].difficulty,
        {"fit": "another"},
    )
    with pytest.raises(ValueError, match="same joint fit"):
        joint_abilities(
            [
                (TRUE["alpha"], chosen["alpha"], responses["alpha"]),
                (other, chosen["beta"], responses["beta"]),
            ]
        )
    unmarked = IRTModel(other.item_ids, other.discrimination, other.difficulty, {})
    with pytest.raises(ValueError, match="same joint fit"):
        joint_abilities([(unmarked, chosen["beta"], responses["beta"])])
    with pytest.raises(ValueError, match="same systems"):
        joint_abilities(
            [
                (TRUE["alpha"], chosen["alpha"], responses["alpha"]),
                (TRUE["beta"], chosen["beta"], responses["beta"][:3]),
            ]
        )
    with pytest.raises(ValueError, match="one column per position"):
        joint_abilities([(TRUE["alpha"], chosen["alpha"], responses["alpha"][:, :5])])


# ---------------------------------------------------------------- the joint fit, with py-irt


def test_fit_over_a_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("py_irt")
    sim = simulate_irt(60, 54, dims=2, seed=8)
    ids = sim.matrix.frame.item_ids
    graded = np.clip(
        sim.probability[:, 30:] + np.random.default_rng(0).normal(0, 0.1, (60, 24)), 0, 1
    )
    suite = Suite(
        "small",
        {
            "binary": sim.matrix.subset(item_ids=ids[:30]),
            "graded": ScoreMatrix(
                sim.matrix.systems, ItemFrame.of(ids[30:]), graded.astype(np.float32)
            ),
        },
    )
    settings = IRTSettings(dims=2, systems=None, epochs=60, scope="suite", cache_dir=str(tmp_path))
    models = fit_irt_suite(suite, settings)
    assert list(models) == ["binary", "graded"]
    one, two = models["binary"], models["graded"]
    assert one.item_ids == ids[:30] and two.item_ids == ids[30:] and one.dims == two.dims == 2
    assert one.info["fit"] == two.info["fit"]
    assert one.info["suite"] == {**two.info["suite"], "task": "binary"}
    assert one.info["suite"]["tasks"] == ["binary", "graded"] and one.info["suite"]["items"] == 54

    # by hand: threshold per task, one fit on the items side by side, an error per task
    threshold = binarise(graded.astype(np.float32).astype(np.float64))[1]
    assert one.info["threshold"] is None and two.info["threshold"] == pytest.approx(threshold)
    scores = np.concatenate([suite["binary"].scores, suite["graded"].scores], axis=1).astype(
        np.float64
    )
    responses = np.concatenate(
        [suite["binary"].scores, suite["graded"].scores > threshold], axis=1
    ).astype(np.uint8)
    a, b, _ = fit_2pl(responses, 2, epochs=60)
    assert np.allclose(np.concatenate([one.discrimination, two.discrimination]), a)
    assert np.allclose(np.concatenate([one.difficulty, two.difficulty]), b)
    held_out = np.arange(0, 60, 5)
    kept = np.setdiff1d(np.arange(60), held_out)
    a_val, b_val, _ = fit_2pl(responses[kept], 2, epochs=60)
    groups = [np.arange(30), np.arange(30, 54)]
    errors = prediction_errors(a_val, b_val, responses[held_out], scores[held_out], groups)
    assert one.info["validation_error"] == pytest.approx(errors[0])
    assert two.info["validation_error"] == pytest.approx(errors[1])
    assert one.info["suite"]["validation_errors"]["2"] == pytest.approx(
        errors.mean()
    )  # tasks weigh equally
    assert one.info["score_variance"] == pytest.approx(suite["binary"].scores.var(axis=1).mean())
    assert two.info["score_variance"] == pytest.approx(scores[:, 30:].var(axis=1).mean())

    # one fit serves every task; it is found through any task's history, and read back from disk
    fits: list[int] = []
    real_fit = irt_module.fit_2pl

    def counting(*args: object, **kwargs: object) -> object:
        fits.append(1)
        return real_fit(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(irt_module, "fit_2pl", counting)
    again = irt_for(suite["graded"], settings)
    assert not fits and np.array_equal(again.discrimination, two.discrimination)
    assert dict(again.info) == dict(two.info)
    assert irt_for(suite["binary"], settings).info["suite"]["task"] == "binary"
    assert irt_for(suite["graded"], settings) is again and not fits
    assert len(list(tmp_path.glob("irt-*.npz"))) == 1

    # a model per task is a different model: fitted to that task alone
    alone = fit_irt(suite["binary"], IRTSettings(dims=2, systems=None, epochs=60))
    assert len(fits) == 2 and "suite" not in alone.info and alone.info["fit"] != one.info["fit"]
    assert not np.allclose(alone.discrimination, one.discrimination)

    with pytest.raises(ValueError, match="not part of a suite"):
        irt_for(sim.matrix, settings)
    with pytest.raises(ValueError, match="fit_irt_suite"):
        fit_irt(sim.matrix, settings)


def test_settings_scope() -> None:
    assert IRTSettings().scope == "task" and IRTSettings.of({"scope": "suite"}).scope == "suite"
    assert IRTSettings(scope="suite") != IRTSettings()
    with pytest.raises(ValueError, match="scope"):
        IRTSettings(scope="leaderboard")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ability"):
        PIRT(ability="all")  # type: ignore[arg-type]


# ---------------------------------------------------------------- suite plans


def test_a_method_without_a_shared_ability_is_planned_task_by_task() -> None:
    method = Method("srs", (SRS(),), SRSMean())
    plan = plan_suite(
        method, TARGETS.frames, {"alpha": 20, "beta": 10, "gamma": 5}, rng=np.random.default_rng(0)
    )
    assert isinstance(plan, SuitePlan) and plan.n == 35
    assert {t: len(ids) for t, ids in plan.item_ids.items()} == {
        "alpha": 20,
        "beta": 10,
        "gamma": 5,
    }
    scores = {t: TARGETS[t].values(plan.item_ids[t]) for t in plan.plans}
    results = plan.estimate_many(scores)
    for task, found in results.items():
        direct = plan.plans[task].estimate_many(scores[task])
        assert np.array_equal(found.estimate, direct.estimate) and np.array_equal(
            found.lower, direct.lower
        )
    one = plan.estimate({t: s[4] for t, s in scores.items()})
    assert one["beta"] == results["beta"].result(4) and set(one) == {"alpha", "beta", "gamma"}
    with pytest.raises(KeyError, match="missing for tasks"):
        plan.estimate_many({"alpha": scores["alpha"]})
    # one number of items for every task
    same = plan_suite(method, TARGETS.frames, 8, rng=np.random.default_rng(0))
    assert {len(ids) for ids in same.item_ids.values()} == {8}


def test_shared_ability_p_irt_and_gp_irt(given_models: list[tuple[str, IRTSettings]]) -> None:
    irt = {"scope": "suite", "dims": 2}
    for estimator in (PIRT(ability="suite"), GPIRT(ability="suite")):
        method = Method("joint", (IRTAnchors(irt=irt, trials=2),), estimator)
        plan = plan_suite(method, TARGETS.frames, 12, history=HISTORY, rng=np.random.default_rng(1))
        assert {task for task, _ in given_models} == {"alpha", "beta", "gamma"}
        assert all(settings.scope == "suite" for _, settings in given_models)
        scores = {t: TARGETS[t].values(plan.item_ids[t]) for t in plan.plans}
        results = plan.estimate_many(scores)

        # by hand: one ability per system from all 36 answers, then the formula task by task
        seen = {t: FULL[t].frame.positions(plan.item_ids[t]) for t in plan.plans}
        everywhere = np.concatenate([COLUMNS[t][seen[t]] for t in plan.plans])
        thetas = JOINT.abilities(
            np.concatenate([scores[t] for t in plan.plans], axis=1), everywhere
        )
        for task in plan.plans:
            n, big_n = 12, FULL[task].frame.N
            unseen = np.setdiff1d(np.arange(big_n), seen[task])
            predicted = TRUE[task].mean_probability(thetas, unseen)
            p_irt = n / big_n * scores[task].mean(axis=1) + (1 - n / big_n) * predicted
            if estimator.kind == "p_irt":
                expected = p_irt
            else:
                b, v = VALIDATION_ERROR[task], 0.2
                blend = b**2 / (v / (4 * n) + b**2)  # this task's constants
                weights = plan.plans[task].selection.parts[0].meta["weights"]
                expected = blend * (scores[task] @ weights) + (1 - blend) * p_irt
                assert results[task].details["blend"] == pytest.approx(blend)
            assert np.allclose(results[task].estimate, expected, atol=1e-7)
            assert results[task].details["ability"] == "suite" and results[task].method == "joint"
            assert len(results[task]) == TARGETS.n_systems and results[task].lower is None

        # a plan for one task cannot supply the shared ability
        with pytest.raises(ValueError, match="suite plan"):
            plan.plans["alpha"].estimate_many(scores["alpha"])


def test_shared_ability_needs_a_joint_model(monkeypatch: pytest.MonkeyPatch) -> None:
    import efficient_evals.select.irt_anchors as selectors

    solo = IRTModel(
        TRUE["alpha"].item_ids, TRUE["alpha"].discrimination, TRUE["alpha"].difficulty, {"fit": "x"}
    )
    monkeypatch.setattr(selectors, "irt_for", lambda history, settings=None: solo)
    method = Method("joint", (IRTAnchors(),), PIRT(ability="suite"))
    with pytest.raises(ValueError, match="scope: suite"):
        method.plan(
            HISTORY["alpha"].frame, 10, history=HISTORY["alpha"], rng=np.random.default_rng(0)
        )


def test_forced_interval_with_a_shared_ability(given_models: list[tuple[str, IRTSettings]]) -> None:
    method = Method(
        "joint",
        (IRTAnchors(irt={"scope": "suite"}, trials=2),),
        GPIRT(ability="suite", assume_srs=True),
    )
    plan = plan_suite(method, TARGETS.frames, 12, history=HISTORY, rng=np.random.default_rng(1))
    scores = {t: TARGETS[t].values(plan.item_ids[t]) for t in plan.plans}
    for found in plan.estimate_many(scores, level=0.9).values():
        assert found.interval_kind == "assumed" and found.level == 0.9
        assert (found.lower <= found.estimate).all() and (found.estimate <= found.upper).all()


# ---------------------------------------------------------------- replay over a suite


def test_replay_suite_equals_replay_for_methods_without_a_shared_ability(
    given_models: list[tuple[str, IRTSettings]],
) -> None:
    methods = [
        Method("srs", (SRS(),), SRSMean()),
        Method("tiny", (IRTAnchors(irt={"scope": "suite"}, trials=2),), GPIRT(assume_srs=True)),
    ]
    for method in methods:
        together = replay_suite(method, TARGETS, [10, 30], history=HISTORY, replications=3, seed=5)
        assert list(together) == ["alpha", "beta", "gamma"]
        for task, found in together.items():
            alone = replay(
                method, TARGETS[task], [10, 30], history=HISTORY[task], replications=3, seed=5
            )
            assert np.array_equal(found.error, alone.error) and np.array_equal(
                found.truth, alone.truth
            )
            assert np.array_equal(found.covered, alone.covered) and found.N == alone.N
            assert found.targets == TARGETS.systems and found.interval_kind == alone.interval_kind


def test_replay_suite_with_a_shared_ability(given_models: list[tuple[str, IRTSettings]]) -> None:
    def tiny(ability: str) -> Method:
        return Method(
            f"p-{ability}", (IRTAnchors(irt={"scope": "suite"}, trials=2),), PIRT(ability=ability)
        )  # type: ignore[arg-type]

    shared = replay_suite(tiny("suite"), TARGETS, [8], history=HISTORY, replications=6, seed=2)
    single = replay_suite(tiny("task"), TARGETS, [8], history=HISTORY, replications=6, seed=2)
    assert set(shared) == set(single) == {"alpha", "beta", "gamma"}
    for task in shared:
        (joint_row,), (task_row,) = summarise(shared[task]), summarise(single[task])
        assert joint_row.n == 8 and joint_row.targets == 30 and joint_row.replications == 6
        # each task is measured against its own truth
        assert np.allclose(shared[task].truth, TARGETS[task].truth())
        # 24 answers pin down an ability better than 8
        assert joint_row.rmse < task_row.rmse
    with pytest.raises(ValueError, match="same tasks"):
        replay_suite(tiny("suite"), TARGETS, [8], history=Suite("sim", {"alpha": HISTORY["alpha"]}))
    with pytest.raises(ValueError, match="at least one budget"):
        replay_suite(tiny("suite"), TARGETS, [], history=HISTORY)


def test_suite_methods_from_config() -> None:
    method = build_method(
        {
            "name": "tiny-joint",
            "selectors": [{"kind": "anchor_points_irt", "irt": {"scope": "suite", "dims": 5}}],
            "estimator": {"kind": "gp_irt", "ability": "suite", "assume_srs": True},
        }
    )
    assert method.selectors[0].irt == IRTSettings(scope="suite", dims=5)  # type: ignore[attr-defined]
    assert method.estimator.ability == "suite"  # type: ignore[attr-defined]
    with pytest.raises(
        ValueError, match="not part of a suite"
    ):  # a task on its own cannot supply it
        method.plan(SIM.matrix.frame, 10, history=SIM.matrix, rng=np.random.default_rng(0))
