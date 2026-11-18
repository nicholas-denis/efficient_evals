"""BestRand: the candidate search, the choice of probes, the selector, and the reference check."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from efficient_evals import Method, build_method
from efficient_evals.data import ItemFrame, ScoreMatrix, SystemKey, simulate_irt
from efficient_evals.estimate import Mean, SRSMean
from efficient_evals.evaluate import replay, summarise
from efficient_evals.select import SRS, BestRand
from efficient_evals.select.bestrand import best_of_candidates, choose_probes, draw_pool

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw" / "bestrand"
FIXTURE = Path(__file__).parent / "fixtures" / "bestrand_reference_quick.csv"
SIM = simulate_irt(80, 400, seed=5, clusters=8).matrix
HISTORY = SIM.subset(systems=SIM.systems[:50])
TARGETS = SIM.subset(systems=SIM.systems[50:])


def matrix_with_truth(truth: np.ndarray, n_items: int = 200) -> ScoreMatrix:
    """Systems whose full-task scores are exactly `truth` (multiples of 1 / n_items)."""
    scores = np.zeros((len(truth), n_items), dtype=np.uint8)
    for i, t in enumerate(truth):
        scores[i, : int(round(t * n_items))] = 1
    systems = tuple(SystemKey("p", f"s{i:02d}") for i in range(len(truth)))
    return ScoreMatrix(systems, ItemFrame.of(f"i{j}" for j in range(n_items)), scores)


# ---------------------------------------------------------------- the pool


def test_draw_pool_size_and_validation() -> None:
    rng = np.random.default_rng(0)
    pool = draw_pool(1000, 30, rng)
    assert len(pool) == 120 and len(set(pool.tolist())) == 120 and pool.max() < 1000
    assert len(draw_pool(1000, 30, rng, pool_multiplier=2)) == 60
    assert sorted(draw_pool(100, 30, rng).tolist()) == list(range(100))  # 4n exceeds the frame
    for bad in (0, 1001):
        with pytest.raises(ValueError, match="cannot choose"):
            draw_pool(1000, bad, rng)
    with pytest.raises(ValueError, match="pool_multiplier"):
        draw_pool(1000, 10, rng, pool_multiplier=0)


# ---------------------------------------------------------------- the candidate search


def test_best_of_candidates_matches_a_slow_recomputation() -> None:
    scores = np.random.default_rng(1).random((4, 60))
    within, info = best_of_candidates(scores, 12, np.random.default_rng(7), candidates=40)

    rng = np.random.default_rng(7)  # the same stream, replayed by hand
    target = [scores[p].mean() for p in range(4)]
    distances, drawn = [], []
    for _ in range(40):
        subset = rng.choice(60, 12, replace=False)
        drawn.append(subset)
        distances.append(sum((scores[p, subset].mean() - target[p]) ** 2 for p in range(4)))
    best = int(np.argmin(distances))
    assert np.array_equal(within, drawn[best])
    assert info["distance"] == pytest.approx(distances[best])
    assert info["median_distance"] == pytest.approx(np.median(distances))
    assert info["candidates"] == 40 and info["ties"] == 1
    assert info["distance"] <= info["median_distance"]
    assert len(set(within.tolist())) == 12


def test_more_candidates_never_do_worse_on_the_probes() -> None:
    scores = np.random.default_rng(2).random((5, 200))
    few = best_of_candidates(scores, 20, np.random.default_rng(3), candidates=4)[1]
    many = best_of_candidates(scores, 20, np.random.default_rng(3), candidates=256)[1]
    assert many["distance"] <= few["distance"]  # the first 4 candidates are among the 256


def test_ties_go_to_the_smallest_sorted_labels() -> None:
    scores = np.ones((3, 30))  # every subset matches the pool exactly: all candidates tie
    rng = np.random.default_rng(11)
    drawn = [rng.choice(30, 5, replace=False) for _ in range(16)]

    within, info = best_of_candidates(scores, 5, np.random.default_rng(11), candidates=16)
    assert info["ties"] == 16 and info["distance"] == 0.0
    assert sorted(within.tolist()) == min(sorted(d.tolist()) for d in drawn)

    labels = np.random.default_rng(0).permutation(30) + 100  # e.g. positions in the frame
    relabelled, _ = best_of_candidates(scores, 5, np.random.default_rng(11), 16, labels=labels)
    assert sorted(labels[relabelled].tolist()) == min(sorted(labels[d].tolist()) for d in drawn)
    with pytest.raises(ValueError, match="one entry per pool item"):
        best_of_candidates(scores, 5, np.random.default_rng(11), 16, labels=np.arange(29))


def test_a_pool_of_exactly_n_items_leaves_one_candidate() -> None:
    scores = np.random.default_rng(0).random((2, 15))
    within, info = best_of_candidates(scores, 15, np.random.default_rng(0), candidates=128)
    assert info["candidates"] == 1 and sorted(within.tolist()) == list(range(15))
    assert info["distance"] == pytest.approx(0.0, abs=1e-30)


def test_best_of_candidates_rejects_bad_input() -> None:
    rng = np.random.default_rng(0)
    good = np.ones((2, 10))
    for bad in (np.ones(10), np.empty((0, 10)), np.full((2, 10), np.nan)):
        with pytest.raises(ValueError, match="finite"):
            best_of_candidates(bad, 3, rng)
    with pytest.raises(ValueError, match="cannot choose"):
        best_of_candidates(good, 11, rng)
    with pytest.raises(ValueError, match="candidates"):
        best_of_candidates(good, 3, rng, candidates=0)


def test_the_two_ways_of_computing_candidate_means_agree_exactly() -> None:
    """Binary scores take a fast matrix product; it must equal the reference's computation bit for bit."""
    import efficient_evals.select.bestrand as module

    rng = np.random.default_rng(6)
    binary = (rng.random((7, 300)) < 0.4).astype(np.float64)
    drawn = np.stack([rng.choice(300, 45, replace=False) for _ in range(64)])
    assert np.array_equal(
        module._means_by_product(binary, drawn), module._means_by_gather(binary, drawn)
    )
    assert np.array_equal(
        module._candidate_means(binary, drawn), module._means_by_gather(binary, drawn)
    )
    graded = rng.random((7, 300))
    assert np.array_equal(
        module._candidate_means(graded, drawn), module._means_by_gather(graded, drawn)
    )
    assert np.allclose(
        module._means_by_product(graded, drawn), module._means_by_gather(graded, drawn)
    )


def test_many_probes_give_the_same_answer_as_few_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Graded scores are processed a few probes at a time to bound memory; the chunk size must not matter."""
    import efficient_evals.select.bestrand as module

    scores = np.random.default_rng(4).random((37, 90))
    whole = best_of_candidates(scores, 10, np.random.default_rng(5), candidates=20)
    monkeypatch.setattr(module, "_CHUNK_BYTES", 8 * 20 * 10 * 3)  # three probes per chunk
    chunked = best_of_candidates(scores, 10, np.random.default_rng(5), candidates=20)
    assert np.array_equal(whole[0], chunked[0]) and whole[1] == chunked[1]


# ---------------------------------------------------------------- choosing probes


def test_probes_spread_over_the_score_range() -> None:
    truth = np.array([0.0, 0.02, 0.05, 0.1, 0.12, 0.3, 0.31, 0.5, 0.52, 0.7, 0.9, 1.0])
    history = matrix_with_truth(truth)
    rng = np.random.default_rng(0)
    rows = choose_probes(history, 5, "score", rng)
    # bands of width 0.2 have midpoints 0.1, 0.3, 0.5, 0.7, 0.9
    assert truth[rows].tolist() == [0.1, 0.3, 0.5, 0.7, 0.9]


def test_probe_choice_is_worked_out_once_per_history() -> None:
    history = matrix_with_truth(np.linspace(0.1, 0.9, 12))
    rng = np.random.default_rng(0)
    first = choose_probes(history, 5, "score", rng)
    assert choose_probes(history, 5, "score", rng) is first  # reused, not recomputed
    assert choose_probes(history, 4, "score", rng) is not first
    other = matrix_with_truth(np.linspace(0.1, 0.9, 12))
    assert choose_probes(other, 5, "score", rng) is not first  # another history: its own


def test_probes_spread_over_the_ranking() -> None:
    truth = np.array([0.0, 0.02, 0.05, 0.1, 0.12, 0.3, 0.31, 0.5, 0.52, 0.7, 0.9, 1.0])
    rows = choose_probes(matrix_with_truth(truth), 4, "rank", np.random.default_rng(0))
    assert truth[rows].tolist() == [0.02, 0.12, 0.5, 0.9]  # ranks 1, 4, 7, 10 of 12


def test_score_and_rank_differ_when_scores_are_skewed() -> None:
    truth = np.concatenate([np.linspace(0.0, 0.1, 45), [0.5, 0.75, 0.9, 0.95, 1.0]])
    history = matrix_with_truth(truth, n_items=1000)
    by_score = truth[choose_probes(history, 5, "score", np.random.default_rng(0))]
    by_rank = truth[choose_probes(history, 5, "rank", np.random.default_rng(0))]
    assert by_rank.max() <= 0.5 and by_score.max() >= 0.9  # ranks stay in the crowded low end
    assert len(set(by_score.tolist())) == 5


def test_probe_choice_never_repeats_a_system() -> None:
    truth = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])  # every band midpoint has the same nearest
    rows = choose_probes(matrix_with_truth(truth), 4, "score", np.random.default_rng(0))
    assert len(set(rows.tolist())) == 4


def test_random_probes_all_probes_and_validation() -> None:
    history = matrix_with_truth(np.linspace(0.1, 0.9, 12))
    a = choose_probes(history, 5, "random", np.random.default_rng(1))
    b = choose_probes(history, 5, "random", np.random.default_rng(1))
    c = choose_probes(history, 5, "random", np.random.default_rng(2))
    assert np.array_equal(a, b) and not np.array_equal(a, c) and len(set(a.tolist())) == 5
    for probes in (None, 12, 50):
        assert choose_probes(history, probes, "score", np.random.default_rng(0)).tolist() == list(
            range(12)
        )
    with pytest.raises(ValueError, match="at least 1"):
        choose_probes(history, 0, "score", np.random.default_rng(0))
    with pytest.raises(ValueError, match="unknown probe choice"):
        choose_probes(history, 3, "nearest", np.random.default_rng(0))  # type: ignore[arg-type]


# ---------------------------------------------------------------- the selector


def test_bestrand_part() -> None:
    part = BestRand().select(SIM.frame, 40, history=HISTORY, rng=np.random.default_rng(0))
    assert (
        part.n == 40
        and len(set(part.item_ids)) == 40
        and all(i in SIM.frame for i in part.item_ids)
    )
    assert part.kind == "take_all" and part.design == "bestrand" and np.all(part.pi == 1.0)
    assert part.pool_size == 400
    assert part.meta["candidate_pool"] == 160 and part.meta["candidates"] == 128
    assert len(part.meta["probes"]) == 5 and part.meta["distance"] <= part.meta["median_distance"]
    assert all(name.startswith("simulated/system-") for name in part.meta["probes"])


def test_bestrand_is_seeded_and_configurable() -> None:
    def chosen(selector: BestRand, seed: int = 0) -> tuple[str, ...]:
        return selector.select(
            SIM.frame, 30, history=HISTORY, rng=np.random.default_rng(seed)
        ).item_ids

    assert chosen(BestRand()) == chosen(BestRand()) and chosen(BestRand()) != chosen(BestRand(), 1)
    assert chosen(BestRand(candidates=1)) != chosen(BestRand())
    wide = BestRand(pool_multiplier=8).select(
        SIM.frame, 30, history=HISTORY, rng=np.random.default_rng(0)
    )
    assert wide.meta["candidate_pool"] == 240
    every = BestRand(probes=None).select(
        SIM.frame, 30, history=HISTORY, rng=np.random.default_rng(0)
    )
    assert every.meta["probes"] == 50  # too many to list by name
    whole = BestRand().select(SIM.frame, 400, history=HISTORY, rng=np.random.default_rng(0))
    assert set(whole.item_ids) == set(SIM.frame.item_ids) and whole.meta["candidates"] == 1


def test_bestrand_matches_the_core_functions_called_by_hand() -> None:
    rng = np.random.default_rng(3)
    part = BestRand(probes=None).select(SIM.frame, 25, history=HISTORY, rng=rng)
    rng = np.random.default_rng(3)
    pool = draw_pool(400, 25, rng)
    within, _ = best_of_candidates(HISTORY.scores[:, pool].astype(float), 25, rng, labels=pool)
    assert part.item_ids == tuple(SIM.frame.item_ids[j] for j in pool[within])


def test_bestrand_respects_exclude() -> None:
    taken = frozenset(SIM.frame.item_ids[:300])
    part = BestRand().select(
        SIM.frame, 40, history=HISTORY, rng=np.random.default_rng(0), exclude=taken
    )
    assert not set(part.item_ids) & taken
    assert part.pool_size == 100 and part.meta["candidate_pool"] == 100
    with pytest.raises(ValueError, match="cannot choose 101"):
        BestRand().select(
            SIM.frame, 101, history=HISTORY, rng=np.random.default_rng(0), exclude=taken
        )


def test_bestrand_needs_complete_history_and_valid_settings() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="needs the results of past systems"):
        Method("b", (BestRand(),), Mean()).plan(SIM.frame, 10, rng=rng)
    with pytest.raises(ValueError, match="past systems"):
        BestRand().select(SIM.frame, 10, history=None, rng=rng)
    with pytest.raises(ValueError, match="number of items"):
        BestRand().select(SIM.frame, None, history=HISTORY, rng=rng)
    mask = np.ones(HISTORY.scores.shape, dtype=bool)
    mask[0, 0] = False
    holey = ScoreMatrix(HISTORY.systems, HISTORY.frame, HISTORY.scores, mask)
    with pytest.raises(ValueError, match="every item"):
        BestRand().select(SIM.frame, 10, history=holey, rng=rng)
    for bad in ({"probes": 0}, {"pool_multiplier": 0}, {"candidates": 0}, {"probe_choice": "best"}):
        with pytest.raises(ValueError):
            BestRand(**bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------- as a method


def test_bestrand_method_gives_a_point_estimate() -> None:
    method = Method("bestrand", (BestRand(),), Mean())
    assert method.needs_history
    plan = method.plan(SIM.frame, 50, history=HISTORY, rng=np.random.default_rng(0))
    assert not plan.selection.covered  # take-all items only: no design-based interval
    result = plan.estimate(TARGETS.values(plan.item_ids, [TARGETS.systems[0]])[0])
    assert result.interval is None and result.interval_kind == "none"
    assert result.method == "bestrand" and (result.n, result.N) == (50, 400)
    assert result.details["design"] == "bestrand"
    with pytest.raises(ValueError, match="cannot handle"):
        Method("b", (BestRand(),), SRSMean()).plan(
            SIM.frame, 50, history=HISTORY, rng=np.random.default_rng(0)
        )


def test_bestrand_from_config() -> None:
    method = build_method(
        {
            "name": "bestrand-10",
            "selectors": [
                {"kind": "bestrand", "probes": 10, "probe_choice": "rank", "candidates": 32}
            ],
            "estimator": {"kind": "mean"},
        }
    )
    plan = method.plan(SIM.frame, 20, history=HISTORY, rng=np.random.default_rng(0))
    part = plan.selection.parts[0]
    assert part.meta["candidates"] == 32 and len(part.meta["probes"]) == 10


def test_bestrand_items_plus_a_random_sample_give_a_valid_interval() -> None:
    """BestRand's items as take-all items, then a simple random sample of the rest."""
    method = Method("bestrand+srs", (BestRand(), SRS()), SRSMean())
    plan = method.plan(SIM.frame, [40, 20], history=HISTORY, rng=np.random.default_rng(0))
    sel = plan.selection
    assert [p.design for p in sel.parts] == ["bestrand", "srs"] and sel.covered
    assert np.all(sel.pi[:40] == 1.0) and np.allclose(sel.pi[40:], 20 / 360)
    result = plan.estimate(TARGETS.values(plan.item_ids, [TARGETS.systems[3]])[0])
    assert (
        result.interval_kind == "design"
        and result.interval[0] <= result.estimate <= result.interval[1]
    )
    assert result.details["take_all"] == 40 and result.details["pool"] == 360


def test_bestrand_beats_random_sampling_when_systems_agree_on_items() -> None:
    """Replay on simulated data: lower error, and a lighter tail, than SRS at the same budget.

    The gain on this simulated data is modest (about 10% in squared error with 50 probes),
    because item-level noise dominates. The thresholds leave room for Monte Carlo error.
    """
    method = Method("bestrand", (BestRand(probes=None),), Mean())
    out = replay(method, TARGETS, [40], history=HISTORY, replications=300, seed=2)
    (row,) = summarise(out)
    assert out.covered is None
    assert row.efficiency > 1.04  # squared error below that of a simple random sample, in theory
    assert abs(row.bias) < 4 * row.bias_se
    plain = summarise(
        replay(Method("srs", (SRS(),), Mean()), TARGETS, [40], replications=300, seed=2)
    )[0]
    assert row.rmse < plain.rmse and row.mae_p95 < plain.mae_p95


def test_candidates_of_one_is_plain_random_sampling() -> None:
    """With a single candidate there is nothing to choose between, so the error is that of SRS."""
    method = Method("one", (BestRand(candidates=1),), Mean())
    row = summarise(replay(method, TARGETS, [40], history=HISTORY, replications=400, seed=4))[0]
    assert row.rmse == pytest.approx(row.srs_rmse, rel=0.08) and abs(row.bias) < 3 * row.bias_se


# ---------------------------------------------------------------- against the reference implementation


def reference_rng(seed: int, stream: str) -> np.random.Generator:
    """The reference implementation's random stream for a seed and a purpose."""
    return np.random.default_rng(np.random.SeedSequence([seed, *stream.encode("utf-8")]))


def test_fixture_is_in_place() -> None:
    with FIXTURE.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 240 and {r["benchmark"] for r in rows} == {
        "arc-challenge",
        "gsm8k",
        "ifeval",
        "truthfulqa",
    }
    assert all(len(r["selection_sha256"]) == 64 for r in rows)


@pytest.mark.skipif(
    not (RAW / "gsm8k" / "scores.npz").exists(), reason="needs scripts/fetch_bestrand.py"
)
def test_selects_exactly_the_items_the_reference_implementation_selects() -> None:
    """Same data, same random streams: the same items and the same error, for every case.

    The fixture holds what the reference code (github.com/George-Ling3/BestRand, MIT) produced
    for seeds 0-9 at six budgets. It includes ties and one benchmark with graded scores.
    """
    with FIXTURE.open(encoding="utf-8", newline="") as handle:
        expected = list(csv.DictReader(handle))
    loaded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for row in expected:
        name = row["benchmark"]
        if name not in loaded:
            with np.load(RAW / name / "scores.npz", allow_pickle=False) as archive:
                scores = archive["scores"]
            ids = [
                m["model_id"]
                for m in json.loads((RAW / name / "models.json").read_text(encoding="utf-8"))
            ]
            split = json.loads((RAW / name / "split.json").read_text(encoding="utf-8"))
            position = {m: i for i, m in enumerate(ids)}
            loaded[name] = (
                scores[[position[m] for m in split["construction_model_ids"]]].astype(np.float64),
                scores[[position[m] for m in split["test_model_ids"]]].astype(np.float64),
            )
        probes, targets = loaded[name]
        n, seed = int(row["budget"]), int(row["seed"])
        pool = draw_pool(probes.shape[1], n, reference_rng(seed, "pool"), 4)
        within, _ = best_of_candidates(
            probes[:, pool], n, reference_rng(seed, "candidate_sampling"), 128, labels=pool
        )
        chosen = pool[within]
        digest = hashlib.sha256(np.asarray(chosen, dtype="<i8").tobytes()).hexdigest()
        assert digest == row["selection_sha256"], (name, n, seed)
        error = float(np.abs(targets[:, chosen].mean(axis=1) - targets.mean(axis=1)).mean() * 100)
        assert error == pytest.approx(float(row["mae_pp"]), rel=1e-9), (name, n, seed)
