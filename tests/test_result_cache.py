"""The result cache: keys, blocks, single results, misses, and merging of sources."""

from pathlib import Path

import numpy as np
import pytest

from efficient_evals.data.cache_keys import canonical, scope_hash
from efficient_evals.data.cache_merge import SourceBlock, merge_sources
from efficient_evals.data.result_cache import BlockRow, ResultCache, SystemKey

A = SystemKey("prov", "org/a")
B = SystemKey("prov", "org/b")
CTX = {"harness": "h1", "score": "acc"}


def test_context_is_order_independent_and_exact() -> None:
    assert canonical({"a": 1, "b": {"y": 2, "x": 1.0}}) == canonical(
        {"b": {"x": 1, "y": 2}, "a": 1}
    )
    assert scope_hash("t", CTX) == scope_hash("t", {"score": "acc", "harness": "h1"})
    assert scope_hash("t", CTX) != scope_hash("t", {**CTX, "max_tokens": 512})
    assert scope_hash("t", CTX) != scope_hash("u", CTX)
    with pytest.raises(TypeError):
        canonical({"bad": {1, 2}})


def test_block_lookup_misses_and_context(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path)
    scores = np.array([[1, 0, 1], [0, 0, 1]], dtype=np.uint8)
    cache.add_block("t", CTX, [BlockRow(A), BlockRow(B)], ["i1", "i2", "i3"], scores)

    hit = cache.get("t", B, ["i3", "i1", "zz"], CTX)
    assert hit.scores[:2].tolist() == [1.0, 0.0]
    assert hit.missing == ["zz"]
    assert cache.get("t", A, ["i1"], {**CTX, "max_tokens": 512}).missing == ["i1"]  # other context
    assert cache.get("t", SystemKey("other", "org/a"), ["i1"], CTX).missing == [
        "i1"
    ]  # other provider
    assert cache.get("t", A, ["i1"], CTX, repeat=1).missing == ["i1"]
    m = cache.get_matrix("t", [B, A], ["i2", "i1"], CTX)
    assert m.tolist() == [[0.0, 0.0], [0.0, 1.0]]
    assert cache.systems("t", CTX) == [A, B]
    cache.close()


def test_masked_block_and_reopen(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path)
    scores = np.array([[0.5, 0.25]], dtype=np.float32)
    mask = np.array([[True, False]])
    cache.add_block("t", CTX, [BlockRow(A)], ["i1", "i2"], scores, mask)
    cache.close()
    cache = ResultCache(tmp_path)
    hit = cache.get("t", A, ["i1", "i2"], CTX)
    assert hit.scores[0] == 0.5 and hit.missing == ["i2"]
    cache.close()


def test_get_or_run_calls_runner_only_for_missing(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path)
    cache.add_block("t", CTX, [BlockRow(A)], ["i1", "i2"], np.array([[1, 0]], dtype=np.uint8))
    calls: list[list[str]] = []

    def runner(items: object) -> dict[str, float]:
        ids = list(items)  # type: ignore[call-overload]
        calls.append(ids)
        return {i: 0.75 for i in ids}

    first = cache.get_or_run("t", A, ["i1", "i2", "i3"], runner, CTX, log="logs/run1.eval")
    assert first.scores.tolist() == [1.0, 0.0, 0.75] and calls == [["i3"]]
    again = cache.get_or_run("t", A, ["i3", "i1"], runner, CTX)
    assert again.scores.tolist() == [0.75, 1.0] and calls == [["i3"]]  # no second call
    with pytest.raises(KeyError):
        cache.get_or_run("t", B, ["i1"], None, CTX)  # imported systems cannot be run
    assert cache.repeats("t", A, CTX) == [0]
    cache.close()


def test_merge_identical_runs_once_and_different_runs_as_repeats() -> None:
    one = SourceBlock(
        "one", [A, B], ["i1", "i2", "i3"], np.array([[1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    )
    two = SourceBlock(
        "two", [B, A], ["i2", "i1", "i4"], np.array([[0, 1, 1], [0, 1, 0]], dtype=np.uint8)
    )
    merged = merge_sources([one, two])

    assert merged.item_ids == ["i1", "i2", "i3", "i4"]
    by_key = {(r.system, r.repeat): i for i, r in enumerate(merged.rows)}
    assert set(by_key) == {(A, 0), (B, 0), (B, 1)}  # A agrees on i1, i2; B differs on i2
    a = by_key[(A, 0)]
    assert merged.scores[a].tolist() == [1, 0, 1, 0] and merged.mask[a].all()
    assert merged.rows[a].source == "one+two"
    b1 = by_key[(B, 1)]
    assert merged.mask[b1].tolist() == [True, True, False, True]
    assert (merged.report.identical, merged.report.with_repeats) == (1, 1)
    assert merged.scores.dtype == np.uint8
