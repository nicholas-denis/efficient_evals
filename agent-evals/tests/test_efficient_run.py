"""Exercise the branch's extensions to the shared efficient-evals runner."""

import csv
import json
import os
from contextlib import closing

import pytest

pytest.importorskip("efficient_evals")

import numpy as np
import yaml
from agent_evals.efficient_run import main
from agent_evals.ppi import PPI
from scipy.stats import t

from efficient_evals.data import ItemFrame, ResultCache, ScoreMatrix, SystemKey
from efficient_evals.run import BenchmarkSpec
from efficient_evals.select.base import Part, Selection


def test_ppi_corrects_using_aligned_residuals_with_finite_population_variance():
    frame = ItemFrame.of(["a", "b", "c", "d"])
    history = ScoreMatrix(
        (SystemKey("fixture", "history"),), frame, np.array([[0.1, 0.7, 0.2, 0.9]])
    )
    selection = Selection((Part.probability(["d", "a"], 0.5, design="srs", pool_size=4),), 4)
    result = PPI().fit(selection, frame, history=history).estimate(np.array([1.0, 0.4]))
    residuals = np.array([0.1, 0.3])
    expected = 0.475 + residuals.mean()
    se = np.sqrt(0.5 * residuals.var(ddof=1) / 2)
    half = t.ppf(0.975, 1) * se
    assert result.estimate == pytest.approx(expected)
    assert result.se == pytest.approx(se)
    assert result.interval == pytest.approx((expected - half, expected + half))


@pytest.mark.docker
@pytest.mark.skipif(
    os.environ.get("RUN_DOCKER_TESTS") != "1", reason="Requires the prepared runtime image"
)
def test_generic_cli_backend_runs_two_benchmarks_and_reuses_scores(tmp_path, monkeypatch):
    compose = tmp_path / "compose.yaml"
    compose.write_text("""services:
  default:
    image: coding-agent-evals/astropy__astropy-12907:cli
    working_dir: /testbed
    command: sleep infinity
    network_mode: none
""")
    (tmp_path / "efficient_fixture.py").write_text("""
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Score, match, mean, scorer

@scorer(metrics={"quality": [mean()]})
def quality():
    async def score(state, target):
        return Score(value={"quality": float(state.output.completion)})
    return score

def quiz(compose):
    return Task(dataset=[Sample(id=f"q{i}", input="yes", target="yes") for i in range(5)],
                sandbox=("docker", compose), scorer=match())

def graded(compose):
    return Task(dataset=[Sample(id=f"q{i}", input="0.75") for i in range(6)],
                sandbox=("docker", compose), scorer=quality())
""")
    monkeypatch.syspath_prepend(str(tmp_path))
    profiles = tmp_path / "agents.json"
    profiles.write_text(
        json.dumps(
            {
                "agents": [
                    {
                        "name": "offline",
                        "command": ["cat"],
                        "model_bridge": False,
                    }
                ]
            }
        )
    )
    definitions = {
        name: {
            "task": name,
            "inspect": {
                "task": f"efficient_fixture:{name}",
                "args": {"compose": str(compose)},
                "scorer": scorer,
            },
        }
        for name, scorer in (("quiz", "match"), ("graded", "quality/quality"))
    }
    definitions_file = tmp_path / "benchmarks.yaml"
    definitions_file.write_text(yaml.safe_dump(definitions))
    config = tmp_path / "run.yaml"
    cache_dir = tmp_path / "cache"
    results = tmp_path / "output.csv"
    config.write_text(
        yaml.safe_dump(
            {
                "definitions": str(definitions_file),
                "benchmarks": list(definitions),
                "cache_dir": str(cache_dir),
                "log_dir": str(tmp_path / "logs"),
                "output": str(results),
                "models": [{"name": "offline", "model": "mockllm/model"}],
                "min_history": 1,
                "method": {
                    "name": "ppi",
                    "n": 3,
                    "selectors": [{"kind": "srs"}],
                    "estimator": {"kind": "ppi", "predictor": {"kind": "item_mean"}},
                },
            }
        )
    )
    with closing(ResultCache(cache_dir)) as cache:
        for name, total, prediction in (("quiz", 5, 0.8), ("graded", 6, 0.5)):
            spec = BenchmarkSpec.model_validate(definitions[name])
            cache.put(
                name,
                SystemKey("fixture", "history"),
                {f"q{i}": prediction for i in range(total)},
                spec.run_context(),
            )

    command = [str(config), "--agents-config", str(profiles), "--time-limit", "60"]
    assert main(command) == 0
    with results.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [float(row["estimate"]) for row in rows] == pytest.approx([1.0, 0.75])
    assert [(row["n"], row["N"], row["called"]) for row in rows] == [
        ("3", "5", "3"),
        ("3", "6", "3"),
    ]
    assert all(row["interval_kind"] == "design" for row in rows)

    assert main(command) == 0
    with results.open() as stream:
        cached = list(csv.DictReader(stream))
    assert all(row["called"] == "0" and row["cached"] == "3" for row in cached)

    assert main([*command, "--max-steps", "10", "--dry-run"]) == 0
    with results.open() as stream:
        different_budget = list(csv.DictReader(stream))
    assert all(row["status"] == "dry run" and row["cached"] == "0" for row in different_budget)
