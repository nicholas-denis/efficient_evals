"""The Inspect backend, end to end on Inspect's mock model: no key, no network."""

import json
from pathlib import Path

import pytest

pytest.importorskip("inspect_ai")

import inspect_tasks_for_tests as tasks  # noqa: E402
from inspect_ai.log import read_eval_log  # noqa: E402

import efficient_evals.adapters.inspect as adapter  # noqa: E402
from efficient_evals.adapters.inspect import InspectBackend, load_task  # noqa: E402
from efficient_evals.data import ResultCache, SystemKey  # noqa: E402
from efficient_evals.run import BenchmarkSpec, CallsFailed, RunConfig, run_evaluations  # noqa: E402

QUIZ = {"task": "quiz", "inspect": {"task": "inspect_tasks_for_tests:quiz"}}
SCORE = sum(tasks.right(j) for j in range(12)) / 12  # 8 of the 12 samples are scored right


def config(home: Path, **changes: object) -> RunConfig:
    settings: dict = {
        "cache_dir": str(home / "cache"),
        "log_dir": str(home / "logs"),
        "benchmarks": ["quiz"],
        "models": ["mockllm/model"],
        "output": str(home / "out.csv"),
    }
    settings.update(changes)
    return RunConfig.model_validate(settings)


def definitions(**changes: object) -> dict[str, BenchmarkSpec]:
    return {"quiz": BenchmarkSpec.model_validate({**QUIZ, **changes})}


@pytest.fixture
def evals(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """How many samples each call to Inspect's eval was given."""
    sizes: list[int] = []
    real = adapter.inspect_eval

    def counting(task, **kwargs):  # type: ignore[no-untyped-def]
        sizes.append(len(task.dataset))
        return real(task, **kwargs)

    monkeypatch.setattr(adapter, "inspect_eval", counting)
    return sizes


def test_items_of_an_inspect_task() -> None:
    backend = InspectBackend()
    spec = definitions()["quiz"]
    assert list(backend.item_ids(spec)) == [f"q{j}" for j in range(12)]
    assert (
        len(
            backend.item_ids(
                BenchmarkSpec.model_validate(
                    {**QUIZ, "inspect": {**QUIZ["inspect"], "args": {"n": 5}}}
                )
            )
        )
        == 5
    )
    for name, message in (
        ("inspect_tasks_for_tests:missing", "cannot find"),
        ("no_such_package/task", "cannot find"),
        ("justaname", "must be"),
        ("inspect_tasks_for_tests:not_a_task", "did not return an Inspect task"),
    ):
        with pytest.raises(ValueError, match=message):
            load_task(BenchmarkSpec.model_validate({"task": "x", "inspect": {"task": name}}))


def test_run_through_inspect_then_everything_comes_from_the_cache(
    tmp_path: Path, evals: list[int]
) -> None:
    lines: list[str] = []
    (row,) = run_evaluations(
        config(tmp_path), InspectBackend(), definitions=definitions(), progress=lines.append
    )
    assert evals == [12]
    assert (row.provider, row.model, row.cached, row.called, row.failed, row.status) == (
        "mockllm",
        "model",
        0,
        12,
        0,
        "ok",
    )
    assert row.estimate == pytest.approx(SCORE) and (row.n, row.N) == (12, 12)
    assert json.loads(row.context) == {
        "harness": "inspect",
        "inspect_task": "inspect_tasks_for_tests:quiz",
    }
    # the Inspect log is kept, and the cache points to it
    log = read_eval_log(row.log)
    assert log.status == "success" and len(log.samples) == 12 and log.eval.model == "mockllm/model"
    assert len(list((tmp_path / "logs").glob("*.eval"))) == 1

    # the same config again: Inspect is not called, not even to load the task
    backend = InspectBackend()
    (again,) = run_evaluations(
        config(tmp_path), backend, definitions=definitions(), progress=lines.append
    )
    assert evals == [12] and backend._tasks == {}
    assert (again.cached, again.called, again.estimate) == (12, 0, row.estimate)
    assert len(list((tmp_path / "logs").glob("*.eval"))) == 1

    # a subset chosen by a method: all cached. A larger benchmark definition: a new key, so run
    srs = {"name": "srs", "selectors": [{"kind": "srs"}], "estimator": {"kind": "srs_mean"}, "n": 6}
    (subset,) = run_evaluations(
        config(tmp_path, method=srs), InspectBackend(), definitions=definitions()
    )
    assert evals == [12] and (subset.cached, subset.n, subset.interval_kind) == (6, 6, "design")
    bigger = definitions(inspect={"task": "inspect_tasks_for_tests:quiz", "args": {"n": 20}})
    (other,) = run_evaluations(config(tmp_path, method=srs), InspectBackend(), definitions=bigger)
    assert evals == [12, 6] and other.called == 6 and other.N == 20

    cache = ResultCache(tmp_path / "cache")
    stored = cache.get(
        "quiz", SystemKey("mockllm", "model"), [f"q{j}" for j in range(12)], json.loads(row.context)
    )
    cache.close()
    assert stored.complete and stored.scores.tolist() == [float(tasks.right(j)) for j in range(12)]


def test_failed_samples_are_reported_and_only_they_are_run_again(
    tmp_path: Path, evals: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tasks, "FAIL_BELOW", 4)
    lines: list[str] = []
    with pytest.raises(
        CallsFailed, match="4 of 12 calls failed; 8 succeeded and are stored"
    ) as stopped:
        run_evaluations(
            config(tmp_path), InspectBackend(), definitions=definitions(), progress=lines.append
        )
    assert "402 insufficient funds" in str(stopped.value) and "CALLS FAILED" in lines

    monkeypatch.setattr(tasks, "FAIL_BELOW", 0)  # the endpoint works again
    (row,) = run_evaluations(config(tmp_path), InspectBackend(), definitions=definitions())
    assert evals == [12, 4] and (row.cached, row.called, row.status) == (8, 4, "ok")
    assert row.estimate == pytest.approx(SCORE)


def test_a_model_that_cannot_be_reached_is_reported(tmp_path: Path, evals: list[int]) -> None:
    unreachable = config(tmp_path, models=["no-such-provider/model"])
    with pytest.raises(CallsFailed, match="12 of 12 calls failed"):
        run_evaluations(unreachable, InspectBackend(), definitions=definitions())


def test_the_key_is_checked_before_anything_is_called(
    tmp_path: Path, evals: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EE_TEST_KEY", raising=False)
    endpoint = {"api_key_env": "EE_TEST_KEY", "base_url_env": "EE_TEST_URL"}
    with pytest.raises(CallsFailed, match="API key is not set: no value for EE_TEST_KEY"):
        run_evaluations(
            config(tmp_path, endpoint=endpoint), InspectBackend(), definitions=definitions()
        )
    monkeypatch.setenv("EE_TEST_KEY", "k")
    with pytest.raises(CallsFailed, match="endpoint address is not set: no value for EE_TEST_URL"):
        run_evaluations(
            config(tmp_path, endpoint=endpoint), InspectBackend(), definitions=definitions()
        )
    assert evals == []
    monkeypatch.setenv("EE_TEST_URL", "http://localhost")
    (row,) = run_evaluations(
        config(tmp_path, endpoint=endpoint), InspectBackend(), definitions=definitions()
    )
    assert row.status == "ok" and evals == [12]


def test_generation_settings_and_headers_reach_inspect(tmp_path: Path) -> None:
    settings = definitions(generate={"temperature": 0.3, "max_tokens": 64})
    endpoint = {"headers": {"x-litellm-tags": "benchmarking"}, "max_connections": 3}
    (row,) = run_evaluations(
        config(tmp_path, endpoint=endpoint), InspectBackend(), definitions=settings
    )
    assert json.loads(row.context)["generate"] == {"temperature": 0.3, "max_tokens": 64}
    used = read_eval_log(row.log).plan.config
    assert (used.temperature, used.max_tokens, used.max_connections) == (0.3, 64, 3)
    assert used.extra_headers == {"x-litellm-tags": "benchmarking"}
    # with nothing set, nothing is passed: the provider's defaults apply
    (plain,) = run_evaluations(config(tmp_path), InspectBackend(), definitions=definitions())
    untouched = read_eval_log(plain.log).plan.config
    assert untouched.temperature is None and untouched.max_tokens is None
    assert untouched.max_retries is None and untouched.attempt_timeout is None


def test_time_and_retry_limits_reach_inspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint = {"request_timeout": 1800, "max_retries": 3}
    (row,) = run_evaluations(
        config(tmp_path, endpoint=endpoint), InspectBackend(), definitions=definitions()
    )
    used = read_eval_log(row.log).plan.config
    assert (used.attempt_timeout, used.max_retries) == (1800, 3)
    # an OpenAI-style client cuts requests off itself, so it is given the limit as well
    seen: dict[str, object] = {}

    def fake_eval(task: object, **options: object) -> list[object]:
        seen.update(options)
        return []

    monkeypatch.setattr(adapter, "inspect_eval", fake_eval)
    gateway = {**endpoint, "inspect_prefix": "openai-api/las"}
    with pytest.raises(KeyboardInterrupt):
        run_evaluations(
            config(tmp_path / "gateway", endpoint=gateway),
            InspectBackend(),
            definitions=definitions(),
        )
    assert str(seen["model"]).startswith("openai-api/las/")
    assert seen["model_args"] == {"client_timeout": 1800} and seen["attempt_timeout"] == 1800


def test_a_scorer_with_several_values_needs_one_to_be_named(tmp_path: Path) -> None:
    graded = {"task": "graded", "inspect": {"task": "inspect_tasks_for_tests:graded"}}
    spec = {"graded": BenchmarkSpec.model_validate(graded)}
    with pytest.raises(CallsFailed, match="name one of them"):
        run_evaluations(config(tmp_path, benchmarks=["graded"]), InspectBackend(), definitions=spec)
    named = {
        "graded": BenchmarkSpec.model_validate(
            {**graded, "inspect": {**graded["inspect"], "scorer": "two_values/strict"}}
        )
    }
    (row,) = run_evaluations(
        config(tmp_path, benchmarks=["graded"]), InspectBackend(), definitions=named
    )
    assert row.estimate == pytest.approx(sum(tasks.right(j) for j in range(6)) / 6)
    assert json.loads(row.context)["scorer"] == "two_values/strict"


def test_an_interrupted_run_keeps_what_had_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Inspect returns nothing when it is interrupted, and leaves a log with the finished samples
    real = adapter.inspect_eval
    sizes: list[int] = []

    def interrupted(task, **kwargs):  # type: ignore[no-untyped-def]
        sizes.append(len(task.dataset))
        real(
            adapter.task_with(task, dataset=adapter.MemoryDataset(list(task.dataset)[:5])), **kwargs
        )
        return []

    monkeypatch.setattr(adapter, "inspect_eval", interrupted)
    lines: list[str] = []
    with pytest.raises(KeyboardInterrupt, match="5 of 12 scores were obtained and are stored"):
        run_evaluations(
            config(tmp_path), InspectBackend(), definitions=definitions(), progress=lines.append
        )
    assert "CALLS FAILED" not in lines

    monkeypatch.setattr(adapter, "inspect_eval", real)  # run again, left alone this time
    (row,) = run_evaluations(config(tmp_path), InspectBackend(), definitions=definitions())
    assert sizes == [12] and (row.cached, row.called, row.status) == (5, 7, "ok")
    assert row.estimate == pytest.approx(SCORE)

    # an older log of the same model is not mistaken for the interrupted run
    before = adapter.log_names(str(tmp_path / "logs"))
    assert len(before) == 2
    assert adapter.interrupted_log(str(tmp_path / "logs"), "mockllm/model", before) is None
    assert adapter.interrupted_log(str(tmp_path / "logs"), "mockllm/model", set()) is not None
    assert adapter.interrupted_log(str(tmp_path / "logs"), "mockllm/other", set()) is None
    assert adapter.log_names(str(tmp_path / "no-such-folder")) == set()
