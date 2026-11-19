"""Configs for running models on benchmarks: what a benchmark is, which models, which method.

Two files drive a run.

A definitions file says what each benchmark is (the default is `configs/benchmarks.yaml`):

    mmlu_pro:
      task: mmlu_pro                              # the name results are stored under
      inspect: {task: inspect_evals/mmlu_pro}     # the Inspect task that runs it
      generate: {temperature: 0, max_tokens: 2048}
      frame: borrowed                             # only the items the borrowed history covers
      borrowed_history:
        context: {harness: helm-capabilities}
        items: {kind: prefix, prefix: "id"}

A run config says which models to evaluate on which benchmarks, and how:

    benchmarks: [mmlu_pro, ifeval]
    models: [openai/gpt-5.4-nano-2026-03-17]
    endpoint: {inspect_prefix: openai-api/las, api_key_env: LAS_API_KEY}
    method:                                       # leave out to run every item
      name: bestrand-200
      selectors: [{kind: bestrand, probes: 5}]
      estimator: {kind: srs_mean, assume_srs: true}
      n: 200
    history_strict: false

A benchmark is a dataset together with every setting that changes its scores: the task, its
arguments, the scorer, the generation settings, a version. All of them go into the context
under which results are cached, so results obtained under different settings never mix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from efficient_evals.data.result_cache import SystemKey
from efficient_evals.registry import build_method


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt key is an error, not silently ignored


class InspectTask(_Strict):
    """The Inspect task that runs a benchmark."""

    task: str  # a registered task name, e.g. inspect_evals/mmlu_pro
    args: dict[str, Any] = Field(default_factory=dict)  # the task's own arguments (few-shot, ...)
    scorer: str | None = None  # which score to read, when the task reports several


class BorrowedHistory(_Strict):
    """Results for the same questions, measured under another definition of the benchmark.

    task     the name those results are stored under; the benchmark's own name if left out
    context  their context; may be partial if it still identifies one cached version
    items    how this benchmark's item ids translate into theirs (see `data/item_map.py`)
    """

    task: str | None = None
    context: dict[str, Any] = Field(default_factory=dict)
    items: dict[str, Any] = Field(default_factory=lambda: {"kind": "identity"})


class BenchmarkSpec(_Strict):
    """What a benchmark is.

    task              the name its results are stored under in the cache
    inspect           how to run it. Without it the benchmark exists only as cached results
                      (downloaded data): it can be read but not run, and `context` is then the
                      stored context (it may be partial)
    generate          generation settings that change the scores: temperature, max_tokens, ...
    context           anything else that defines it (a judge model, a prompt variant, ...)
    version           a label to change when the benchmark's definition changes in a way the
                      other settings do not show (a new release of the task's code, say)
    frame             `all`: every item of the dataset. `borrowed`: only the items that the
                      borrowed history covers, which makes that subset the benchmark
    borrowed_history  see `BorrowedHistory`; used only when a run sets `history_strict: false`
    """

    task: str
    inspect: InspectTask | None = None
    generate: dict[str, Any] = Field(default_factory=dict)
    context: dict[str, Any] = Field(default_factory=dict)
    version: str | None = None
    frame: Literal["all", "borrowed"] = "all"
    borrowed_history: BorrowedHistory | None = None

    @model_validator(mode="after")
    def _check(self) -> BenchmarkSpec:
        if self.frame == "borrowed" and self.borrowed_history is None:
            raise ValueError("frame: borrowed needs a borrowed_history")
        if self.inspect is None and (self.generate or self.version):
            raise ValueError("generate and version apply only to a benchmark that can be run")
        return self

    @property
    def runnable(self) -> bool:
        return self.inspect is not None

    def run_context(self) -> dict[str, Any]:
        """The context results of this benchmark are cached under.

        It is built from the definition alone, so the same definition always gives the same
        cache key, and a change to any setting gives a different one.
        """
        if self.inspect is None:
            return dict(self.context)
        context: dict[str, Any] = {"harness": "inspect", "inspect_task": self.inspect.task}
        if self.inspect.args:
            context["task_args"] = dict(self.inspect.args)
        if self.inspect.scorer:
            context["scorer"] = self.inspect.scorer
        if self.generate:
            context["generate"] = dict(self.generate)
        if self.version:
            context["version"] = self.version
        return {**context, **self.context}


class ModelSpec(_Strict):
    """A model to evaluate.

    model          its name as the endpoint expects it, e.g. `deepinfra/moonshotai/Kimi-K3`
    provider, name how it is recorded in the cache; by default the text before the first "/"
                   and the rest
    inspect_model  how Inspect addresses it; by default the endpoint's prefix, "/", and `model`
    """

    model: str
    provider: str | None = None
    name: str | None = None
    inspect_model: str | None = None

    @property
    def system(self) -> SystemKey:
        head, slash, rest = self.model.partition("/")
        provider = self.provider or (head if slash else "unknown")
        return SystemKey(provider, self.name or (rest if slash else self.model))


class EndpointSpec(_Strict):
    """How models are reached.

    inspect_prefix   put before each model name to form Inspect's model string. For an
                     OpenAI-compatible gateway called "las" this is `openai-api/las`, and
                     Inspect then reads LAS_API_KEY and LAS_BASE_URL from the environment or
                     from a `.env` file. Leave it out to pass model names to Inspect as they are
    api_key_env      the NAME of the environment variable holding the key. The key itself never
                     goes in a config. A run that has calls to make stops at once if it is unset
    base_url_env     the NAME of the variable holding the endpoint address, checked the same
                     way. For `openai-api/<name>` Inspect looks for <NAME>_BASE_URL
    headers          extra HTTP headers sent with every request (a gateway tag, for instance)
    max_connections  how many requests may be in flight at a time
    request_timeout  seconds one request may take before it is abandoned and tried again.
                     Left out, the provider's default applies (10 minutes for OpenAI-style
                     endpoints), which is too short for a model that reasons at length
    max_retries      how many times a failed or timed-out request is tried again. Left out,
                     Inspect retries without end, and one request that can never finish
                     holds up the whole run. With a limit, that item is reported as failed
    """

    inspect_prefix: str | None = None
    api_key_env: str | None = None
    base_url_env: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    max_connections: int | None = Field(default=None, ge=1)
    request_timeout: int | None = Field(default=None, ge=1)
    max_retries: int | None = Field(default=None, ge=0)

    def inspect_name(self, model: ModelSpec) -> str:
        if model.inspect_model:
            return model.inspect_model
        return f"{self.inspect_prefix}/{model.model}" if self.inspect_prefix else model.model


class MethodSpec(_Strict):
    """Which items to run and how to estimate from them (see `build_method`).

    n  the number of items per benchmark: a count, or a share of the benchmark (0.1 is 10%)
    """

    name: str
    selectors: list[dict[str, Any]] = Field(min_length=1)
    estimator: dict[str, Any] = Field(default_factory=lambda: {"kind": "mean"})
    predictor: dict[str, Any] | None = None  # for estimators that use predictions
    n: int | float

    @model_validator(mode="after")
    def _check(self) -> MethodSpec:
        if isinstance(self.n, float) and not 0 < self.n <= 1:
            raise ValueError("n given as a share must lie in (0, 1]")
        if not isinstance(self.n, float) and self.n < 1:
            raise ValueError("n given as a count must be at least 1")
        build_method(self.method_config())  # validates the selectors and the estimator
        return self

    def method_config(self) -> dict[str, Any]:
        config = {"name": self.name, "selectors": self.selectors, "estimator": self.estimator}
        if self.predictor is not None:
            config["predictor"] = self.predictor
        return config


class RunConfig(_Strict):
    """Everything that defines a run of models on benchmarks.

    definitions     the file that says what each benchmark is
    benchmarks      names from that file; one or many
    models          one or many; a plain string is a model name
    method          how items are chosen and the score estimated; without it every item is run
    history_strict  true (the default): a method learns only from results stored under the
                    benchmark's own definition. false: when there are fewer than `min_history`
                    such systems, it may borrow the history named in the benchmark's
                    `borrowed_history`, which was measured under another definition. The
                    output says which history was used
    history_mix     with `history_strict: false`: stack the two kinds into one history,
                    whatever the number of each. The systems measured under the benchmark's
                    own definition are then always part of any fit made on a subset
    min_history     how many systems with full results make a usable history
    on_error        `stop` (the default) ends the run at the first benchmark and model whose
                    calls fail; `continue` reports it and goes on. Either way, every score
                    obtained before the failure is kept
    dry_run         report what would be called, and call nothing
    """

    cache_dir: str = "data/cache"
    log_dir: str = "logs/inspect"
    definitions: str = "configs/benchmarks.yaml"
    benchmarks: list[str] = Field(min_length=1)
    models: list[ModelSpec] = Field(min_length=1)
    endpoint: EndpointSpec = Field(default_factory=EndpointSpec)
    method: MethodSpec | None = None
    history_strict: bool = True
    history_mix: bool = False
    min_history: int = Field(default=10, ge=1)
    level: float = Field(default=0.95, gt=0, lt=1)
    seed: int = 0
    on_error: Literal["stop", "continue"] = "stop"
    dry_run: bool = False
    output: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _plain_model_names(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("models"), list):
            models = [{"model": m} if isinstance(m, str) else m for m in data["models"]]
            return {**data, "models": models}
        return data

    @model_validator(mode="after")
    def _check(self) -> RunConfig:
        systems = [model.system for model in self.models]
        if len(set(systems)) != len(systems):
            raise ValueError("two models have the same provider and name")
        if len(set(self.benchmarks)) != len(self.benchmarks):
            raise ValueError("a benchmark is listed twice")
        if self.history_mix and self.history_strict:
            raise ValueError("history_mix needs history_strict: false")
        return self


def load_run(path: str | Path) -> RunConfig:
    """Read and validate a run config from a YAML file."""
    return RunConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def load_definitions(path: str | Path) -> dict[str, BenchmarkSpec]:
    """Read and validate the benchmark definitions from a YAML file: name -> definition."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must map benchmark names to their definitions")
    return {str(name): BenchmarkSpec.model_validate(spec) for name, spec in raw.items()}
