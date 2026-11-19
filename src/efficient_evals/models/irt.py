"""Item response theory as tinyBenchmarks uses it: fitting, and the ability of a new system.

The model (Maia Polo et al., "tinyBenchmarks", ICML 2024) is a multidimensional 2PL:

    P(system l answers item i correctly) = sigmoid( sum_d ( a_id * theta_ld - b_i ) )

    a_i      discrimination of item i, one value per dimension (may be negative)
    b_i      difficulty of item i
    theta_l  ability of system l, one value per dimension

Fitting is done by py-irt (stochastic variational inference in Pyro) with the authors' model and
settings. Estimating the ability of a new system from a few items, and the choice of the number
of dimensions, are reimplemented here from the authors' experiment code
(github.com/felipemaiapolo/efficbench, `irt.py` and `experiments.py`).

A model can be fitted to one task (`fit_irt`) or to a suite of tasks together
(`fit_irt_suite`), which gives each task its part of one joint model.

The history does not have to be complete: where some systems lack a score on some items, the
model is fitted to the observed cells only.

Importing this module does not need py-irt; fitting does (`pip install -e ".[irt]"`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

from efficient_evals.data.focus import Focus
from efficient_evals.data.matrix import draw_systems
from efficient_evals.data.suite import Suite, suite_of

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]
BoolArray = npt.NDArray[np.bool_]
_CLIP = (
    30.0  # each dimension's contribution to the logit is clipped to +-30, as in the authors' code
)
_EPS = 1e-10
_CHUNK = 20_000_000  # cap on the temporary [system, item, dimension] array


@dataclass(frozen=True)
class IRTSettings:
    """How the IRT model is fitted. The defaults are those of the tinyBenchmarks experiments.

    dims        number of ability dimensions; None chooses among `candidates` by validation
    candidates  dimensions tried when `dims` is None
    systems     how many history systems to fit on, drawn at random with `seed`; None uses all.
                Fitting time grows in proportion. Systems a mixed history marks as preferred
                (the models run under the benchmark's own definition) are always included.
    epochs, lr  optimisation steps and learning rate of py-irt
    seed        seed of the fit and of the draw of systems
    device      "cpu" or "cuda"
    cache_dir   folder for fitted models; a fit with the same data and settings is loaded from
                there instead of being repeated. None keeps fits in memory only.
    focus       draw the `systems` mostly from around a place in the history's ranking, e.g.
                `{at: 0.95, width: 0.15, floor: 0.1}` (see `efficient_evals.data.focus`).
                None (the default) draws them evenly over the whole history
    scope       "task": a model per task, fitted to that task's history alone.
                "suite": one model fitted to all tasks of a suite together; each task then uses
                its items' part of it. Needs a history that belongs to a `Suite`.
    """

    dims: int | None = None
    candidates: tuple[int, ...] = (2, 5, 10, 15)
    systems: int | None = 300
    epochs: int = 2000
    lr: float = 0.1
    seed: int = 42
    device: str = "cpu"
    cache_dir: str | None = None
    scope: Literal["task", "suite"] = "task"
    focus: Focus | Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidates", tuple(int(d) for d in self.candidates))
        object.__setattr__(self, "focus", Focus.of(self.focus))
        if self.dims is not None and self.dims < 1:
            raise ValueError("dims must be at least 1")
        if self.dims is None and not self.candidates:
            raise ValueError("give `dims` or at least one candidate")
        if any(d < 1 for d in self.candidates):
            raise ValueError("candidate dimensions must be at least 1")
        if self.systems is not None and self.systems < 10:
            raise ValueError("an IRT fit needs at least 10 systems")
        if self.epochs < 1 or self.lr <= 0:
            raise ValueError("epochs and lr must be positive")
        if self.scope not in ("task", "suite"):
            raise ValueError(f"scope must be 'task' or 'suite', got '{self.scope}'")

    @classmethod
    def of(cls, value: IRTSettings | Mapping[str, Any] | None) -> IRTSettings:
        """Settings from a config mapping, existing settings, or the defaults."""
        if value is None:
            return cls()
        return value if isinstance(value, IRTSettings) else cls(**dict(value))


@dataclass(frozen=True)
class IRTModel:
    """A fitted model: item parameters, in the order of `item_ids`.

    `info` records how it was obtained: the dimension chosen, the validation errors, the mean
    variance of the training systems' scores (both used by gp-IRT), the threshold applied to
    graded scores, and an identifier of the fit. A model that is one task's part of a joint
    fit also has `info["suite"]`.
    """

    item_ids: tuple[str, ...]
    discrimination: FloatArray  # [item, dims]
    difficulty: FloatArray  # [item]
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.item_ids)
        if self.discrimination.ndim != 2 or self.discrimination.shape[0] != n:
            raise ValueError("discrimination must be [item, dims]")
        if self.difficulty.shape != (n,):
            raise ValueError("difficulty must have one value per item")

    @property
    def dims(self) -> int:
        return int(self.discrimination.shape[1])

    def item_features(self) -> FloatArray:
        """What tinyBenchmarks clusters on: each item's discriminations and its difficulty."""
        return np.column_stack([self.discrimination, self.difficulty])

    def probability(
        self, theta: npt.ArrayLike, positions: npt.ArrayLike | None = None
    ) -> FloatArray:
        """Chance of a right answer on the given items (all by default) for one ability vector."""
        ability = np.asarray(theta, dtype=np.float64).reshape(self.dims)
        a, b = self.discrimination, self.difficulty
        if positions is not None:
            where = np.asarray(positions, dtype=np.intp)
            a, b = a[where], b[where]
        return _curve(ability, a, b)

    def mean_probability(
        self, thetas: npt.ArrayLike, positions: npt.ArrayLike | None = None
    ) -> FloatArray:
        """Mean chance of a right answer over the given items, one value per ability vector."""
        abilities = np.asarray(thetas, dtype=np.float64).reshape(-1, self.dims)
        a, b = self.discrimination, self.difficulty
        if positions is not None:
            where = np.asarray(positions, dtype=np.intp)
            a, b = a[where], b[where]
        out = np.empty(len(abilities))
        step = max(1, _CHUNK // max(1, a.size))
        for start in range(0, len(abilities), step):
            block = abilities[start : start + step]
            z = np.clip(a[None, :, :] * block[:, None, :] - b[None, :, None], -_CLIP, _CLIP).sum(
                axis=2
            )
            out[start : start + step] = (1.0 / (1.0 + np.exp(-z))).mean(axis=1)
        return out

    def probabilities(self, thetas: npt.ArrayLike) -> FloatArray:
        """Chance of a right answer on every item, one row per ability vector: [system, item]."""
        abilities = np.asarray(thetas, dtype=np.float64).reshape(-1, self.dims)
        a, b = self.discrimination, self.difficulty
        out = np.empty((len(abilities), len(b)))
        step = max(1, _CHUNK // max(1, a.size))
        for start in range(0, len(abilities), step):
            block = abilities[start : start + step]
            z = np.clip(a[None, :, :] * block[:, None, :] - b[None, :, None], -_CLIP, _CLIP)
            out[start : start + step] = 1.0 / (1.0 + np.exp(-z.sum(axis=2)))
        return out

    def ability(self, responses: npt.ArrayLike, positions: npt.ArrayLike) -> FloatArray:
        """Maximum-likelihood ability of a system from its right/wrong answers on some items.

        As in the authors' code: start from zero, minimise the negative log-likelihood with
        BFGS, no prior. `positions` are the items' positions in this model.
        """
        y = np.asarray(responses, dtype=np.float64)
        where = np.asarray(positions, dtype=np.intp)
        if y.shape != where.shape:
            raise ValueError("one response per position is needed")
        return _max_likelihood_ability(self.discrimination[where], self.difficulty[where], y)

    def abilities(self, responses: npt.ArrayLike, positions: npt.ArrayLike) -> FloatArray:
        """`ability` for several systems: responses [system, item] -> abilities [system, dims]."""
        matrix = np.asarray(responses, dtype=np.float64)
        return np.stack([self.ability(row, positions) for row in matrix])


def _max_likelihood_ability(a: FloatArray, b: FloatArray, y: FloatArray) -> FloatArray:
    """The ability that maximises the likelihood of responses y on items with parameters a, b."""

    def loss(theta: FloatArray) -> tuple[float, FloatArray]:
        z_dim = a * theta[None, :] - b[:, None]
        inside = np.abs(z_dim) < _CLIP
        p = 1.0 / (1.0 + np.exp(-np.clip(z_dim, -_CLIP, _CLIP).sum(axis=1)))
        value = -float(np.sum(y * np.log(p + _EPS) + (1 - y) * np.log(1 - p + _EPS)))
        slope = -(y / (p + _EPS) - (1 - y) / (1 - p + _EPS)) * p * (1 - p)
        return value, (slope[:, None] * a * inside).sum(axis=0)

    found = minimize(loss, np.zeros(a.shape[1]), jac=True, method="BFGS")
    return np.asarray(found.x, dtype=np.float64)


def joint_abilities(parts: Sequence[tuple[IRTModel, npt.ArrayLike, npt.ArrayLike]]) -> FloatArray:
    """Abilities fitted to answers on items of several tasks at once: [system, dims].

    parts  one (model, positions, responses) per task: the task's model, the positions of the
           answered items in it, and the right/wrong responses [system, item] on them.
    The models must be the per-task parts of one joint fit (`fit_irt_suite`), because only
    then do their parameters share one ability space. The likelihood is the product over all
    the items of all the tasks; each system gets one ability vector.
    """
    if not parts:
        raise ValueError("no tasks given")
    fits = {model.info.get("fit") for model, _, _ in parts}
    if len(fits) != 1 or None in fits:
        raise ValueError(
            "one ability can be fitted across tasks only when their IRT models are parts of "
            "the same joint fit (irt: {scope: suite})"
        )
    a, b, y = [], [], []
    for model, positions, responses in parts:
        where = np.asarray(positions, dtype=np.intp)
        answers = np.asarray(responses, dtype=np.float64)
        if answers.ndim != 2 or answers.shape[1] != len(where):
            raise ValueError("responses must be [system, item], one column per position")
        a.append(model.discrimination[where])
        b.append(model.difficulty[where])
        y.append(answers)
    if len({len(block) for block in y}) != 1:
        raise ValueError("every task must have responses for the same systems")
    all_a, all_b, all_y = np.concatenate(a), np.concatenate(b), np.concatenate(y, axis=1)
    return np.stack([_max_likelihood_ability(all_a, all_b, row) for row in all_y])


def _curve(theta: FloatArray, a: FloatArray, b: FloatArray) -> FloatArray:
    z = np.clip(a * theta[None, :] - b[:, None], -_CLIP, _CLIP).sum(axis=1)
    return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=np.float64)


# ---------------------------------------------------------------------------- preparing scores


def _observed(mask: npt.ArrayLike | None, shape: tuple[int, ...]) -> BoolArray | None:
    """The mask of observed cells, or None when every cell is observed."""
    if mask is None:
        return None
    seen = np.asarray(mask, dtype=bool)
    if seen.shape != shape:
        raise ValueError("mask must have the shape of the scores")
    return None if bool(seen.all()) else seen


def binarise(
    scores: npt.ArrayLike, mask: npt.ArrayLike | None = None
) -> tuple[npt.NDArray[np.uint8], float | None]:
    """Right/wrong responses for the IRT model, and the threshold used (None if already binary).

    Graded scores are cut at the threshold c for which the share of a system's scores above c
    is closest, on average over the systems, to that system's mean score (the authors' rule).

    `mask` marks the observed cells (all of them when None). Unobserved cells take no part in
    the rule, whatever they hold, and come back as 0.
    """
    values = np.asarray(scores, dtype=np.float64)
    seen = _observed(mask, values.shape)
    binary = (values == 0) | (values == 1)
    if bool((binary if seen is None else binary[seen]).all()):
        return (values if seen is None else np.where(seen, values, 0.0)).astype(np.uint8), None
    grid = np.linspace(0.01, 0.99, 1000)
    if seen is None:
        means = values.mean(axis=1)
        gaps = [float(np.mean(np.abs((values > c).mean(axis=1) - means))) for c in grid]
    else:
        counts = seen.sum(axis=1)
        rows = counts > 0
        means = np.where(seen, values, 0.0).sum(axis=1)[rows] / counts[rows]
        gaps = [
            float(np.mean(np.abs(((values > c) & seen).sum(axis=1)[rows] / counts[rows] - means)))
            for c in grid
        ]
    threshold = float(grid[int(np.argmin(gaps))])
    above = values > threshold
    return (above if seen is None else above & seen).astype(np.uint8), threshold


# ---------------------------------------------------------------------------- fitting with py-irt


def fit_2pl(
    responses: npt.ArrayLike,
    dims: int,
    *,
    mask: npt.ArrayLike | None = None,
    epochs: int = 2000,
    lr: float = 0.1,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Fit the model to right/wrong responses [system, item] with py-irt.

    `mask` marks the observed cells (all of them when None). With every cell observed, the
    model computes the likelihood from one matrix product. With some missing, only the observed
    (system, item) pairs are given to the model, which then looks parameters up per observation;
    whatever the unobserved cells of `responses` hold is ignored. Every system and every item
    needs at least one observed response.

    Returns discriminations [item, dims], difficulties [item] and the training systems'
    abilities [system, dims], at the step with the lowest loss, as py-irt reports them.
    """
    try:
        import pyro
        from py_irt.config import IrtConfig
        from py_irt.dataset import Dataset
        from py_irt.training import IrtModelTrainer

        from ._pyro_2pl import TinyBenchmarks2PL
    except ImportError as problem:  # pragma: no cover - depends on the environment
        raise ImportError(
            'fitting an IRT model needs py-irt: install the extra with `pip install -e ".[irt]"`'
        ) from problem

    y = np.asarray(responses)
    if y.ndim != 2:
        raise ValueError("responses must be a [system, item] matrix of 0s and 1s")
    seen = _observed(mask, y.shape)
    observed = y if seen is None else y[seen]
    if not bool(((observed == 0) | (observed == 1)).all()):
        raise ValueError("responses must be a [system, item] matrix of 0s and 1s")
    n_systems, n_items = y.shape
    if seen is None:
        # every (system, item) pair, systems outermost: the order the model's fast path expects
        subject_index = np.repeat(np.arange(n_systems), n_items)
        item_index = np.tile(np.arange(n_items), n_systems)
    else:
        empty_items = int((~seen.any(axis=0)).sum())
        empty_systems = int((~seen.any(axis=1)).sum())
        if empty_items or empty_systems:
            raise ValueError(
                f"{empty_items} items and {empty_systems} systems have no observed response in "
                "the data given to the fit; drop them first"
            )
        # the observed pairs only, systems outermost
        subject_index, item_index = np.nonzero(seen)
    systems = [str(i) for i in range(n_systems)]
    items = [str(j) for j in range(n_items)]
    dataset = Dataset.model_construct(
        item_ids=set(items),
        subject_ids=set(systems),
        item_id_to_ix={name: j for j, name in enumerate(items)},
        ix_to_item_id=dict(enumerate(items)),
        subject_id_to_ix={name: i for i, name in enumerate(systems)},
        ix_to_subject_id=dict(enumerate(systems)),
        observation_subjects=subject_index.tolist(),
        observation_items=item_index.tolist(),
        observations=observed.astype(np.float64).ravel().tolist(),
        training_example=[True] * len(subject_index),
        anchor_items=None,
    )
    _quiet_py_irt()
    pyro.set_rng_seed(seed)
    config = IrtConfig(
        model_type=TinyBenchmarks2PL,
        epochs=epochs,
        dims=dims,
        lr=lr,
        priors="hierarchical",
        seed=seed,
        deterministic=True,
        log_every=max(epochs, 1),
    )
    trainer = IrtModelTrainer(
        data_path=Path("unused"), config=config, dataset=dataset, verbose=False
    )
    trainer.train(device=device)
    best = trainer.best_params
    assert best is not None
    return (
        np.asarray(best["disc"], dtype=np.float64).reshape(n_items, dims),
        np.asarray(best["diff"], dtype=np.float64).reshape(n_items),
        np.asarray(best["ability"], dtype=np.float64).reshape(n_systems, dims),
    )


def _quiet_py_irt() -> None:
    """py-irt prints progress through rich consoles; turn them off."""
    import importlib

    for name in (
        "py_irt.training",
        "py_irt.anchor_utils",
        "py_irt.dataset",
        "py_irt.models.abstract_model",
    ):
        try:
            console = getattr(importlib.import_module(name), "console", None)
        except ImportError:  # pragma: no cover
            continue
        if console is not None:
            console.quiet = True


# ---------------------------------------------------------------------------- the full recipe


def prediction_errors(
    discrimination: FloatArray,
    difficulty: FloatArray,
    responses: npt.ArrayLike,
    scores: npt.ArrayLike,
    groups: Sequence[npt.ArrayLike],
    mask: npt.ArrayLike | None = None,
) -> FloatArray:
    """How well item parameters predict held-out systems, as the authors measure it.

    For each held-out system: estimate its ability from every second item (all the
    even-numbered columns, whatever group they are in), predict its mean score on the other
    items, and compare with its actual mean score there. The comparison is made separately for
    each group of columns (a task), and the mean absolute difference over the systems is
    returned for each group.

    With a `mask` of observed cells, each system uses the items it was observed on. A system
    with no score on one of the two halves is left out (for a group: no score on that group's
    odd-numbered items).
    """
    y, s = np.asarray(responses, dtype=np.float64), np.asarray(scores, dtype=np.float64)
    model = IRTModel(tuple(str(j) for j in range(y.shape[1])), discrimination, difficulty)
    parity = np.arange(y.shape[1]) % 2
    even = np.flatnonzero(parity == 0)
    odd_of = [g[parity[g] == 1] for g in (np.asarray(group, dtype=np.intp) for group in groups)]
    if any(len(odd) == 0 for odd in odd_of):
        raise ValueError("every task needs at least two items")
    observed = _observed(mask, y.shape)
    if observed is None:
        thetas = model.abilities(y[:, even], even)
        return np.array(
            [
                float(np.mean(np.abs(model.mean_probability(thetas, odd) - s[:, odd].mean(axis=1))))
                for odd in odd_of
            ]
        )
    gaps: list[list[float]] = [[] for _ in odd_of]
    for row in range(len(y)):
        seen = even[observed[row, even]]
        if len(seen) == 0:
            continue
        theta = model.ability(y[row, seen], seen)
        for g, odd in enumerate(odd_of):
            unseen = odd[observed[row, odd]]
            if len(unseen):
                predicted = float(model.probability(theta, unseen).mean())
                gaps[g].append(abs(predicted - float(s[row, unseen].mean())))
    if any(not found for found in gaps):
        raise ValueError("no held-out system has scores on both halves of the items")
    return np.array([float(np.mean(found)) for found in gaps])


def prediction_error(
    discrimination: FloatArray,
    difficulty: FloatArray,
    responses: npt.ArrayLike,
    scores: npt.ArrayLike,
    mask: npt.ArrayLike | None = None,
) -> float:
    """`prediction_errors` for a single task: one number."""
    everything = [np.arange(np.asarray(responses).shape[1])]
    return float(
        prediction_errors(discrimination, difficulty, responses, scores, everything, mask)[0]
    )


def _score_variance(scores: FloatArray, mask: BoolArray | None) -> float:
    """Mean, over systems, of the variance of a system's scores across the items it has."""
    if mask is None:
        return float(scores.var(axis=1).mean())
    counts = mask.sum(axis=1)
    rows = counts > 0
    kept, seen, n = scores[rows], mask[rows], counts[rows]
    means = np.where(seen, kept, 0.0).sum(axis=1) / n
    spread = np.where(seen, (kept - means[:, None]) ** 2, 0.0).sum(axis=1) / n
    return float(spread.mean())


@dataclass(frozen=True)
class _Block:
    """One task's share of the data a model is fitted to."""

    name: str
    item_ids: tuple[str, ...]
    frame_hash: str
    scores: FloatArray  # [training system, item]; 0 in unobserved cells
    mask: BoolArray | None  # observed cells; None when all are


def _block(name: str, history: ScoreMatrix, rows: IntArray) -> _Block:
    scores = np.asarray(history.scores[rows], dtype=np.float64)
    mask = None if history.mask is None else _observed(history.mask[rows], scores.shape)
    if mask is not None:
        scores = np.where(mask, scores, 0.0)  # whatever an unobserved cell holds is not a score
    return _Block(name, history.frame.item_ids, history.frame.frame_hash, scores, mask)


def _fit_blocks(
    blocks: Sequence[_Block], settings: IRTSettings, suite: str | None
) -> list[IRTModel]:
    """The tinyBenchmarks recipe on one or several tasks' data; one model per task.

    With several tasks the items are placed side by side and fitted as one model, as the
    authors do for a leaderboard: the threshold for graded scores, the validation error and the
    score variance are computed per task, and the dimension is chosen on the validation error
    averaged over the tasks with equal weight.
    """
    fit_id = _digest(blocks, settings, suite)
    path = None if settings.cache_dir is None else Path(settings.cache_dir) / f"irt-{fit_id}.npz"
    cached = _load(path, blocks)
    if cached is not None:
        return cached

    thresholded = [binarise(block.scores, block.mask) for block in blocks]
    responses = np.concatenate([made for made, _ in thresholded], axis=1)
    scores = np.concatenate([block.scores for block in blocks], axis=1)
    mask: BoolArray | None = None
    if any(block.mask is not None for block in blocks):
        mask = np.concatenate(
            [
                np.ones(block.scores.shape, dtype=bool) if block.mask is None else block.mask
                for block in blocks
            ],
            axis=1,
        )
    edges = np.cumsum([0] + [len(block.item_ids) for block in blocks])
    groups = [np.arange(edges[g], edges[g + 1]) for g in range(len(blocks))]

    held_out = np.arange(0, len(scores), 5)
    kept = np.setdiff1d(np.arange(len(scores)), held_out)
    mask_kept = None if mask is None else mask[kept]
    mask_held_out = None if mask is None else mask[held_out]
    fit = partial(
        fit_2pl, epochs=settings.epochs, lr=settings.lr, seed=settings.seed, device=settings.device
    )
    candidates = (settings.dims,) if settings.dims is not None else settings.candidates
    by_task: dict[int, FloatArray] = {}
    for d in candidates:
        a, b, _ = fit(responses[kept], d, mask=mask_kept)
        by_task[d] = prediction_errors(
            a, b, responses[held_out], scores[held_out], groups, mask_held_out
        )
    errors = {d: float(found.mean()) for d, found in by_task.items()}  # tasks weigh equally
    best = min(errors.values())
    dims = next(d for d in candidates if errors[d] - best < 0.0025)

    a, b, _ = fit(responses, dims, mask=mask)
    models = []
    for g, block in enumerate(blocks):
        info: dict[str, Any] = {
            "dims": dims,
            "validation_errors": {int(d): float(found[g]) for d, found in by_task.items()},
            "validation_error": float(by_task[dims][g]),
            "score_variance": _score_variance(block.scores, block.mask),
            "threshold": thresholded[g][1],
            "systems": int(len(scores)),
            "complete": block.mask is None,
            "observed": 1.0 if block.mask is None else float(block.mask.mean()),
            "settings": {k: v for k, v in asdict(settings).items() if k != "cache_dir"},
            "fit": fit_id,
        }
        if suite is not None:
            info["suite"] = {
                "name": suite,
                "task": block.name,
                "tasks": [other.name for other in blocks],
                "items": int(edges[-1]),
                # what the dimension was chosen on: the mean over the tasks
                "validation_errors": {int(d): e for d, e in errors.items()},
            }
        # through JSON, as it will read back from disk, so a cached model equals a fresh one
        models.append(
            IRTModel(
                block.item_ids,
                np.ascontiguousarray(a[groups[g]]),
                np.ascontiguousarray(b[groups[g]]),
                json.loads(json.dumps(info)),
            )
        )
    _save(path, models)
    return models


def fit_irt(history: ScoreMatrix, settings: IRTSettings | None = None) -> IRTModel:
    """The tinyBenchmarks recipe on the full results of past systems, for one task.

    1. Draw `settings.systems` training systems (all if None).
    2. Turn graded scores into right/wrong responses.
    3. Hold out every fifth training system. For each candidate dimension, fit on the others
       and measure the prediction error on the held-out ones. Keep the smallest dimension
       whose error is within 0.0025 of the best. (With `dims` given, only that one is tried.)
    4. Fit the final model on all training systems with the chosen dimension.

    The validation error of the chosen dimension and the mean variance of the training
    systems' scores are stored in `info`; gp-IRT needs both. That error is measured on history
    systems only. It is not an evaluation on target systems and needs no ground truth for them.

    The history may be incomplete. Every step then uses the observed cells only: the fits
    (see `fit_2pl`), the threshold for graded scores, the prediction error and the variance.
    Complete data takes the faster computation automatically; `info["complete"]` says which
    case applied and `info["observed"]` gives the share of cells observed.
    """
    settings = settings or IRTSettings()
    if settings.scope == "suite":
        raise ValueError("these settings ask for a fit over a suite; use fit_irt_suite or irt_for")
    rows = _training_rows(history, settings, history.truth())
    return _fit_blocks([_block("", history, rows)], settings, None)[0]


def fit_irt_suite(suite: Suite, settings: IRTSettings | None = None) -> dict[str, IRTModel]:
    """One model fitted to all tasks of a suite together; returns each task's part of it.

    The recipe is that of `fit_irt`, with the tasks' items side by side (see `_fit_blocks`
    for what is done per task). All tasks share the training systems, the dimension and the
    ability space, so one ability vector predicts a system on every task. Each returned model
    holds its own task's item parameters, threshold, validation error and score variance.
    """
    settings = settings or IRTSettings(scope="suite")
    # a system's place in the ranking is its mean score over the suite's tasks
    overall = np.mean(list(suite.truth().values()), axis=0)
    rows = _training_rows(suite[suite.task_names[0]], settings, overall)
    blocks = [_block(task, suite[task], rows) for task in suite.task_names]
    models = _fit_blocks(blocks, settings, suite.name)
    return dict(zip(suite.task_names, models, strict=True))


def irt_for(
    history: ScoreMatrix, settings: IRTSettings | Mapping[str, Any] | None = None
) -> IRTModel:
    """The model for this history and these settings: fitted once, then reused.

    With `scope: suite`, the history must be a task of a `Suite`; the model is that task's
    part of the suite's joint fit, which is made once for the whole suite.
    """
    resolved = IRTSettings.of(settings)
    if resolved.scope == "suite":
        link = suite_of(history)
        if link is None:
            raise ValueError(
                "these IRT settings ask for a model fitted over a suite of tasks "
                "(scope: suite), but this history is not part of a suite"
            )
        suite, task = link
        return suite.cached(("irt", resolved), lambda: fit_irt_suite(suite, resolved))[task]
    return history.cached(("irt", resolved), lambda: fit_irt(history, resolved))


def _training_rows(history: ScoreMatrix, settings: IRTSettings, scores: npt.ArrayLike) -> IntArray:
    """The systems a model is fitted on: `settings.systems` of them, drawn with the fit's seed.

    Systems the history marks as preferred (`ScoreMatrix.prefer`) are always among them, and
    with `settings.focus` the others are drawn mostly from around a place in the ranking by
    `scores`.
    """
    assert settings.focus is None or isinstance(settings.focus, Focus)
    rng = np.random.default_rng(settings.seed)
    return draw_systems(history, settings.systems, rng, focus=settings.focus, scores=scores)


def _digest(blocks: Sequence[_Block], settings: IRTSettings, suite: str | None) -> str:
    """Identifier of a fit: exactly these items, scores, observed cells and settings."""
    digest = hashlib.sha256()
    for block in blocks:
        digest.update(block.name.encode())
        digest.update(block.frame_hash.encode())
        digest.update(np.ascontiguousarray(block.scores).tobytes())
        if block.mask is not None:
            digest.update(np.packbits(block.mask).tobytes())
    if suite is not None:
        digest.update(f"suite:{suite}".encode())
    digest.update(
        json.dumps(
            {k: v for k, v in asdict(settings).items() if k != "cache_dir"}, sort_keys=True
        ).encode()
    )
    return digest.hexdigest()[:20]


def _load(path: Path | None, blocks: Sequence[_Block]) -> list[IRTModel] | None:
    if path is None or not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            infos = json.loads(str(archive["info"]))
            a, b = archive["discrimination"], archive["difficulty"]
        edges = np.cumsum([0] + [len(block.item_ids) for block in blocks])
        if len(infos) != len(blocks) or len(a) != edges[-1]:
            return None
        return [
            IRTModel(
                block.item_ids, a[edges[g] : edges[g + 1]], b[edges[g] : edges[g + 1]], infos[g]
            )
            for g, block in enumerate(blocks)
        ]
    except (OSError, ValueError, KeyError):  # unreadable or half-written: fit again
        return None


def _save(path: Path | None, models: Sequence[IRTModel]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        np.savez_compressed(
            handle,
            discrimination=np.concatenate([model.discrimination for model in models]),
            difficulty=np.concatenate([model.difficulty for model in models]),
            info=np.array(json.dumps([dict(model.info) for model in models])),
        )


def positions_in(model: IRTModel, item_ids: Sequence[str]) -> IntArray:
    """Positions of the given items in the model's item order."""
    index = {name: j for j, name in enumerate(model.item_ids)}
    return np.fromiter((index[i] for i in item_ids), dtype=np.intp, count=len(item_ids))
