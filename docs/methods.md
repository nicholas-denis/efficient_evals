# Adding a selector or an estimator

The concepts (frame, score matrix, parts, selections, methods, plans, results) are explained
in the [Wiki section of the README](../README.md#wiki). This page is the how-to for extending
them.

## Adding a selector

A selector is any object with a `needs_history` attribute and a `select` method that returns a
`Part`. It must draw only from the items not in `exclude`, and use the `rng` it is given.

```python
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from efficient_evals.data import ItemFrame, ScoreMatrix
from efficient_evals.select import Part


@dataclass(frozen=True)
class HardestItems:
    """Take the n items that past systems got wrong most often."""

    needs_history: bool = True

    def select(
        self,
        frame: ItemFrame,
        n: int | None,
        *,
        history: ScoreMatrix | None,
        rng: np.random.Generator,
        exclude: Collection[str] | None = None,
    ) -> Part:
        assert history is not None and n is not None
        taken = set(exclude or ())
        pool = [i for i in frame.item_ids if i not in taken]
        difficulty = 1 - history.values(pool).mean(axis=0)
        chosen = [pool[j] for j in np.argsort(-difficulty, kind="stable")[:n]]
        return Part.take_all(chosen, design="hardest", pool_size=len(pool))
```

Rules:

- For items the method always takes, return `Part.take_all(ids, design=..., pool_size=...)`.
- For a random design, return `Part.probability(ids, pi, design=..., pool_size=...)` with the
  true inclusion probabilities. For a simple random sample of n items from a pool of P items,
  that is n/P.
- `pool_size` is the number of items the selector could draw from: `frame.N` minus the size of
  `exclude`, unless the selector restricts itself further.
- Put anything needed to reproduce or explain the choice in `meta` (seed, configuration,
  weights for the estimator).
- Work that depends only on the history (a clustering, a fitted model, a choice of probes)
  should go through `history.cached(key, compute)`, so that it is done once per history and
  not once per replication of a replay.

A quick one-off needs no class: `Custom(function)` wraps a function taking
`(frame, n, history, rng, exclude)` that returns a list of ids or a `Part`.

## Adding an estimator

An estimator has `supports(selection)` and `fit(selection, frame, history=...)`. `fit` returns
an object with `estimate(y, level=..., method=...)`, where `y` is aligned with
`selection.item_ids`.

- Return `False` from `supports` for any selection the estimator isn't valid for.
  `Method.plan` then raises instead of producing a wrong number.
- Do the expensive work (model fitting, weights) in `fit`. One plan is reused for many systems.
- Claim `interval_kind="design"` only when `selection.covered` is true and the interval follows
  from the inclusion probabilities.
- Use `check_scores(y, selection)` from `efficient_evals.estimate.base` to validate the input.

`efficient_evals.estimate.mean` is the smallest complete example.

## Registering for configs

```python
from efficient_evals import registry

registry.register_selector("hardest", HardestItems)
```

After this, `{kind: hardest}` works in a method config passed to `build_method`. Keyword
arguments in the config are passed to the class.

## Testing a new method

- Use `simulate_irt` for data with a known truth; the tests in `tests/test_foundations.py` show
  the pattern.
- For an estimator that claims to be unbiased, check that the mean error over many random
  selections is within two Monte Carlo standard errors of zero.
- For an interval of kind `design`, check that a 95% interval covers the truth between 93% and
  97% of the time over at least 1,000 selections.
