# Test fixtures

## bestrand_reference_quick.csv

What the BestRand reference implementation selects on four of its bundled benchmarks
(ARC-Challenge, GSM8K, IFEval, TruthfulQA), for seeds 0 to 9 at its six budgets: 240 cases.
Each row gives the benchmark, the budget, the seed, the mean absolute error over the 20 test
models in percentage points, and the SHA-256 of the selected column indices (as little-endian
64-bit integers, in the order selected).

`tests/test_bestrand.py` checks that our implementation selects the same items. That test
needs the BestRand data (`scripts/fetch_bestrand.py`) and is skipped without it.

Source: rows of `tests/fixtures/quick_expected.csv` in https://github.com/George-Ling3/BestRand
at commit `bed4eaad90ab561e65d999b51cb94f7fcac0a60d`, method `BestRand` only. That repository is
released under the MIT licence, copyright its authors.
