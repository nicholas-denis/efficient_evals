"""Check, and where needed build, the item maps that line a benchmark up with borrowed history.

    uv run --no-sync python scripts/item_maps.py check            # every benchmark in configs/benchmarks.yaml
    uv run --no-sync python scripts/item_maps.py build gsm8k      # writes configs/item_maps/gsm8k_*.csv

A benchmark definition may name a `borrowed_history`: results for the same questions measured
under another definition (downloaded leaderboard data). Its `items` entry says how our item ids
(Inspect's sample ids) translate into the ids those results are stored under. That entry is a
claim that two ids are the same question. This script tests the claim against the question
text kept with the downloaded data, and reports for how many items the text agrees.

`check` loads each benchmark's Inspect task (which downloads its dataset on first use) and
compares the text of every mapped item. `build` makes a map by matching text, for benchmarks
whose two sides share no usable id (GSM8K: the leaderboard numbered the questions in an order
of its own).

Needs the inspect extra and the downloaded datasets under data/v0 (scripts/fetch_*.py).
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Callable
from pathlib import Path

import pyarrow.parquet as pq

from efficient_evals.adapters.inspect import InspectBackend
from efficient_evals.data import ResultCache
from efficient_evals.run import load_definitions
from efficient_evals.run.history import borrowed_items


def squeeze(text: str) -> str:
    return " ".join(text.split())


def last_question(prompt: str) -> str:
    """The question itself, from a few-shot prompt that ends 'Question: ... Answer:'."""
    question = prompt.rsplit("Question: ", 1)[-1]
    return question[: question.rfind("Answer:")] if "Answer:" in question else question


# benchmark -> (file with the downloaded items, column holding their cache item id, how to get
# the question from the stored text)
TEXT_SOURCES: dict[str, tuple[str, str, Callable[[str], str]]] = {
    "mmlu_pro": ("data/v0/helm_capabilities/mmlu_pro/items.parquet", "item_id", str),
    "ifeval": ("data/v0/helm_capabilities/ifeval/items.parquet", "item_id", str),
    "gsm8k": ("data/v0/bestrand/gsm8k/items.parquet", "source_index", last_question),
}


def cached_questions(benchmark: str) -> dict[str, str]:
    path, id_column, question = TEXT_SOURCES[benchmark]
    rows = pq.read_table(path).to_pylist()
    return {str(row[id_column]): squeeze(question(row["text"])) for row in rows if row.get("text")}


def sample_questions(backend: InspectBackend, spec: object) -> dict[str, str]:
    ids = list(backend.item_ids(spec))  # type: ignore[arg-type]
    _, samples = backend._task(spec)  # type: ignore[arg-type]
    return {
        i: squeeze(samples[i].input if isinstance(samples[i].input, str) else str(samples[i].input))
        for i in ids
    }


def check(names: list[str], definitions: str, cache_dir: str) -> int:
    specs = load_definitions(definitions)
    backend = InspectBackend()
    cache = ResultCache(cache_dir)
    bad = 0
    try:
        for name in names or [n for n, s in specs.items() if s.borrowed_history and s.runnable]:
            spec = specs[name]
            try:
                ours = sample_questions(backend, spec)
            except Exception as problem:  # noqa: BLE001 - reported per benchmark
                print(f"{name}: could not load the Inspect task: {problem}")
                bad += 1
                continue
            _, context, mapping = borrowed_items(cache, spec, list(ours))
            line = f"{name}: {len(ours):,d} samples; {len(mapping):,d} mapped to cached results ({context.get('harness')})"
            if name not in TEXT_SOURCES:
                print(line + "; no stored text to check against")
                continue
            theirs = cached_questions(name)
            compared = [(o, t) for o, t in mapping.items() if t in theirs]
            agree = sum(
                ours[o] == theirs[t] or ours[o] in theirs[t] or theirs[t] in ours[o]
                for o, t in compared
            )
            print(line + f"; text compared for {len(compared):,d}, same question for {agree:,d}")
            if agree != len(compared) or not compared:
                bad += 1
                wrong = next(((o, t) for o, t in compared if ours[o] != theirs[t]), None)
                if wrong:
                    print(f"   e.g. ours {wrong[0]!r}: {ours[wrong[0]][:70]!r}")
                    print(f"        theirs {wrong[1]!r}: {theirs[wrong[1]][:70]!r}")
    finally:
        cache.close()
    return 1 if bad else 0


def build(name: str, definitions: str, out_dir: str) -> int:
    """Match every cached item to the one sample with the same question text."""
    spec = load_definitions(definitions)[name]
    if spec.borrowed_history is None:
        print(f"{name} names no borrowed_history")
        return 1
    ours = sample_questions(InspectBackend(), spec)
    by_text: dict[str, list[str]] = {}
    for item, text in ours.items():
        by_text.setdefault(text, []).append(item)
    rows, unmatched, ambiguous = [], 0, 0
    for theirs, text in cached_questions(name).items():
        hits = by_text.get(text, [])
        if len(hits) == 1:
            rows.append((hits[0], theirs))
        elif hits:
            ambiguous += 1
        else:
            unmatched += 1
    harness = str(spec.borrowed_history.context.get("harness", "borrowed"))
    out = Path(out_dir) / f"{name}_{harness}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item_id", "source_item_id"])
        writer.writerows(sorted(rows, key=lambda r: (len(r[1]), r[1])))
    print(
        f"{name}: {len(rows):,d} items matched by question text, {unmatched} unmatched, {ambiguous} ambiguous -> {out}"
    )
    return 0 if rows and not unmatched and not ambiguous else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("action", choices=["check", "build"])
    ap.add_argument(
        "benchmarks", nargs="*", help="benchmark names; all with a borrowed history if omitted"
    )
    ap.add_argument("--definitions", default="configs/benchmarks.yaml")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--out-dir", default="configs/item_maps")
    args = ap.parse_args()
    if args.action == "check":
        return check(args.benchmarks, args.definitions, args.cache_dir)
    if not args.benchmarks:
        ap.error("build needs a benchmark name")
    return max(build(name, args.definitions, args.out_dir) for name in args.benchmarks)


if __name__ == "__main__":
    sys.exit(main())
