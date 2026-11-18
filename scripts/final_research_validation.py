from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from prime_bench.mteb_simulation import MTEBOfflineSimulation
from prime_bench.simulation import OfflineSimulation
from prime_bench.stats import SequentialStoppingEstimator
from prime_bench.types import Observation


def mc_uncertainty(successes: float, repetitions: int) -> tuple[float, float]:
    p = successes / repetitions
    se = np.sqrt(p * (1 - p) / repetitions)
    return p - 1.96 * se, p + 1.96 * se


def smallest_target_budget(fractions, absolute_errors, targets):
    out = {}
    for target in targets:
        candidates = [fraction for fraction, error in zip(fractions, absolute_errors) if error <= target]
        out[target] = min(candidates) if candidates else None
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config/research_models.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/final-research"))
    parser.add_argument("--repetitions", type=int, default=None)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    repetitions = args.repetitions or int(config["repetitions"])
    base_seed = int(config["independent_seed_base"])
    fractions = tuple(config["sample_fractions"])
    seeds = np.random.default_rng(base_seed).choice(np.iinfo(np.int64).max,
                                                     size=repetitions, replace=False).tolist()

    rng = np.random.default_rng(base_seed)
    mmlu = np.zeros(1000)
    rare = rng.choice(1000, 20, replace=False)
    mmlu[rare] = 1.0
    variable = rng.choice(np.setdiff1d(np.arange(1000), rare), 220, replace=False)
    mmlu[variable] = 1.0
    strata = np.array(["unequal-small"] * 100 + ["unequal-large"] * 900)

    sts_rng = np.random.default_rng(base_seed + 1)
    labels = sts_rng.uniform(-1.0, 1.0, 1362)
    predictions = labels + sts_rng.normal(0.0, 0.35, 1362)

    retrieval_labels = np.zeros(1000)
    retrieval_labels[rng.choice(1000, 150, replace=False)] = 1.0

    final_rows = []
    summary = {"seed_base": base_seed, "repetitions": repetitions,
               "fractions": list(fractions), "benchmarks": {}, "live_gpu_status": {
                   "cuda_available": False, "llms_configured": len(config["llms"]),
                   "embedding_models_configured": len(config["embedding_models"]),
                   "live_experiments_completed": 0,
               }}

    benchmark_specs = {
        "MMLU-unequal-strata": (OfflineSimulation(mmlu, stratum_labels=strata,
                                                   benchmark_name="MMLU", metric_name="accuracy"),
                                {"srs": "srs", "stratified": "stratified", "adaptive": "adaptive"},
                                0.0, 1.0),
        "STS-cached-synthetic": (MTEBOfflineSimulation(predictions, labels,
                                                        task_name="STSBenchmark.v2", model_name="synthetic-cache"),
                                 {"srs": "srs"}, -1.0, 1.0),
        "Retrieval-query-synthetic": (OfflineSimulation(retrieval_labels,
                                                        benchmark_name="MTEB-Retrieval",
                                                        metric_name="ndcg_at_10"),
                                      {"srs": "srs"}, 0.0, 1.0),
    }

    for benchmark_name, (benchmark, strategies, metric_min, metric_max) in benchmark_specs.items():
        benchmark_summary = {}
        for strategy_name, strategy_key in strategies.items():
            curves = {key: [] for key in ("rmse", "bias", "coverage", "coverage_lo", "coverage_hi",
                                          "normalized", "interval_width")}
            budget_errors = {}
            absolute_errors_by_fraction = {}
            for fraction in fractions:
                if benchmark_name == "STS-cached-synthetic":
                    rows = benchmark.run_fixed(fraction, repetitions=repetitions, seeds=seeds)
                    estimates = np.asarray([r.point_estimate for r in rows])
                    intervals = [r.confidence_interval for r in rows]
                    population_score = benchmark.population_score
                    widths = np.asarray([hi - lo for lo, hi in intervals])
                else:
                    if hasattr(benchmark, "run_fixed"):
                        rows = benchmark.run_fixed(fraction, repetitions=repetitions, seeds=seeds,
                                                   strategy=strategy_key)
                    estimates = np.asarray([r.point_estimate for r in rows])
                    intervals = [r.confidence_interval for r in rows]
                    population_score = benchmark.population_score
                    widths = np.asarray([hi - lo for lo, hi in intervals])

                errors = np.abs(estimates - population_score)
                absolute_errors_by_fraction[fraction] = errors
                coverage = np.mean([lo <= population_score <= hi for lo, hi in intervals])
                coverage_lo, coverage_hi = mc_uncertainty(int(round(coverage * repetitions)), repetitions)
                scale = abs(population_score)
                if scale == 0:
                    scale = metric_max - metric_min
                normalized = np.mean(errors / scale) if scale else np.mean(errors)
                curves["rmse"].append(float(np.sqrt(np.mean(errors ** 2))))
                curves["bias"].append(float(np.mean(estimates - population_score)))
                curves["coverage"].append(float(coverage))
                curves["coverage_lo"].append(float(coverage_lo))
                curves["coverage_hi"].append(float(coverage_hi))
                curves["normalized"].append(float(normalized))
                curves["interval_width"].append(float(np.mean(widths)))
                budget_errors[fraction] = float(np.mean(errors))

                for r in rows:
                    final_rows.append({"benchmark": benchmark_name, "strategy": strategy_name,
                                       "sample_fraction": fraction, "sample_size": r.sample_size,
                                       "point_estimate": r.point_estimate,
                                       "confidence_interval_low": r.confidence_interval[0],
                                       "confidence_interval_high": r.confidence_interval[1],
                                       "standard_error": r.standard_error,
                                       "population_score": r.population_score,
                                       "covered": r.covered, "seed": r.seed,
                                       "matched_budget_units": r.sample_size,
                                       "gpu_compute_observation": "pending-no-cuda"})

            targets = config["estimation_error_targets"].get(
                "accuracy_absolute" if benchmark_name.startswith("MMLU") else
                "sts_absolute" if benchmark_name.startswith("STS") else
                "retrieval_absolute",
                0.05,
            )
            target_candidates = {target: smallest_target_budget(fractions,
                                [budget_errors[f] for f in fractions], [target])[target]
                                for target in (targets, targets / 2)}

            bootstrap_budgets = {str(target): [] for target in target_candidates}
            bootstrap_rng = np.random.default_rng(base_seed + 1000 + len(benchmark_name) + len(strategy_name))
            for target in target_candidates:
                for _ in range(500):
                    bootstrap_error = {}
                    for fraction in fractions:
                        values = absolute_errors_by_fraction[fraction]
                        resampled = bootstrap_rng.choice(values, size=len(values), replace=True)
                        bootstrap_error[fraction] = float(np.mean(resampled))
                    observed = next((fraction for fraction in fractions
                                     if bootstrap_error[fraction] <= target), None)
                    if observed is not None:
                        bootstrap_budgets[str(target)].append(observed)

            benchmark_summary[strategy_name] = {
                **curves,
                "population_score": float(population_score),
                "target_budgets": target_candidates,
                "target_budget_bootstrap_median": {
                    str(target): (float(np.median(values)) if values else None)
                    for target, values in bootstrap_budgets.items()
                },
                "target_budget_bootstrap_p05_p95": {
                    str(target): ([float(np.quantile(values, 0.05)), float(np.quantile(values, 0.95))]
                                  if values else None)
                    for target, values in bootstrap_budgets.items()
                },
            }

        summary["benchmarks"][benchmark_name] = benchmark_summary

    # Sequential stopping distributions for bounded MMLU outcomes.
    stopping = []
    stopping_estimator = SequentialStoppingEstimator(confidence_level=0.95, min_samples=20)
    stopping_population = OfflineSimulation(mmlu, stratum_labels=strata,
                                            benchmark_name="MMLU", metric_name="accuracy")
    for seed in seeds[:repetitions]:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(mmlu))
        observations = []
        stopped_at = len(mmlu)
        for i in order:
            observations.append(Observation("MMLU", "task", int(i), "accuracy", float(mmlu[i]), {}))
            if len(observations) >= 20:
                if stopping_estimator.should_stop(observations, target_margin=0.03,
                                                  metric_min=0.0, metric_max=1.0):
                    stopped_at = len(observations)
                    break
        stopping.append(stopped_at)
    stopping_summary = {
        "n": len(stopping), "mean": float(np.mean(stopping)), "median": float(np.median(stopping)),
        "p05": float(np.quantile(stopping, 0.05)), "p95": float(np.quantile(stopping, 0.95)),
        "min": int(np.min(stopping)), "max": int(np.max(stopping)),
    }

    csv_path = args.output / "final_results.csv"
    fieldnames = list(final_rows[0]) if final_rows else ["benchmark"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(final_rows)

    summary["sequential_stopping"] = stopping_summary
    (args.output / "final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Six primary curve plots plus sequential stopping distribution.
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for benchmark_name, benchmark_summary in summary["benchmarks"].items():
        for strategy_name, values in benchmark_summary.items():
            label = f"{benchmark_name}/{strategy_name}"
            axes[0, 0].plot(fractions, values["rmse"], marker="o", label=label)
            axes[0, 1].plot(fractions, values["bias"], marker="o", label=label)
            axes[0, 2].plot(fractions, values["coverage"], marker="o", label=label)
            axes[1, 0].plot(fractions, values["normalized"], marker="o", label=label)
            axes[1, 1].plot(fractions, values["interval_width"], marker="o", label=label)
    axes[0, 0].set(title="RMSE", xlabel="sample fraction", ylabel="RMSE")
    axes[0, 1].axhline(0, color="black", lw=0.5); axes[0, 1].set(title="Bias", xlabel="sample fraction", ylabel="bias")
    axes[0, 2].axhline(0.95, color="red", ls="--"); axes[0, 2].set(title="Coverage", xlabel="sample fraction", ylabel="coverage")
    axes[1, 0].set(title="Normalized estimation error", xlabel="sample fraction", ylabel="normalized error")
    axes[1, 1].set(title="Interval width", xlabel="sample fraction", ylabel="width")
    axes[1, 2].hist(stopping, bins=25)
    axes[1, 2].set(title="Sequential stopping distribution", xlabel="stopping sample size", ylabel="experiments")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(args.output / "final_validation_curves.png", dpi=180)
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
