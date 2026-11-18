import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from prime_bench.mteb_simulation import MTEBOfflineSimulation
from prime_bench.simulation import research_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=500)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20261118)
    labels = rng.uniform(-1.0, 1.0, 1362)
    predictions = labels + rng.normal(0.0, 0.35, 1362)
    simulation = MTEBOfflineSimulation(predictions, labels,
                                       task_name="STSBenchmark.v2-synthetic-cache",
                                       model_name="offline-correlated-model")

    fractions = (0.05, 0.10, 0.20, 0.40, 0.60, 1.00)
    rmse, bias, normalized, coverage = [], [], [], []
    for fraction in fractions:
        rows = simulation.run_fixed(fraction, args.repetitions, range(args.repetitions))
        metrics = research_metrics(
            [r.point_estimate for r in rows], simulation.population_score,
            [r.confidence_interval for r in rows], -1.0, 1.0,
        )
        rmse.append(metrics["rmse"])
        bias.append(metrics["bias"])
        normalized.append(metrics["normalized_estimation_error"])
        coverage.append(metrics["coverage"])

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.5))
    for ax, values, title in zip(axes,
                                  (rmse, bias, normalized, coverage),
                                  ("RMSE", "Bias", "Normalized error", "Coverage")):
        ax.plot(fractions, values, marker="o")
        ax.set(title=title, xlabel="sample fraction")
    axes[1].axhline(0.0, color="black", lw=0.5)
    axes[3].axhline(0.95, color="red", ls="--", label="nominal")
    axes[3].legend()
    fig.suptitle("STS pair-level offline sample efficiency")
    fig.tight_layout()
    fig.savefig(args.output / "mteb_sts_efficiency.png", dpi=150)
    plt.close(fig)

    print("MTEB STS offline sample-efficiency simulation")
    print("native full-pair Spearman:", simulation.population_score)
    for fraction, r, b, n, c in zip(fractions, rmse, bias, normalized, coverage):
        print(f"  fraction={fraction:.2f} RMSE={r:.4f} bias={b:.4f} normalized={n:.4f} coverage={c:.4f}")


if __name__ == "__main__":
    main()
