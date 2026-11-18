import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from prime_bench.simulation import OfflineSimulation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20261118)
    outcomes = np.zeros(1000)
    rare = rng.choice(1000, 20, replace=False)
    outcomes[rare] = 1.0
    variable = rng.choice(np.setdiff1d(np.arange(1000), rare), 200, replace=False)
    outcomes[variable] = 1.0
    labels = np.array(["unequal-small"] * 100 + ["unequal-large"] * 900)

    fractions = (0.02, 0.05, 0.10, 0.20, 0.40)
    for strategy in ("srs", "stratified", "adaptive"):
        rmse, bias, coverage = [], [], []
        for fraction in fractions:
            simulation = OfflineSimulation(outcomes, stratum_labels=labels)
            rows = simulation.run_fixed(fraction, repetitions=args.repetitions,
                                        seeds=range(args.repetitions), strategy=strategy)
            estimates = np.array([r.point_estimate for r in rows])
            rmse.append(float(np.sqrt(np.mean((estimates - simulation.population_score) ** 2))))
            bias.append(float(np.mean(estimates - simulation.population_score)))
            coverage.append(float(np.mean([r.covered for r in rows])))

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        axes[0].plot(fractions, rmse, marker="o"); axes[0].set(title="RMSE", xlabel="sample fraction", ylabel="RMSE")
        axes[1].plot(fractions, bias, marker="o"); axes[1].axhline(0, color="black", lw=0.5); axes[1].set(title="Bias", xlabel="sample fraction", ylabel="bias")
        axes[2].plot(fractions, coverage, marker="o"); axes[2].axhline(0.95, color="red", ls="--", label="nominal")
        axes[2].set(title="Confidence interval coverage", xlabel="sample fraction", ylabel="coverage"); axes[2].legend()
        fig.suptitle(f"Offline Monte Carlo: {strategy}")
        fig.tight_layout()
        fig.savefig(args.output / f"{strategy}_offline_validation.png", dpi=150)
        plt.close(fig)

        mc_se = np.sqrt(np.array(coverage) * (1 - np.array(coverage)) / args.repetitions)
        print(strategy)
        for fraction, r, b, c, se in zip(fractions, rmse, bias, coverage, mc_se):
            print(f"  fraction={fraction:.2f} RMSE={r:.5f} bias={b:.5f} coverage={c:.4f}±{1.96*se:.4f}")


if __name__ == "__main__":
    main()
