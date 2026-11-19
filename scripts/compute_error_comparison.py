import argparse
import csv
import getpass
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from prime_bench.cost import GPUCostMeter, LiteLLMChatAdapter, LocalCausalLMAdapter
from prime_bench.mteb_adapter import MTEBEnglishSTSAdapter, STSModelConfig, SentenceTransformerAdapter
from prime_bench.model_catalog import DEFAULT_MODEL_STATUS_URL, fetch_model_catalog


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--llm-model", default=None, help="Remote or local LLM model; defaults to the enabled LiteLLM model in research_models.json")
    parser.add_argument("--model-config", type=Path, default=Path("config/research_models.json"))
    parser.add_argument("--use-configured-llm", action="store_true", help="Use the enabled LiteLLM model from --model-config")
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--api-key", default=None, help="LiteLLM API key; defaults to LITELLM_API_KEY or OPENAI_API_KEY")
    parser.add_argument("--base-url", default="https://llm-west.ncsu-las.net")
    parser.add_argument("--model-status-url", default=DEFAULT_MODEL_STATUS_URL)
    parser.add_argument("--list-remote-models", action="store_true", help="Fetch and print models, then exit")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.list_remote_models:
        models = fetch_model_catalog(args.model_status_url, api_key=args.api_key)
        print(json.dumps({"models": models}, indent=2))
        return

    rows = []
    meter = GPUCostMeter()

    if args.embedding_model:
        model = SentenceTransformerAdapter(STSModelConfig(args.embedding_model, encode_kwargs={
            "convert_to_numpy": True, "normalize_embeddings": True, "show_progress_bar": False,
        }))
        adapter = MTEBEnglishSTSAdapter(["BIOSSES"], cache_path=args.output / "mteb-cache")
        full_predictions, labels, stable_ids = adapter.encode_full_predictions(model, "BIOSSES", "test")
        full_score = spearmanr(labels, full_predictions).correlation
        _, sentence1, sentence2, _ = adapter.load_pairs("BIOSSES", "test")

        fractions = (0.05, 0.10, 0.20, 0.40, 1.00)
        for fraction in fractions:
            n = max(1, int(np.floor(len(labels) * fraction)))
            rng = np.random.default_rng(20261118)
            indices = rng.choice(len(labels), size=n, replace=False)
            texts = [sentence1[int(i)] for i in indices] + [sentence2[int(i)] for i in indices]

            cold = meter.measure("embedding", "encode-cold", n * 2,
                                 lambda texts=texts: model.encode(texts), cache_hit=False)
            warm = meter.measure("embedding", "encode-warm", n * 2,
                                 lambda texts=texts: model.encode(texts), cache_hit=True)

            predictions = np.asarray(full_predictions)[indices]
            score = spearmanr(labels[indices], predictions).correlation
            error = abs(float(score) - float(full_score))
            rows.append({
                "family": "embedding", "task": "BIOSSES", "fraction": fraction,
                "cache": "cold", "wall_clock_seconds": cold.wall_clock_seconds,
                "inference_seconds": cold.inference_seconds,
                "peak_gpu_memory_mb": cold.peak_gpu_memory_mb,
                "throughput_units_per_second": cold.throughput_units_per_second,
                "evaluated_units": cold.evaluated_units,
                "estimation_error": error, "gpu_available": cold.cuda_available,
            })
            rows.append({
                "family": "embedding", "task": "BIOSSES", "fraction": fraction,
                "cache": "warm", "wall_clock_seconds": warm.wall_clock_seconds,
                "inference_seconds": warm.inference_seconds,
                "peak_gpu_memory_mb": warm.peak_gpu_memory_mb,
                "throughput_units_per_second": warm.throughput_units_per_second,
                "evaluated_units": warm.evaluated_units,
                "estimation_error": error, "gpu_available": warm.cuda_available,
            })
    else:
        # Reproducible offline-only fallback; explicitly not presented as GPU measured.
        rng = np.random.default_rng(20261118)
        labels = rng.uniform(-1.0, 1.0, 100)
        predictions = labels + rng.normal(0.0, 0.25, 100)
        full_score = spearmanr(labels, predictions).correlation
        for fraction in (0.05, 0.10, 0.20, 0.40, 1.00):
            n = max(4, int(np.floor(100 * fraction)))
            estimates = []
            for seed in range(args.repetitions):
                indices = np.random.default_rng(seed).choice(100, n, replace=False)
                estimates.append(spearmanr(labels[indices], predictions[indices]).correlation)
            error = abs(float(np.mean(estimates)) - float(full_score))
            row = {"family": "offline", "task": "BIOSSES-synthetic", "fraction": fraction,
                   "cache": "not-applicable", "wall_clock_seconds": 0.0,
                   "inference_seconds": 0.0, "peak_gpu_memory_mb": None,
                   "throughput_units_per_second": 0.0, "evaluated_units": n,
                   "estimation_error": error, "gpu_available": False}
            rows.append(row)

    if args.llm_model or args.use_configured_llm:
        api_key = args.api_key or os.getenv("LITELLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            api_key = getpass.getpass("LiteLLM API key: ")
        llm_model = args.llm_model

        if args.use_configured_llm:
            model_config = json.loads(args.model_config.read_text(encoding="utf-8"))
            enabled_models = [model for model in model_config.get("llms", []) if model.get("enabled")]
            if not enabled_models:
                raise RuntimeError(f"No enabled models found in the configuration file: {args.model_config}")
            llm_model = enabled_models[0]["name"]
            args.base_url = model_config.get("litellm_base_url", args.base_url)
            print(f"Using enabled LiteLLM model from config: {llm_model}")

        llm = LiteLLMChatAdapter(llm_model, api_key=api_key, base_url=args.base_url)
        prompts = ["Choose A or B: The sky is blue. A) True B) False"] * 8
        cost = meter.measure("llm", "generate", len(prompts),
                             lambda: [llm.generate(prompt) for prompt in prompts], cache_hit=False)
        rows.append({"family": "llm", "task": "MMLU-fixture-smoke", "fraction": 1.0,
                     "cache": "cold", "wall_clock_seconds": cost.wall_clock_seconds,
                     "inference_seconds": cost.inference_seconds,
                     "peak_gpu_memory_mb": cost.peak_gpu_memory_mb,
                     "throughput_units_per_second": cost.throughput_units_per_second,
                     "evaluated_units": cost.evaluated_units,
                     "estimation_error": None, "gpu_available": cost.cuda_available})

    json_path = args.output / "compute_vs_error.json"
    csv_path = args.output / "compute_vs_error.csv"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plot_rows = [r for r in rows if r["family"] == "offline" or r["cache"] == "cold"]
    if plot_rows:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        axes[0].plot([r["fraction"] for r in plot_rows],
                     [r["wall_clock_seconds"] for r in plot_rows], marker="o")
        axes[0].set(title="Cold wall-clock / offline time proxy", xlabel="sample fraction", ylabel="seconds")
        axes[1].plot([r["fraction"] for r in plot_rows],
                     [r["estimation_error"] for r in plot_rows], marker="o")
        axes[1].set(title="Estimation error", xlabel="sample fraction", ylabel="absolute error")
        fig.tight_layout()
        fig.savefig(args.output / "compute_vs_error.png", dpi=150)
        plt.close(fig)

    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
