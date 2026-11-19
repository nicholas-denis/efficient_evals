from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def chat_completion(base_url: str, api_key: str, model: str, prompt: str, timeout: float = 120.0,
                    token_parameter: str = "max_tokens", max_new_tokens: int = 16) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        token_parameter: max_new_tokens,
    }
    payload_bytes = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=payload_bytes,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-litellm-tags": "benchmarking",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    choices = result.get("choices")
    if not choices:
        raise RuntimeError(f"No choices returned for model {model}: {json.dumps(result)[:500]}")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if content is None:
        raise RuntimeError(f"No message content returned for model {model}: {json.dumps(result)[:500]}")
    return content


def extract_choice(text: str) -> str:
    match = re.search(r"\b([A-D])\b", text.strip().upper())
    return match.group(1) if match else ""


def run_mmlu(base_url: str, api_key: str, models: list[dict], fixture: Path) -> list[dict]:
    questions = [json.loads(line) for line in fixture.read_text().splitlines() if line.strip()]
    results = []
    for spec in models:
        if not spec.get("enabled"):
            continue
        correct = 0
        rows = []
        failures = []
        for question in questions:
            choices = "\n".join(f"{chr(65+i)}. {choice}" for i, choice in enumerate(question["choices"]))
            prompt = f"Answer with only the letter (A, B, C, or D).\n\n{question['question']}\n{choices}"
            try:
                response = chat_completion(
                    base_url,
                    api_key,
                    spec["name"],
                    prompt,
                    token_parameter=spec.get("token_parameter", "max_tokens"),
                    max_new_tokens=int(spec.get("max_new_tokens", 16)),
                )
                predicted = extract_choice(response)
                expected = str(question["answer"]).strip().upper()
                is_correct = predicted == expected
                correct += int(is_correct)
                rows.append({"id": question["id"], "expected": expected, "predicted": predicted})
            except Exception as exc:
                failures.append({"id": question["id"], "error": str(exc)[:300]})
        results.append({
            "family": "llm",
            "model": spec["name"],
            "benchmark": "MMLU-fixture",
            "questions": len(questions),
            "answered": len(rows),
            "correct": correct,
            "accuracy": correct / len(rows) if rows else None,
            "samples": rows,
            "failures": failures,
        })
    return results


def run_embedding_models(models: list[dict], output: Path) -> list[dict]:
    from prime_bench.mteb_adapter import MTEBEnglishSTSAdapter, STSModelConfig, SentenceTransformerAdapter

    results = []
    adapter = MTEBEnglishSTSAdapter(["BIOSSES"], cache_path=output / "mteb-cache")
    for spec in models:
        if spec.get("enabled") is False:
            continue
        model = SentenceTransformerAdapter(STSModelConfig(spec["name"], device="cpu", encode_kwargs=spec.get("encode_kwargs")))
        predictions, labels, _ = adapter.encode_full_predictions(model, "BIOSSES", "test")
        full_score = float(spearmanr(labels, predictions).correlation)
        _, sentence1, sentence2, _ = adapter.load_pairs("BIOSSES", "test")
        fractions = (0.05, 0.10, 0.20, 0.40, 1.0)
        rows = []
        for fraction in fractions:
            n = max(1, int(np.floor(len(labels) * fraction)))
            indices = np.random.default_rng(20261118).choice(len(labels), size=n, replace=False)
            score = float(spearmanr(labels[indices], np.asarray(predictions)[indices]).correlation)
            rows.append({
                "fraction": fraction,
                "sample_size": n,
                "spearman": score,
                "absolute_error": abs(score - full_score),
                "normalized_error": abs(score - full_score) / max(abs(full_score), 1.0e-12),
            })
        results.append({
            "family": "embedding",
            "model": spec["name"],
            "benchmark": "MTEB-BIOSSES-STS",
            "full_spearman": full_score,
            "pair_count": len(labels),
            "budgets": rows,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config/research_models.json"))
    parser.add_argument("--fixture", type=Path, default=Path("tests/fixtures/mmlu_fixture.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/live-research"))
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    api_key = args.api_key or os.getenv("LITELLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        api_key = getpass.getpass("LiteLLM API key: ")

    mmlu = run_mmlu(config["litellm_base_url"], api_key, config["llms"], args.fixture)
    embedding = run_embedding_models(config["embedding_models"], args.output)
    payload = {"mmlu": mmlu, "embedding": embedding}
    (args.output / "live_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
