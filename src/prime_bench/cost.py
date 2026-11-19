from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable, Sequence
import json
import os
import urllib.error
import urllib.request


@dataclass(frozen=True)
class GPUEvaluationCost:
    """A single live or unavailable GPU execution measurement."""

    family: str
    operation: str
    evaluated_units: int
    wall_clock_seconds: float
    inference_seconds: float
    peak_gpu_memory_mb: float | None
    reserved_gpu_memory_mb: float | None
    throughput_units_per_second: float
    gpu_name: str | None
    cuda_available: bool
    cache_hit: bool


class GPUCostMeter:
    """Live wall-clock, CUDA memory, and throughput measurement.

    It measures Python callable execution, synchronizing CUDA before and after so
    asynchronous GPU kernels are included. Cache behavior is caller-reported.
    """

    def measure(self, family: str, operation: str, evaluated_units: int,
                callback: Callable[[], Any], *, cache_hit: bool = False,
                count_after_inference: Callable[[Any], int] | None = None) -> GPUEvaluationCost:
        import torch

        cuda_available = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
        if cuda_available:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        wall_start = perf_counter()
        inference_start = perf_counter()
        result = callback()
        inference_seconds = perf_counter() - inference_start
        if cuda_available:
            torch.cuda.synchronize()
        wall_seconds = perf_counter() - wall_start

        if count_after_inference is not None:
            evaluated_units = int(count_after_inference(result))

        peak_mb = None
        reserved_mb = None
        if cuda_available:
            peak_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
            reserved_mb = float(torch.cuda.max_memory_reserved() / (1024 ** 2))

        throughput = evaluated_units / max(wall_seconds, 1e-12)
        return GPUEvaluationCost(
            family=family,
            operation=operation,
            evaluated_units=evaluated_units,
            wall_clock_seconds=wall_seconds,
            inference_seconds=inference_seconds,
            peak_gpu_memory_mb=peak_mb,
            reserved_gpu_memory_mb=reserved_mb,
            throughput_units_per_second=throughput,
            gpu_name=gpu_name,
            cuda_available=cuda_available,
            cache_hit=cache_hit,
        )


class LocalCausalLMAdapter:
    """Minimal Hugging Face causal-LM adapter for live MMLU/LLM cost measurement."""

    def __init__(self, model_name: str, *, revision: str | None = None,
                 device: str | None = None, max_new_tokens: int = 8,
                 torch_dtype: str = "auto"):
        self.model_name = model_name
        self.revision = revision
        self.device = device or "cuda"
        self.max_new_tokens = max_new_tokens
        self.torch_dtype = torch_dtype
        self._model = None
        self._tokenizer = None

    def load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            kwargs: dict[str, Any] = {"revision": self.revision} if self.revision else {}
            if self.torch_dtype != "auto":
                kwargs["torch_dtype"] = getattr(torch, self.torch_dtype)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, revision=self.revision)
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs).to(self.device)
        return self._model, self._tokenizer

    def generate(self, prompt: str) -> str:
        import torch

        model, tokenizer = self.load()
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


class LiteLLMChatAdapter:
    """OpenAI-compatible chat-completions adapter for the NCSU LiteLLM proxy."""

    def __init__(
        self,
        model_name: str,
        *,
        api_key: str | None = None,
        base_url: str = "https://llm-west.ncsu-las.net",
        litellm_tag: str = "benchmarking",
        max_new_tokens: int = 8,
        timeout: float = 120.0,
    ):
        self.model_name = model_name
        self.api_key = api_key or os.getenv("LITELLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.litellm_tag = litellm_tag
        self.max_new_tokens = max_new_tokens
        self.timeout = timeout
        if not self.api_key:
            raise ValueError("Set --api-key or LITELLM_API_KEY (or OPENAI_API_KEY).")

    def generate(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_new_tokens,
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "x-litellm-tags": self.litellm_tag,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LiteLLM HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LiteLLM request failed: {exc.reason}") from exc

        try:
            return result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected LiteLLM response: {result}") from exc


__all__ = ["GPUEvaluationCost", "GPUCostMeter", "LocalCausalLMAdapter", "LiteLLMChatAdapter"]
