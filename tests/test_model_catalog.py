import json

from prime_bench.model_catalog import _names_from_payload
from prime_bench.cost import LiteLLMChatAdapter


def test_names_from_payload_supports_common_shapes():
    payload = {
        "data": [
            {"model_name": "openai/gpt-4o"},
            {"id": "anthropic/claude-3"},
        ]
    }
    assert set(_names_from_payload(payload)) == {"openai/gpt-4o", "anthropic/claude-3"}


def test_litellm_adapter_resolves_environment_key(monkeypatch):
    monkeypatch.setenv("LITELLM_API_KEY", "test-secret")
    adapter = LiteLLMChatAdapter("openai/test-model")
    assert adapter.api_key == "test-secret"


def test_litellm_adapter_rejects_missing_key(monkeypatch):
    monkeypatch.delenv("LITELLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    try:
        LiteLLMChatAdapter("openai/test-model")
    except ValueError as exc:
        assert "LITELLM_API_KEY" in str(exc)
    else:
        raise AssertionError("Missing API key should raise ValueError")


def test_litellm_adapter_uses_ncsu_endpoint_and_tag():
    adapter = LiteLLMChatAdapter("fireworks_ai/accounts/fireworks/models/glm-5p3", api_key="test-key")
    assert adapter.base_url == "https://llm-west.ncsu-las.net"
    assert adapter.litellm_tag == "benchmarking"
