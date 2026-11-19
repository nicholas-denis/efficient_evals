from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from html.parser import HTMLParser
from typing import Any


DEFAULT_MODEL_STATUS_URL = "https://benchtest-west.ncsu-las.net/litellm-logs/model-status"


def get_api_key(explicit_key: str | None = None) -> str:
    """Resolve a LiteLLM API key without storing it in configuration."""
    key = explicit_key or os.getenv("LITELLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set --api-key or LITELLM_API_KEY (or OPENAI_API_KEY).")
    return key


def fetch_model_catalog(
    status_url: str = DEFAULT_MODEL_STATUS_URL,
    *,
    api_key: str | None = None,
    timeout: float = 20.0,
) -> list[str]:
    """Fetch model names from a LiteLLM model-status endpoint."""
    key = get_api_key(api_key)
    request = urllib.request.Request(status_url, headers={
        "Accept": "application/json, text/html;q=0.9",
        "Authorization": f"Bearer {key}",
    })

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            final_url = getattr(response, "url", status_url)
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Model status request failed with HTTP {exc.code}. Verify the API key and endpoint access."
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Unable to reach model status endpoint: {exc.reason}") from exc

    if "authbench" in final_url:
        raise RuntimeError("Model status endpoint requires authentication beyond the API key.")

    if "json" in content_type.lower() or body.lstrip().startswith(("{", "[")):
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = None
        if payload is not None:
            names = _names_from_payload(payload)
            if names:
                return sorted(set(names), key=str.lower)

    names = _names_from_html(body)
    if names:
        return sorted(set(names), key=str.lower)
    raise RuntimeError("Model status endpoint returned no recognizable model names.")


def _names_from_payload(payload: Any) -> list[str]:
    names: list[str] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key in ("model_name", "model", "id", "name"):
                candidate = value.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    names.append(candidate.strip())
            for candidate in value.values():
                if isinstance(candidate, (dict, list)):
                    visit(candidate)
        elif isinstance(value, list):
            for candidate in value:
                visit(candidate)

    visit(payload)
    return names


class _TableTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.text: list[str] = []

    def handle_data(self, data: str) -> None:
        self.text.append(data)


def _names_from_html(html: str) -> list[str]:
    parser = _TableTextParser()
    parser.feed(html)
    text = " ".join(part.strip() for part in parser.text if part.strip())

    script_names = re.findall(
        r'["\'](?:model(?:_name)?|id|name)["\']\s*:\s*["\']([^"\']+)["\']',
        html,
        re.I,
    )
    provider_names = re.findall(
        r"(?:bedrock|azure|openai|anthropic|vertex|ollama|gemini)[/:A-Za-z0-9_.-]+",
        text,
        re.I,
    )
    names = script_names + provider_names
    return [name.strip(" <>,|;") for name in names if 2 <= len(name.strip()) <= 200]
