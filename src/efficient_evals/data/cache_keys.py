"""Canonical form and hashing of the part of a cache key shared by many results.

A result is identified by
    task, item_id, provider, model   - fixed fields
    context                          - an open dict of whatever else changes the result
                                       (harness, score name, judge model, max_tokens, ...)
    repeat                           - index of a repeated run, 0 by default
Where a result came from (a dataset, a commit, an Inspect log) is stored beside it, outside the key.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any


def _check(value: Any, path: str) -> Any:
    """Allow only JSON values, so that equal contexts always serialise the same way."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"context value at {path} must be finite")
        return int(value) if value.is_integer() else value  # 1.0 and 1 are the same setting
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"context key at {path} must be a string, got {type(k).__name__}")
            out[k] = _check(v, f"{path}.{k}")
        return out
    if isinstance(value, (list, tuple)):
        return [_check(v, f"{path}[{i}]") for i, v in enumerate(value)]
    raise TypeError(f"context value at {path} has unsupported type {type(value).__name__}")


def canonical(context: Mapping[str, Any] | None) -> str:
    """The context as JSON with sorted keys. Two contexts match only if this string is identical."""
    checked = _check(dict(context or {}), "context")
    return json.dumps(checked, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def scope_hash(task: str, context: Mapping[str, Any] | None) -> str:
    """Identifier of (task, context): the key without the system, the item and the repeat."""
    if not task:
        raise ValueError("task must be a non-empty string")
    payload = json.dumps(
        {"task": task, "context": json.loads(canonical(context))},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
