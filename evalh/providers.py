"""Model providers.

`OpenAICompatProvider` talks to any OpenAI-style /chat/completions endpoint
(a LiteLLM proxy here). Cost comes from the response, in this order: the
`x-litellm-response-cost` header, `usage.cost`, then a local price table.
Responses are cached on disk keyed by (model, messages, params), so re-running
an unchanged baseline is free and reproducible; pass cache=False to re-sample.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

# USD per 1M tokens (input, output). Fallback only, when the gateway reports no cost.
PRICES: dict[str, tuple[float, float]] = {
    "deepseek/deepseek-v4-flash-0731": (0.05, 0.15),
    "openrouter/deepseek/deepseek-v4-flash": (0.05, 0.15),
    "openrouter/deepseek/deepseek-v4-pro": (1.04, 2.08),
    "qwen3.8-27b": (0.39, 0.60),
}


@dataclass
class Completion:
    text: str
    latency_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    cached: bool = False
    error: str | None = None
    raw_model: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class Provider(Protocol):
    def complete(self, model: str, messages: list[dict[str, str]], params: dict[str, Any]) -> Completion: ...


class ProviderError(RuntimeError):
    pass


def _cache_key(model: str, messages: list[dict[str, str]], params: dict[str, Any]) -> str:
    blob = json.dumps([model, messages, params], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


class OpenAICompatProvider:
    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 cache_dir: str | Path | None = ".cache/llm", timeout: float = 120.0,
                 max_retries: int = 4, cache: bool = True):
        self.base_url = (base_url or os.environ.get("EVALH_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("EVALH_API_KEY", "")
        if not self.base_url:
            raise ProviderError("set EVALH_BASE_URL (an OpenAI-compatible endpoint, e.g. a LiteLLM proxy)")
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache = cache and self.cache_dir is not None
        self.max_retries = max_retries
        self.client = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {self.api_key}"})

    def _cache_path(self, key: str) -> Path:
        assert self.cache_dir
        return self.cache_dir / key[:2] / f"{key}.json"

    def complete(self, model: str, messages: list[dict[str, str]], params: dict[str, Any]) -> Completion:
        key = _cache_key(model, messages, params)
        if self.cache:
            p = self._cache_path(key)
            if p.exists():
                d = json.loads(p.read_text())
                return Completion(**{**d, "cached": True})
        body = {"model": model, "messages": messages, **params}
        last_err = ""
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                r = self.client.post(f"{self.base_url}/chat/completions", json=body)
            except httpx.HTTPError as e:
                last_err = f"{type(e).__name__}: {e}"
            else:
                latency = time.perf_counter() - t0
                if r.status_code == 200:
                    c = self._parse(model, r, latency)
                    if self.cache and not c.error:
                        p = self._cache_path(key)
                        p.parent.mkdir(parents=True, exist_ok=True)
                        d = {k: v for k, v in c.__dict__.items() if k != "cached"}
                        p.write_text(json.dumps(d))
                    return c
                last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                # OpenRouter answers 402 when the worst-case cost of every in-flight request
                # (max_tokens x price) exceeds the balance; it clears as requests finish.
                transient_402 = r.status_code == 402 and "credits" in r.text.lower()
                if r.status_code not in (408, 409, 425, 429, 500, 502, 503, 504) and not transient_402:
                    break
            time.sleep(min(30, 1.5 * 2 ** attempt + random.random()))
        return Completion(text="", latency_s=0.0, error=last_err)

    @staticmethod
    def _parse(model: str, r: httpx.Response, latency: float) -> Completion:
        d = r.json()
        msg = (d.get("choices") or [{}])[0].get("message") or {}
        usage = d.get("usage") or {}
        it, ot = usage.get("prompt_tokens", 0) or 0, usage.get("completion_tokens", 0) or 0
        rt = ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        cost = r.headers.get("x-litellm-response-cost")
        if cost is not None:
            cost = float(cost)
        elif usage.get("cost") is not None:
            cost = float(usage["cost"])
        else:
            pin, pout = PRICES.get(model, (0.0, 0.0))
            cost = (it * pin + ot * pout) / 1e6
        text = msg.get("content")
        finish = (d.get("choices") or [{}])[0].get("finish_reason")
        err = None
        if text is None or (finish == "length" and not text):
            err = f"empty completion (finish_reason={finish}); raise max_tokens"
        return Completion(text=(text or "").strip(), latency_s=latency, input_tokens=it,
                          output_tokens=ot, reasoning_tokens=rt, cost_usd=cost, error=err,
                          raw_model=d.get("model", model), extra={"finish_reason": finish})


class FunctionProvider:
    """Wraps a Python function (messages, model) -> str. For tests and offline demos."""

    def __init__(self, fn: Callable[[list[dict[str, str]], str], str], latency_s: float = 0.0,
                 cost_per_call: float = 0.0):
        self.fn, self.latency_s, self.cost_per_call = fn, latency_s, cost_per_call

    def complete(self, model: str, messages: list[dict[str, str]], params: dict[str, Any]) -> Completion:
        t0 = time.perf_counter()
        try:
            text = self.fn(messages, model)
        except Exception as e:  # noqa: BLE001 -- any crash in the wrapped model becomes a per-case error
            return Completion(text="", latency_s=0.0, error=f"{type(e).__name__}: {e}")
        lat = self.latency_s or (time.perf_counter() - t0)
        words = sum(len(m["content"].split()) for m in messages)
        return Completion(text=text, latency_s=lat, input_tokens=words, output_tokens=len(text.split()),
                          cost_usd=self.cost_per_call)
