"""Run a prompt version against a golden set and produce a run record (plain JSON)."""
from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jinja2

from .golden import Case, Suite
from .prompts import PromptSpec
from .providers import Provider
from .scorers import Scorer, build_scorers, parse_json

SCHEMA = 1


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _run_case(case: Case, prompt: PromptSpec, provider: Provider, scorers: list[Scorer]) -> dict[str, Any]:
    msgs = prompt.render(case.input)
    c = provider.complete(prompt.model, msgs, prompt.params)
    output: Any = None
    parse_error = None
    if not c.error:
        if prompt.output == "json":
            output = parse_json(c.text)
            if output is None:
                parse_error = "could not parse JSON from model output"
        else:
            output = c.text
    scores = {}
    for s in scorers:
        try:
            scores[s.name] = s.score(case, output)
        except Exception as e:  # noqa: BLE001 -- a scorer bug is reported per case, not fatal
            # ...and leaves the case unscored: a crashing scorer says nothing about the answer.
            scores[s.name] = {"score": 0.0, "passed": False, "scorer_error": True,
                              "detail": {"error": f"scorer {s.name} crashed: {type(e).__name__}: {e}"}}
    judge_cost = sum((v.get("judge") or {}).get("cost_usd", 0.0) for v in scores.values())
    judge_err = next((v["detail"].get("reason") for v in scores.values() if v.get("judge_error")), None)
    judge_err = judge_err or next((v["detail"]["error"] for v in scores.values() if v.get("scorer_error")), None)
    return {
        # A provider or judge failure says nothing about the prompt: the case is left out of
        # the metrics and the comparison and counted in errors. A parse failure is the model's own.
        "unscored": bool(c.error) or bool(judge_err),
        "id": case.id, "tags": case.tags, "input": case.input, "expected": case.expected,
        "output_text": c.text, "output": output, "error": c.error or parse_error or judge_err,
        "latency_s": round(c.latency_s, 4), "cost_usd": c.cost_usd, "judge_cost_usd": judge_cost,
        "input_tokens": c.input_tokens, "output_tokens": c.output_tokens,
        "reasoning_tokens": c.reasoning_tokens, "cached": c.cached,
        "scores": scores,
        "score": sum(v["score"] for v in scores.values()) / (len(scores) or 1),
        "passed": all(v["passed"] for v in scores.values()),
    }


def run(suite: Suite, prompt: PromptSpec, provider: Provider, judge_provider: Provider | None = None,
        concurrency: int = 8, tags: list[str] | None = None, limit: int | None = None,
        on_case: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    cases = [c for c in suite.cases if not tags or set(tags) & set(c.tags)]
    if limit:
        cases = cases[:limit]
    scorers = build_scorers(suite.scorers, judge_provider or provider)
    # Render every case before spending a token: a template that does not fit the golden set is
    # bad input (exit 2), not something to discover forty API calls in or to report as a regression.
    for c in cases:
        try:
            prompt.render(c.input)
        except jinja2.TemplateError as e:
            raise ValueError(f"prompt {prompt.label} does not fit golden set {suite.name}: case {c.id}: {e} "
                             f"(case input keys: {', '.join(sorted(c.input)) or 'none'})") from None
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        for r in ex.map(lambda c: _run_case(c, prompt, provider, scorers), cases):
            results.append(r)
            if on_case:
                on_case(r)
    wall = time.perf_counter() - t0

    metrics, primary = {}, {}
    for s in scorers:
        kept = [(r, c) for r, c in zip(results, cases) if not r["unscored"]]
        metrics[s.name] = s.aggregate([r["scores"][s.name] for r, _ in kept], [c for _, c in kept])
        primary[s.name] = {"metric": s.primary, "value": metrics[s.name].get(s.primary, 0.0)}
    first = scorers[0]
    lats = [r["latency_s"] for r in results if not r["error"] or r["output_text"]]
    created = datetime.now(UTC)
    model_short = prompt.model.split("/")[-1]
    return {
        "schema": SCHEMA,
        "id": f"{suite.name}__{prompt.version}__{model_short}__{created.strftime('%Y%m%dT%H%M%S%f')[:-3]}",
        "created": created.isoformat(timespec="seconds"),
        "suite": {"name": suite.name, "task": suite.task, "fingerprint": suite.fingerprint,
                  "path": suite.path, "n_total": len(suite.cases), "description": suite.description},
        "prompt": {"name": prompt.name, "version": prompt.version, "label": prompt.label,
                   "fingerprint": prompt.fingerprint, "model": prompt.model, "params": prompt.params,
                   "output": prompt.output, "system": prompt.system, "user": prompt.user,
                   "notes": prompt.notes, "path": prompt.path},
        "scorers": suite.scorers,
        "headline": {"scorer": first.name, "metric": first.primary, "value": primary[first.name]["value"]},
        "primary": primary,
        "metrics": metrics,
        "totals": {
            "n": len(results), "passed": sum(r["passed"] for r in results),
            "errors": sum(1 for r in results if r["error"]),
            "unscored": sum(r["unscored"] for r in results),
            "mean_score": sum(r["score"] for r in results) / (len(results) or 1),
            "latency_mean_s": statistics.fmean(lats) if lats else 0.0,
            "latency_p50_s": pct(lats, 0.5), "latency_p95_s": pct(lats, 0.95),
            "wall_s": wall,
            "cost_usd": sum(r["cost_usd"] for r in results),
            "judge_cost_usd": sum(r["judge_cost_usd"] for r in results),
            "input_tokens": sum(r["input_tokens"] for r in results),
            "output_tokens": sum(r["output_tokens"] for r in results),
            "reasoning_tokens": sum(r["reasoning_tokens"] for r in results),
            "cache_hits": sum(r["cached"] for r in results),
        },
        "cases": results,
    }


def save(record: dict[str, Any], runs_dir: str | Path = "runs") -> Path:
    d = Path(runs_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{record['id']}.json"
    p.write_text(json.dumps(record, indent=1, default=str))
    return p


def load(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def latest(runs_dir: str | Path, suite: str, label: str | None = None, model: str | None = None) -> Path | None:
    cands = []
    for p in Path(runs_dir).glob(f"{suite}__*.json"):
        r = json.loads(p.read_text())
        if label and r["prompt"]["label"] != label:
            continue
        if model and r["prompt"]["model"] != model:
            continue
        cands.append((r["created"], p.name, p))
    return max(cands)[2] if cands else None
