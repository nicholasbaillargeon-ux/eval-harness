"""Compare two runs of the same golden set: metric deltas, per-case flips,
a paired-bootstrap confidence interval and an exact McNemar test, latency and
cost deltas, and a verdict the CLI can gate on."""
from __future__ import annotations

import random
from math import comb
from typing import Any


def paired_bootstrap(deltas: list[float], iters: int = 4000, seed: int = 7) -> tuple[float, float]:
    if not deltas:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters) - 1]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b = pass->fail, c = fail->pass."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


SECONDARY = {
    "classification": ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
    "field_accuracy": ["field_accuracy", "record_exact"],
    "exact_match": ["accuracy"],
    "llm_judge": ["pass_rate", "mean_judge_score"],
}


MAX_UNSCORED = 0.10  # above this share of unscored cases a verdict would be guesswork


def unscored(case: dict[str, Any]) -> bool:
    """Run files written before the flag existed: infer it from the error and judge detail."""
    if "unscored" in case:
        return bool(case["unscored"])
    judge = any(v.get("judge_error") or v.get("scorer_error") for v in (case.get("scores") or {}).values())
    return judge or bool(case.get("error") and "parse" not in case["error"])


def compare(base: dict[str, Any], cand: dict[str, Any], max_drop: float | None = None) -> dict[str, Any]:
    """max_drop: optional tolerance on the headline metric; the gate also fails on any
    statistically significant regression."""
    warnings = []
    if base["suite"]["name"] != cand["suite"]["name"]:
        raise ValueError(f"different suites: {base['suite']['name']} vs {cand['suite']['name']}")
    if base["suite"]["fingerprint"] != cand["suite"]["fingerprint"]:
        warnings.append("golden set changed between runs; comparing shared case ids only")
    bmap = {c["id"]: c for c in base["cases"]}
    cmap = {c["id"]: c for c in cand["cases"]}
    ids = [i for i in bmap if i in cmap]
    if len(ids) < max(len(bmap), len(cmap)):
        warnings.append(f"{max(len(bmap), len(cmap)) - len(ids)} case(s) present in only one run")
    shared = len(ids)
    dropped = [i for i in ids if unscored(bmap[i]) or unscored(cmap[i])]
    ids = [i for i in ids if i not in dropped]
    if dropped:
        warnings.append(f"{len(dropped)} case(s) unscored in a run (provider or judge error), left out: "
                        + ", ".join(dropped[:10]) + ("…" if len(dropped) > 10 else ""))

    metrics = []
    for spec in base["scorers"]:
        name = spec.get("name", spec["type"])
        bm, cm = base["metrics"].get(name, {}), cand["metrics"].get(name, {})
        for k in SECONDARY.get(spec["type"], []):
            if k in bm and k in cm:
                metrics.append({"scorer": name, "metric": k, "base": bm[k], "cand": cm[k],
                                "delta": cm[k] - bm[k], "primary": k == base["primary"][name]["metric"]})
        for sub in ("per_class", "per_field"):
            if sub in bm and sub in cm:
                for lab in bm[sub]:
                    bv, cv = bm[sub][lab], cm[sub].get(lab)
                    if isinstance(bv, dict):
                        bv, cv = bv["f1"], (cv or {}).get("f1", 0.0)
                    metrics.append({"scorer": name, "metric": f"{sub[4:]}:{lab}", "base": bv, "cand": cv or 0.0,
                                    "delta": (cv or 0.0) - bv, "primary": False, "breakdown": True})

    cases, flips = [], {"fixed": 0, "regressed": 0, "both_pass": 0, "both_fail": 0}
    deltas = []
    for i in ids:
        b, c = bmap[i], cmap[i]
        kind = ("both_pass" if b["passed"] and c["passed"] else "fixed" if c["passed"] else
                "regressed" if b["passed"] else "both_fail")
        flips[kind] += 1
        deltas.append(c["score"] - b["score"])
        cases.append({"id": i, "kind": kind, "base_score": b["score"], "cand_score": c["score"],
                      "delta": c["score"] - b["score"], "tags": c["tags"], "input": c["input"],
                      "expected": c["expected"], "base_output": b["output_text"], "cand_output": c["output_text"],
                      "base_scores": b["scores"], "cand_scores": c["scores"],
                      "base_latency": b["latency_s"], "cand_latency": c["latency_s"]})
    order = {"regressed": 0, "fixed": 1, "both_fail": 2, "both_pass": 3}
    cases.sort(key=lambda x: (order[x["kind"]], x["delta"], x["id"]))

    lo, hi = paired_bootstrap(deltas)
    mean_delta = sum(deltas) / (len(deltas) or 1)
    p = mcnemar_exact(flips["regressed"], flips["fixed"])
    head = next((m for m in metrics if m["primary"]), None)
    hd = head["delta"] if head else mean_delta
    # Significance: exact two-sided sign test on per-case score changes (McNemar when scores are
    # pass/fail). The percentile bootstrap only sizes the change: when every changed case moves the
    # same way, almost no resample crosses zero, so its interval excludes zero on as few as 4 of 20
    # cases (p = 0.125). That overclaim was caught on a live run; the sign test does not make it.
    down, up = sum(d < 0 for d in deltas), sum(d > 0 for d in deltas)
    sign_p = mcnemar_exact(down, up)
    if sign_p < 0.05 and down > up:
        verdict = "regressed"
    elif sign_p < 0.05 and up > down:
        verdict = "improved"
    elif hd < 0:
        verdict = "worse (not significant)"
    elif hd > 0:
        verdict = "better (not significant)"
    else:
        verdict = "no change"
    inconclusive = shared and len(dropped) / shared > MAX_UNSCORED
    if inconclusive:
        verdict = "inconclusive"

    bt, ct = base["totals"], cand["totals"]
    ops = {k: {"base": bt[k], "cand": ct[k], "delta": ct[k] - bt[k],
               "ratio": (ct[k] / bt[k]) if bt[k] else None}
           for k in ("latency_p50_s", "latency_p95_s", "latency_mean_s", "cost_usd", "judge_cost_usd",
                     "output_tokens", "input_tokens", "errors")}
    return {
        "suite": base["suite"], "base": _brief(base), "cand": _brief(cand),
        "headline": head, "metrics": metrics, "flips": flips, "cases": cases,
        "score_delta": {"mean": mean_delta, "ci95": [lo, hi], "n": len(deltas)},
        "mcnemar_p": p, "sign_p": sign_p, "case_moves": {"down": down, "up": up}, "verdict": verdict, "ops": ops, "warnings": warnings,
        "gate": {"max_drop": max_drop,
                 "failed": verdict in ("regressed", "inconclusive") or (max_drop is not None and hd < -max_drop)},
        "unscored": dropped,
    }


def _brief(r: dict[str, Any]) -> dict[str, Any]:
    return {"id": r["id"], "label": r["prompt"]["label"], "model": r["prompt"]["model"],
            "created": r["created"], "fingerprint": r["prompt"]["fingerprint"],
            "headline": r["headline"], "totals": r["totals"], "prompt": r["prompt"]}
