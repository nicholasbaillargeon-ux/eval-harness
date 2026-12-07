"""Backtest the harness and the prompt history against live models.

  1. oracle      feed each suite its own expected answers; every scorer must give 100%
  2. history     replay prompt versions in commit order (v1 -> v2 -> v3) and diff each step
  3. models      the same v2 prompt on a second model (local Qwen 27B vs DeepSeek Flash)
  4. noise       re-sample identical configs with the cache off; the harness must NOT call
                 the differences significant (false-positive check) and we get a noise floor
  5. planted     v3 renames a queue: the gate must fail and exit non-zero
  6. judge       grade known-good, partial and known-bad answers; measure judge agreement

Writes backtest/summary.json plus HTML reports. Usage: python scripts/backtest.py
"""
from __future__ import annotations

import itertools
import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from calibration import BAD, PARTIAL

from evalh import report, runner
from evalh.cli import load_dotenv
from evalh.compare import compare
from evalh.golden import load_suite
from evalh.prompts import PromptSpec, load_prompt
from evalh.providers import FunctionProvider, OpenAICompatProvider, Provider

OUT = ROOT / "backtest"
RUNS = OUT / "runs"
REP = OUT / "reports"
ALT_MODEL = "qwen3.8-27b"
NOISE_REPS = 3

SUITES = {
    "ticket_routing": ("routing", ["v1", "v2", "v3"]),
    "invoice_extraction": ("extraction", ["v1", "v2"]),
    "finance_qa": ("qa", ["v1", "v2"]),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def brief(r):
    t = r["totals"]
    return {"id": r["id"], "label": r["prompt"]["label"], "model": r["prompt"]["model"],
            "headline": r["headline"], "primary": r["primary"], "totals": {k: t[k] for k in (
                "n", "passed", "errors", "latency_p50_s", "latency_p95_s", "latency_mean_s", "cost_usd",
                "judge_cost_usd", "input_tokens", "output_tokens", "reasoning_tokens", "wall_s", "cache_hits")},
            "metrics": r["metrics"]}


def cbrief(c, html):
    return {"base": c["base"]["label"] + " · " + c["base"]["model"], "cand": c["cand"]["label"] + " · " + c["cand"]["model"],
            "verdict": c["verdict"], "gate_failed": c["gate"]["failed"], "headline": c["headline"],
            "flips": c["flips"], "score_delta": c["score_delta"], "mcnemar_p": c["mcnemar_p"],
            "sign_p": c["sign_p"], "case_moves": c["case_moves"],
            "metrics": [m for m in c["metrics"]], "ops": c["ops"], "report": html,
            "changed_cases": [{k: x[k] for k in ("id", "kind", "base_score", "cand_score", "tags", "input",
                                                  "expected", "base_output", "cand_output")}
                              for x in c["cases"] if x["kind"] in ("fixed", "regressed")]}


def main():
    load_dotenv(str(ROOT / ".env"))
    for d in (RUNS, REP):  # totals below sum every saved run, so start from this backtest's runs only
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    live = OpenAICompatProvider(cache_dir=ROOT / ".cache/llm")
    fresh = OpenAICompatProvider(cache=False, cache_dir=None)
    S = {k: load_suite(ROOT / "golden" / f"{k}.yaml") for k in SUITES}
    summary = {"started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "suites": {}, "oracle": {}, "history": {},
               "models": {}, "noise": {}, "planted": {}, "judge": {}}
    for k, s in S.items():
        summary["suites"][k] = {"n": len(s.cases), "task": s.task, "fingerprint": s.fingerprint,
                                "description": s.description, "scorers": [x["type"] for x in s.scorers],
                                "tags": sorted({t for c in s.cases for t in c.tags})}

    def go(suite_key, prompt, provider: Provider = live, judge: Provider | None = None, save=True):
        r = runner.run(S[suite_key], prompt, provider, judge_provider=judge or live, concurrency=8)
        if save:
            runner.save(r, RUNS)
        return r

    # 1. oracle ------------------------------------------------------------------
    log("1 oracle")
    for k, s in S.items():
        by_input = {json.dumps(c.input, sort_keys=True): c.expected for c in s.cases}
        def fn(messages, model, by_input=by_input, k=k):
            key = messages[-1]["content"]
            for ik, exp in by_input.items():
                if json.loads(ik).get("text", json.loads(ik).get("question")) == key:
                    if k == "finance_qa":
                        return exp["answer"]
                    return json.dumps(exp) if isinstance(exp, dict) else exp
            raise KeyError("no case")
        p = PromptSpec(name="oracle", version="gold", model="oracle", user="{{ text if text is defined else question }}",
                       output="json" if k == "invoice_extraction" else "text")
        r = go(k, p, FunctionProvider(fn), save=False)
        summary["oracle"][k] = {"headline": r["headline"], "passed": r["totals"]["passed"], "n": r["totals"]["n"],
                                "judge_cost_usd": r["totals"]["judge_cost_usd"]}
        log("   ", k, r["headline"], f"{r['totals']['passed']}/{r['totals']['n']}")

    # 2. history -----------------------------------------------------------------
    log("2 history")
    runs = {}
    for k, (folder, versions) in SUITES.items():
        seq = []
        for v in versions:
            r = go(k, load_prompt(ROOT / "prompts" / folder / f"{v}.yaml"))
            runs[(k, v)] = r
            seq.append(brief(r))
            log("   ", k, v, f"{r['headline']['value']:.3f}", f"${r['totals']['cost_usd']:.4f}")
        steps = []
        for a, b in itertools.pairwise(versions):
            c = compare(runs[(k, a)], runs[(k, b)])
            html = f"reports/{k}_{a}_vs_{b}.html"
            report.write(OUT / html, cmp=c)
            steps.append(cbrief(c, html))
        for v in versions:
            report.write(OUT / f"reports/{k}_{v}_run.html", run=runs[(k, v)])
        summary["history"][k] = {"runs": seq, "steps": steps}

    # 3. models ------------------------------------------------------------------
    log("3 models")
    for k, (folder, _) in SUITES.items():
        r = go(k, load_prompt(ROOT / "prompts" / folder / "v2.yaml", model=ALT_MODEL))
        c = compare(runs[(k, "v2")], r)
        html = f"reports/{k}_v2_deepseek_vs_qwen.html"
        report.write(OUT / html, cmp=c)
        summary["models"][k] = {"alt": brief(r), "cmp": cbrief(c, html)}
        log("   ", k, ALT_MODEL, f"{r['headline']['value']:.3f}", c["verdict"])

    # 4. noise -------------------------------------------------------------------
    log("4 noise")
    for k in ("ticket_routing", "invoice_extraction", "finance_qa"):
        folder = SUITES[k][0]
        p = load_prompt(ROOT / "prompts" / folder / "v2.yaml")
        reps = [runs[(k, "v2")]] + [go(k, p, fresh) for _ in range(NOISE_REPS)]
        vals = [r["headline"]["value"] for r in reps]
        pairs = [compare(reps[0], r) for r in reps[1:]]
        summary["noise"][k] = {"values": vals, "stdev": statistics.pstdev(vals), "range": max(vals) - min(vals),
                               "verdicts": [c["verdict"] for c in pairs],
                               "false_positives": sum(c["verdict"] in ("improved", "regressed") for c in pairs),
                               "latency_p50": [r["totals"]["latency_p50_s"] for r in reps],
                               "flipped_cases": sorted({x["id"] for c in pairs for x in c["cases"] if x["kind"] in ("fixed", "regressed")})}
        log("   ", k, [round(v, 3) for v in vals], summary["noise"][k]["verdicts"])

    # 5. planted -----------------------------------------------------------------
    log("5 planted regression via the real CLI")
    cmd = [sys.executable, "-m", "evalh.cli", "ab", "golden/ticket_routing.yaml", "prompts/routing/v2.yaml",
           "prompts/routing/v3.yaml", "--runs-dir", str(RUNS / "cli"), "--html", str(REP / "cli_v2_v3.html")]
    t0 = time.perf_counter()
    pr = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False, env={"NO_COLOR": "1", "PATH": "/usr/bin"})
    summary["planted"] = {"command": "evalh ab golden/ticket_routing.yaml prompts/routing/v2.yaml prompts/routing/v3.yaml",
                          "exit_code": pr.returncode, "stdout": pr.stdout.replace(str(ROOT) + "/", ""), "seconds": time.perf_counter() - t0,
                          "caught": pr.returncode == 1 and "REGRESSED" in pr.stdout}
    log("    exit", pr.returncode, "caught" if summary["planted"]["caught"] else "MISSED")

    # 6. judge calibration -----------------------------------------------------------
    log("6 judge calibration")
    qa = S["finance_qa"]
    q2id = {c.input["question"]: c.id for c in qa.cases}
    ref = {c.id: c.expected["answer"] for c in qa.cases}
    cal = {}
    for name, answers, expect in [("good", ref, "pass"), ("partial", PARTIAL, "fail"), ("bad", BAD, "fail")]:
        def answer(m, model, answers=answers):
            return answers[q2id[m[-1]["content"]]]
        p = PromptSpec(name="calib", version=name, model="fixture", user="{{ question }}")
        r = go("finance_qa", p, FunctionProvider(answer), save=False)
        scored = [c for c in r["cases"] if not c["unscored"]]  # a judge error is not a verdict
        scores = [c["scores"]["llm_judge"]["detail"].get("judge_score") for c in r["cases"]]
        agree = sum((c["passed"] if expect == "pass" else not c["passed"]) for c in scored)
        cal[name] = {"expect": expect, "agree": agree, "n": len(scored), "unscored": len(r["cases"]) - len(scored),
                     "scores": scores, "mean": statistics.fmean([s for s in scores if s]),
                     "disagreements": [{"id": c["id"], "score": c["scores"]["llm_judge"]["detail"].get("judge_score"),
                                        "reason": c["scores"]["llm_judge"]["detail"].get("reason")}
                                       for c in scored if (c["passed"] != (expect == "pass"))]}
        log("   ", name, f"agree {agree}/{len(scores)}", scores)
    tot = sum(v["agree"] for v in cal.values())
    n = sum(v["n"] for v in cal.values())
    # Cohen's kappa on pass/fail
    tp = cal["good"]["agree"]; fn_ = cal["good"]["n"] - tp
    tn = cal["partial"]["agree"] + cal["bad"]["agree"]; fp = cal["partial"]["n"] + cal["bad"]["n"] - tn
    po = (tp + tn) / n
    pe = ((tp + fn_) * (tp + fp) + (fp + tn) * (fn_ + tn)) / n ** 2
    summary["judge"] = {"model": qa.scorers[0]["model"], "sets": cal, "agreement": tot / n,
                        "kappa": (po - pe) / (1 - pe) if pe < 1 else 1.0}

    saved = [json.loads(p.read_text()) for p in RUNS.rglob("*.json")]
    summary["unscored"] = {"runs": len(saved), "cases": sum(len(r["cases"]) for r in saved),
                           "unscored": sum(r["totals"].get("unscored", 0) for r in saved),
                           "calibration_unscored": sum(v["unscored"] for v in cal.values()),
                           "judge_retries": sum(max(0, (c["scores"].get("llm_judge", {}).get("judge") or {}).get("attempts", 1) - 1)
                                                for r in saved for c in r["cases"])}
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    summary["total_model_cost_usd"] = sum(json.loads(p.read_text())["totals"]["cost_usd"] + json.loads(p.read_text())["totals"]["judge_cost_usd"]
                                         for p in RUNS.rglob("*.json"))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    log("done", OUT / "summary.json")


if __name__ == "__main__":
    main()
