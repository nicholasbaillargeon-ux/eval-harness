"""evalh command line.

  evalh ab SUITE BASE_PROMPT CAND_PROMPT   # the one command: did accuracy go up or down?
  evalh run SUITE PROMPT                   # one run, saved to runs/
  evalh compare BASE_RUN CAND_RUN          # diff two saved runs
  evalh history SUITE                      # every saved run of a suite
  evalh validate SUITE...                  # lint golden sets
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import report, runner
from .compare import compare
from .golden import GoldenSetError, load_suite
from .prompts import load_prompt
from .providers import OpenAICompatProvider

TTY = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
C = lambda code, s: f"\033[{code}m{s}\033[0m" if TTY else s
GREEN, RED, DIM, BOLD = (lambda s: C("32", s)), (lambda s: C("31", s)), (lambda s: C("2", s)), (lambda s: C("1", s))


def load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _provider(a) -> OpenAICompatProvider:
    return OpenAICompatProvider(cache=not a.no_cache, cache_dir=a.cache_dir)


def _progress(total: int):
    done = [0]

    def tick(r):
        done[0] += 1
        if TTY:
            mark = GREEN("✓") if r["passed"] else RED("✗")
            sys.stderr.write(f"\r  {done[0]}/{total} {mark} {r['id']:<24}")
            sys.stderr.flush()
    return tick


def _do_run(a, suite, prompt_path, judge_model=None):
    prompt = load_prompt(prompt_path, model=a.model)
    if judge_model:
        for s in suite.scorers:
            if s["type"] == "llm_judge":
                s["model"] = judge_model
    n = len([c for c in suite.cases if not a.tag or set(a.tag) & set(c.tags)])
    n = min(n, a.limit) if a.limit else n
    print(f"{BOLD('▶')} {suite.name} × {prompt.label} on {prompt.model} ({n} cases)", file=sys.stderr)
    rec = runner.run(suite, prompt, _provider(a), concurrency=a.concurrency, tags=a.tag, limit=a.limit,
                     on_case=_progress(n))
    if TTY:
        sys.stderr.write("\n")
    path = runner.save(rec, a.runs_dir)
    return rec, path


def _print_run(rec, path):
    t = rec["totals"]
    h = rec["headline"]
    value = f"{h['value'] * 100:.1f}%"  # nested same-quote f-strings need 3.12; the package supports 3.11
    unscored = RED(f"  ({t['unscored']} unscored, left out of the metrics)") if t.get("unscored") else ""
    print(f"\n{BOLD(rec['prompt']['label'])}  {h['metric']} = {BOLD(value)}  "
          f"passed {t['passed']}/{t['n']}  errors {t['errors']}" + unscored)
    for name, p in rec["primary"].items():
        print(f"  {name:<16} {p['metric']:<16} {p['value']*100:6.1f}%")
    print(f"  latency p50 {t['latency_p50_s']:.2f}s  p95 {t['latency_p95_s']:.2f}s   "
          f"cost ${t['cost_usd']:.4f} (+judge ${t['judge_cost_usd']:.4f})   cache hits {t['cache_hits']}/{t['n']}")
    print(DIM(f"  saved {path}"))


def _print_cmp(cmp):
    arrow = lambda d: GREEN(f"▲ {d*100:+.1f}") if d > 0 else RED(f"▼ {d*100:+.1f}") if d < 0 else DIM("·  +0.0")
    print(f"\n{BOLD(cmp['suite']['name'])}: {cmp['base']['label']} → {cmp['cand']['label']}")
    for w in cmp["warnings"]:
        print(RED(f"  ! {w}"))
    print(f"  {'metric':<34}{'base':>8}{'cand':>8}   delta")
    for m in cmp["metrics"]:
        if m.get("breakdown"):
            continue
        name = f"{m['scorer']}.{m['metric']}" + (" *" if m["primary"] else "")
        fmt = (lambda v: f"{v:.2f}") if m["metric"] == "mean_judge_score" else (lambda v: f"{v*100:.1f}%")
        print(f"  {name:<34}{fmt(m['base']):>8}{fmt(m['cand']):>8}   {arrow(m['delta'])}")
    f, sd, o = cmp["flips"], cmp["score_delta"], cmp["ops"]
    print(f"  cases: {GREEN(str(f['fixed']) + ' fixed')}, {RED(str(f['regressed']) + ' regressed')}, "
          f"{f['both_fail']} still failing, {f['both_pass']} unchanged pass   McNemar p={cmp['mcnemar_p']:.3f}")
    mv = cmp["case_moves"]
    print(f"  case scores: {mv['up']} up, {mv['down']} down   sign test p={cmp['sign_p']:.3f}   "
          f"mean Δ {sd['mean']:+.3f}  95% CI [{sd['ci95'][0]:+.3f}, {sd['ci95'][1]:+.3f}]")
    print(f"  latency p50 {o['latency_p50_s']['base']:.2f}s → {o['latency_p50_s']['cand']:.2f}s   "
          f"cost ${o['cost_usd']['base']:.4f} → ${o['cost_usd']['cand']:.4f}")
    for c in [c for c in cmp["cases"] if c["kind"] == "regressed"][:8]:
        print(RED(f"    ✗ {c['id']}  {c['base_score']:.2f} → {c['cand_score']:.2f}"))
    v = cmp["verdict"]
    col = GREEN if v == "improved" else RED if v in ("regressed", "inconclusive") else (lambda s: s)
    print(f"\n  VERDICT: {BOLD(col(v.upper()))}" + (RED("  (gate failed)") if cmp["gate"]["failed"] else ""))


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="evalh", description="Evaluation harness for prompts and models.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", help="override the prompt file's model")
        p.add_argument("--judge-model", help="override the suite's judge model")
        p.add_argument("--concurrency", type=int, default=8)
        p.add_argument("--tag", action="append", help="only cases with this tag (repeatable)")
        p.add_argument("--limit", type=int)
        p.add_argument("--no-cache", action="store_true", help="re-sample instead of reusing cached completions")
        p.add_argument("--cache-dir", default=".cache/llm")
        p.add_argument("--runs-dir", default="runs")
        p.add_argument("--html", help="write an HTML report here")

    p = sub.add_parser("run", help="run one prompt against a golden set")
    p.add_argument("suite"); p.add_argument("prompt"); common(p)
    p = sub.add_parser("ab", help="run baseline and candidate prompts and compare (one command)")
    p.add_argument("suite"); p.add_argument("base"); p.add_argument("cand"); common(p)
    p.add_argument("--max-drop", type=float, help="fail if the headline metric drops by more than this (0-1)")
    p.add_argument("--base-model", help="model for the baseline only")
    p = sub.add_parser("compare", help="compare two saved runs")
    p.add_argument("base"); p.add_argument("cand"); p.add_argument("--html"); p.add_argument("--max-drop", type=float)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("history", help="list saved runs of a suite")
    p.add_argument("suite"); p.add_argument("--runs-dir", default="runs")
    p = sub.add_parser("validate", help="lint golden sets")
    p.add_argument("suites", nargs="+")
    a = ap.parse_args(argv)

    try:
        if a.cmd == "validate":
            bad = 0
            for s in a.suites:
                try:
                    st = load_suite(s)
                    tags = sorted({t for c in st.cases for t in c.tags})
                    print(f"{GREEN('ok')}  {s}: {len(st.cases)} cases, task={st.task}, "
                          f"scorers={[x['type'] for x in st.scorers]}, tags={tags}, fp={st.fingerprint}")
                except GoldenSetError as e:
                    bad += 1
                    print(f"{RED('bad')} {e}")
            return 1 if bad else 0
        if a.cmd == "run":
            suite = load_suite(a.suite)
            rec, path = _do_run(a, suite, a.prompt, a.judge_model)
            _print_run(rec, path)
            if a.html:
                print(DIM(f"  report {report.write(a.html, run=rec)}"))
            return 0
        if a.cmd == "ab":
            suite = load_suite(a.suite)
            model = a.model
            a.model = a.base_model or model
            base, _ = _do_run(a, suite, a.base, a.judge_model)
            a.model = model
            cand, _ = _do_run(a, suite, a.cand, a.judge_model)
            cmp = compare(base, cand, a.max_drop)
            _print_cmp(cmp)
            if a.html:
                print(DIM(f"  report {report.write(a.html, cmp=cmp)}"))
            return 1 if cmp["gate"]["failed"] else 0
        if a.cmd == "compare":
            cmp = compare(runner.load(a.base), runner.load(a.cand), a.max_drop)
            if a.json:
                print(json.dumps(cmp, indent=1, default=str))
            else:
                _print_cmp(cmp)
            if a.html:
                print(DIM(f"  report {report.write(a.html, cmp=cmp)}"))
            return 1 if cmp["gate"]["failed"] else 0
        if a.cmd == "history":
            rows = sorted((runner.load(p) for p in Path(a.runs_dir).glob(f"{a.suite}__*.json")),
                          key=lambda r: r["created"])
            print(f"{'created':<26}{'prompt':<28}{'model':<34}{'headline':>9}{'p50 s':>8}{'cost $':>10}")
            for r in rows:
                t = r["totals"]
                print(f"{r['created']:<26}{r['prompt']['label']:<28}{r['prompt']['model'][-33:]:<34}"
                      f"{r['headline']['value']*100:8.1f}%{t['latency_p50_s']:8.2f}{t['cost_usd']:10.4f}")
            return 0
    except (GoldenSetError, ValueError, FileNotFoundError) as e:
        print(RED(f"error: {e}"), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
