"""Infrastructure failures (provider down, judge refused, judge out of tokens) must never be
scored as model failures. Found by the live backtest: one OpenRouter 402 on a judge call
turned a 92.9% run into 85.7% while the run reported zero errors."""
from pathlib import Path

import httpx
import pytest

from evalh import runner
from evalh.compare import compare, unscored
from evalh.golden import load_suite
from evalh.prompts import PromptSpec
from evalh.providers import Completion, FunctionProvider, OpenAICompatProvider
from evalh.scorers import LLMJudge

ROOT = Path(__file__).resolve().parents[1]
QA = load_suite(ROOT / "golden" / "finance_qa.yaml")
REF = {c.input["question"]: c.expected["answer"] for c in QA.cases}
ANSWER = FunctionProvider(lambda m, model: REF[m[-1]["content"]])
P = PromptSpec(name="qa", version="t", model="fake", user="{{ question }}")


class ScriptedJudge:
    """Judge provider that fails on chosen case ids and records every call's params."""

    def __init__(self, fail_ids=(), error="HTTP 402: credits", fail_times=99):
        self.fail = {c.input["question"]: c.id for c in QA.cases if c.id in fail_ids}
        self.error, self.fail_times, self.calls, self.seen = error, fail_times, [], {}

    def complete(self, model, messages, params):
        self.calls.append(dict(params))
        q = messages[1]["content"].split("QUESTION:\n")[1].split("\n\nREFERENCE")[0]
        if q in self.fail:
            n = self.seen[q] = self.seen.get(q, 0) + 1
            if n <= self.fail_times:
                return Completion(text="", latency_s=0.1, error=self.error)
        return Completion(text='{"score": 5, "reason": "ok"}', latency_s=0.1, cost_usd=0.001)


def test_judge_failure_is_unscored_not_failed():
    rec = runner.run(QA, P, ANSWER, judge_provider=ScriptedJudge(["qa-02"]), concurrency=1)
    t, m = rec["totals"], rec["metrics"]["llm_judge"]
    assert t["unscored"] == 1 and t["errors"] == 1
    assert m["pass_rate"] == 1.0          # 13/13 scored, not 13/14
    case = next(c for c in rec["cases"] if c["id"] == "qa-02")
    assert case["unscored"] and not case["passed"] and "judge failed" in case["error"]


def test_judge_retries_and_doubles_budget_when_reasoning_runs_out():
    j = ScriptedJudge(["qa-01"], error="empty completion (finish_reason=length); raise max_tokens", fail_times=1)
    judge = LLMJudge(provider=j, model="judge", params={"max_tokens": 1000})
    r = judge.score(QA.cases[0], "an answer")
    assert r["passed"] and r["judge"]["attempts"] == 2
    assert [c["max_tokens"] for c in j.calls] == [1000, 2000]


def test_judge_gives_up_after_retries():
    judge = LLMJudge(provider=ScriptedJudge(["qa-01"]), model="judge", retries=2)
    r = judge.score(QA.cases[0], "an answer")
    assert r.get("judge_error") and r["judge"]["attempts"] == 3 and r["detail"]["judge_score"] is None


def test_compare_leaves_unscored_cases_out():
    base = runner.run(QA, P, ANSWER, judge_provider=ScriptedJudge())
    cand = runner.run(QA, P, ANSWER, judge_provider=ScriptedJudge(["qa-05"]))
    c = compare(base, cand)
    assert c["flips"]["regressed"] == 0 and c["verdict"] == "no change" and not c["gate"]["failed"]
    assert c["unscored"] == ["qa-05"] and any("unscored" in w for w in c["warnings"])


def test_many_unscored_cases_make_the_verdict_inconclusive_and_fail_the_gate():
    base = runner.run(QA, P, ANSWER, judge_provider=ScriptedJudge())
    cand = runner.run(QA, P, ANSWER, judge_provider=ScriptedJudge(["qa-01", "qa-02", "qa-03"]))
    c = compare(base, cand)
    assert c["verdict"] == "inconclusive" and c["gate"]["failed"]


def test_provider_outage_is_not_a_regression():
    base = runner.run(QA, P, ANSWER, judge_provider=ScriptedJudge())
    def flaky(m, model):
        if "survivorship" in m[-1]["content"].lower():
            raise RuntimeError("503 upstream")
        return REF[m[-1]["content"]]
    cand = runner.run(QA, P, FunctionProvider(flaky), judge_provider=ScriptedJudge())
    assert cand["totals"]["unscored"] == 1
    assert compare(base, cand)["flips"]["regressed"] == 0


def test_old_run_files_infer_unscored():
    assert unscored({"error": "HTTP 500", "scores": {}})
    assert not unscored({"error": "could not parse JSON from model output", "scores": {}})
    assert unscored({"error": None, "scores": {"llm_judge": {"judge_error": True}}})
    assert not unscored({"error": None, "scores": {"exact_match": {"passed": False}}})


def test_openrouter_credit_402_is_retried(monkeypatch, tmp_path):
    monkeypatch.setattr("evalh.providers.time.sleep", lambda s: None)
    hits = []
    def handler(req):
        hits.append(1)
        if len(hits) < 3:
            return httpx.Response(402, json={"error": {"message": "This request would exceed your available credits"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
    p = OpenAICompatProvider(base_url="http://x/v1", api_key="k", cache=False, cache_dir=None)
    p.client = httpx.Client(transport=httpx.MockTransport(handler))
    c = p.complete("m", [{"role": "user", "content": "hi"}], {})
    assert c.text == "ok" and c.error is None and len(hits) == 3


def test_other_402_is_not_retried(monkeypatch):
    monkeypatch.setattr("evalh.providers.time.sleep", lambda s: None)
    hits = []
    def handler(req):
        hits.append(1)
        return httpx.Response(402, json={"error": {"message": "payment required: card declined"}})
    p = OpenAICompatProvider(base_url="http://x/v1", api_key="k", cache=False, cache_dir=None)
    p.client = httpx.Client(transport=httpx.MockTransport(handler))
    c = p.complete("m", [{"role": "user", "content": "hi"}], {})
    assert c.error and c.error.startswith("HTTP 402") and len(hits) == 1


def test_crashing_scorer_leaves_the_case_unscored():
    from evalh import scorers

    class Boom(scorers.ExactMatch):
        def score(self, case, output):
            raise ValueError("bad normaliser")
    suite = load_suite(ROOT / "golden" / "ticket_routing.yaml")
    real = scorers.build_scorers
    try:
        runner.build_scorers = lambda specs, jp=None: [*real(specs[:1], jp), Boom(name="exact_match")]
        rec = runner.run(suite, PromptSpec(name="r", version="t", model="f", user="{{ text }}"),
                         FunctionProvider(lambda m, model: "billing"), limit=3)
    finally:
        runner.build_scorers = real
    assert rec["totals"]["unscored"] == 3
    assert all("crashed" in c["error"] for c in rec["cases"])
    assert unscored({"error": None, "scores": {"x": {"scorer_error": True}}})


def test_negative_retries_still_calls_the_judge_once():
    r = LLMJudge(provider=ScriptedJudge(), model="judge", retries=-3).score(QA.cases[0], "x")
    assert r["passed"] and r["judge"]["attempts"] == 1


def test_report_without_input_is_a_clear_error():
    from evalh import report
    with pytest.raises(ValueError, match="run or a comparison"):
        report.render()
