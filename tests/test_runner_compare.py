import json
from pathlib import Path

import pytest

from evalh import report, runner
from evalh.compare import compare, mcnemar_exact, paired_bootstrap
from evalh.golden import load_suite
from evalh.prompts import PromptSpec, load_prompt
from evalh.providers import FunctionProvider

ROOT = Path(__file__).resolve().parents[1]
ROUTING = load_suite(ROOT / "golden" / "ticket_routing.yaml")
GOLD = {c.input["text"]: c.expected for c in ROUTING.cases}


def oracle(wrong_ids=(), rename=None):
    """Answers correctly except on the given case ids; optionally renames a label."""
    wrong = {c.input["text"] for c in ROUTING.cases if c.id in wrong_ids}

    def fn(messages, model):
        text = messages[-1]["content"].split("Ticket: ")[-1]
        lab = GOLD[text]
        if text in wrong:
            lab = "other" if lab != "other" else "sales"
        return rename.get(lab, lab) if rename else lab
    return fn


P = PromptSpec(name="r", version="t", model="fake", user="Ticket: {{ text }}")


def test_run_record_shape_and_metrics():
    rec = runner.run(ROUTING, P, FunctionProvider(oracle(["t01", "t05"]), latency_s=0.5, cost_per_call=0.001))
    assert rec["totals"]["n"] == 40 and rec["totals"]["passed"] == 38
    assert rec["metrics"]["classification"]["accuracy"] == pytest.approx(38 / 40)
    assert rec["headline"]["metric"] == "macro_f1"
    assert rec["totals"]["cost_usd"] == pytest.approx(0.04)
    assert rec["totals"]["latency_p50_s"] == pytest.approx(0.5)
    json.dumps(rec)  # must be serialisable


def test_tag_filter_and_limit():
    rec = runner.run(ROUTING, P, FunctionProvider(oracle()), tags=["noisy"])
    assert rec["totals"]["n"] == sum("noisy" in c.tags for c in ROUTING.cases)
    assert runner.run(ROUTING, P, FunctionProvider(oracle()), limit=5)["totals"]["n"] == 5


def test_provider_errors_are_scored_not_raised():
    def boom(m, model):
        raise RuntimeError("rate limited")
    rec = runner.run(ROUTING, P, FunctionProvider(boom), limit=3)
    assert rec["totals"]["errors"] == 3 and rec["totals"]["passed"] == 0


def test_json_output_parse_failure_is_flagged():
    suite = load_suite(ROOT / "golden" / "invoice_extraction.yaml")
    p = PromptSpec(name="x", version="t", model="fake", user="{{ text }}", output="json")
    rec = runner.run(suite, p, FunctionProvider(lambda m, model: "sorry, cannot"), limit=2)
    assert all("parse" in c["error"] for c in rec["cases"])


def test_compare_detects_planted_regression():
    base = runner.run(ROUTING, P, FunctionProvider(oracle(["t23", "t24"])))
    cand = runner.run(ROUTING, P, FunctionProvider(oracle(rename={"technical": "support"})))
    cmp = compare(base, cand)
    n_tech = sum(c.expected == "technical" for c in ROUTING.cases)
    assert cmp["flips"]["regressed"] == n_tech and cmp["flips"]["fixed"] == 2
    assert cmp["verdict"] == "regressed" and cmp["gate"]["failed"]
    assert cmp["cases"][0]["kind"] == "regressed"


def test_compare_detects_real_improvement():
    base = runner.run(ROUTING, P, FunctionProvider(oracle([f"t{i:02d}" for i in range(1, 11)])))
    cand = runner.run(ROUTING, P, FunctionProvider(oracle()))
    cmp = compare(base, cand)
    assert cmp["verdict"] == "improved" and not cmp["gate"]["failed"]
    assert cmp["score_delta"]["ci95"][0] > 0


def test_small_change_is_not_called_significant():
    base = runner.run(ROUTING, P, FunctionProvider(oracle(["t01"])))
    cand = runner.run(ROUTING, P, FunctionProvider(oracle(["t02"])))
    cmp = compare(base, cand)
    assert cmp["verdict"] in ("no change", "worse (not significant)", "better (not significant)")
    assert not cmp["gate"]["failed"]


def test_max_drop_tolerance_gate():
    base = runner.run(ROUTING, P, FunctionProvider(oracle()))
    cand = runner.run(ROUTING, P, FunctionProvider(oracle(["t01"])))
    assert compare(base, cand, max_drop=0.0)["gate"]["failed"]
    assert not compare(base, cand, max_drop=0.10)["gate"]["failed"]


def test_compare_refuses_different_suites():
    a = runner.run(ROUTING, P, FunctionProvider(oracle()), limit=2)
    b = json.loads(json.dumps(a)); b["suite"]["name"] = "other"
    with pytest.raises(ValueError):
        compare(a, b)


def test_stats_helpers():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    assert mcnemar_exact(5, 5) == 1.0
    lo, hi = paired_bootstrap([0.0] * 30 + [1.0] * 10)
    assert 0 < lo < 0.25 < hi < 0.5


def test_save_load_latest(tmp_path):
    r1 = runner.run(ROUTING, P, FunctionProvider(oracle()), limit=2)
    p = runner.save(r1, tmp_path)
    assert runner.load(p)["id"] == r1["id"]
    assert runner.latest(tmp_path, "ticket_routing", label="r@t") == p
    assert runner.latest(tmp_path, "ticket_routing", label="nope") is None


def test_reports_render_and_escape(tmp_path):
    base = runner.run(ROUTING, P, FunctionProvider(lambda m, model: "<script>x</script>"), limit=3)
    cand = runner.run(ROUTING, P, FunctionProvider(oracle()), limit=3)
    html = report.render(cmp=compare(base, cand))
    assert "<script>x</script>" not in html and "&lt;script&gt;" in html
    assert "Verdict" in html and "Case-by-case diff" in html
    html2 = report.render(run=cand)
    assert "Confusion matrix" in html2


def test_shipped_prompts_render_every_case():
    for suite_name, folder in [("ticket_routing", "routing"), ("invoice_extraction", "extraction"), ("finance_qa", "qa")]:
        suite = load_suite(ROOT / "golden" / f"{suite_name}.yaml")
        for pf in (ROOT / "prompts" / folder).glob("*.yaml"):
            p = load_prompt(pf)
            for c in suite.cases:
                msgs = p.render(c.input)
                assert msgs[-1]["content"].strip()


def test_four_one_way_changes_in_twenty_are_not_significant():
    """The live run that caught the bootstrap overclaim: 4 of 20 cases down, none up, p = 0.125."""
    suite = load_suite(ROOT / "golden" / "invoice_extraction.yaml")
    p = PromptSpec(name="x", version="t", model="fake", user="{{ text }}", output="json")
    gold = {c.input["text"]: c.expected for c in suite.cases}
    def answers(broken):
        def fn(m, model):
            exp = dict(gold[m[-1]["content"]])
            if any(c.id in broken and c.input["text"] == m[-1]["content"] for c in suite.cases):
                exp["vendor"] = "WRONG"
            return json.dumps(exp)
        return FunctionProvider(fn)
    base = runner.run(suite, p, answers(()))
    four = compare(base, runner.run(suite, p, answers({"inv-01", "inv-02", "inv-03", "inv-04"})))
    assert four["case_moves"] == {"down": 4, "up": 0} and four["sign_p"] == pytest.approx(0.125)
    assert four["score_delta"]["ci95"][1] < 0          # the bootstrap alone would have said "regressed"
    assert four["verdict"] == "worse (not significant)" and not four["gate"]["failed"]
    seven = compare(base, runner.run(suite, p, answers({f"inv-{i:02d}" for i in range(1, 8)})))
    assert seven["verdict"] == "regressed" and seven["gate"]["failed"]
