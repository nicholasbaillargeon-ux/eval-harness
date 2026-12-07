import pytest

from evalh.golden import Case
from evalh.providers import FunctionProvider
from evalh.scorers import (
    Classification,
    ExactMatch,
    FieldAccuracy,
    LLMJudge,
    build_scorers,
)


def C(exp, **inp):
    return Case(id="x", input=inp or {"text": "t"}, expected=exp)


def test_exact_match_normalises_and_accepts_alternatives():
    s = ExactMatch()
    assert s.score(C("billing"), " Billing.\n")["passed"]
    assert s.score(C(["6%", "6.0%"]), "6.0%")["passed"]
    assert not s.score(C("billing"), "billing issue")["passed"]


def test_classification_metrics_match_hand_computation():
    s = Classification(labels=["a", "b", "c"])
    pairs = [("a", "a"), ("a", "a"), ("a", "b"), ("b", "b"), ("b", "a"), ("c", "c"), ("c", "zzz")]
    rows = [s.score(C(w), g) for w, g in pairs]
    m = s.aggregate(rows, None)
    # a: tp2 fp1 fn1 -> p=2/3 r=2/3; b: tp1 fp1 fn1 -> .5/.5; c: tp1 fp0 fn1 -> 1/.5
    assert m["per_class"]["a"]["precision"] == pytest.approx(2 / 3)
    assert m["per_class"]["c"]["recall"] == pytest.approx(0.5)
    assert m["per_class"]["c"]["f1"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(4 / 7)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.5 + 2 / 3) / 3)
    assert m["invalid"] == 1
    assert m["confusion"]["c"] == {"c": 1, "<invalid>": 1}


def test_classification_tolerates_wrapped_label_but_not_ambiguity():
    s = Classification(labels=["billing", "technical"])
    assert s.score(C("billing"), "Category: Billing")["passed"]
    assert s.score(C("billing"), "billing or technical")["detail"]["got"] == "<invalid>"


def test_field_accuracy_partial_credit_and_breakdown():
    s = FieldAccuracy(fields={"total": "number", "currency": "code", "date": "date"})
    r1 = s.score(C({"total": 10, "currency": "USD", "date": "2026-01-02"}), {"total": "10.00", "currency": "usd", "date": "Jan 2, 2026"})
    r2 = s.score(C({"total": 10, "currency": "USD", "date": "2026-01-02"}), {"total": 11, "currency": "USD"})
    r3 = s.score(C({"total": 10, "currency": "USD", "date": "2026-01-02"}), None)
    assert r1["score"] == 1 and r1["passed"]
    assert r2["score"] == pytest.approx(1 / 3) and set(r2["detail"]["diffs"]) == {"total", "date"}
    assert r3["score"] == 0
    m = s.aggregate([r1, r2, r3], None)
    assert m["per_field"]["currency"] == pytest.approx(2 / 3)
    assert m["record_exact"] == pytest.approx(1 / 3)


def test_llm_judge_parses_scores_and_handles_garbage():
    replies = iter(['{"score": 5, "reason": "ok"}', '```json\n{"score": 3, "missing": ["x"]}\n```', "I think it's fine"])
    j = LLMJudge(provider=FunctionProvider(lambda m, model: next(replies)), model="judge")
    case = Case(id="q", input={"question": "?"}, expected={"answer": "A", "must_include": ["x"]})
    a, b, c = (j.score(case, "answer") for _ in range(3))
    assert a["passed"] and a["score"] == 1.0
    assert not b["passed"] and b["score"] == 0.5 and b["detail"]["missing"] == ["x"]
    assert not c["passed"] and c.get("judge_error")
    assert j.score(case, "")["detail"]["reason"] == "empty answer"
    msgs = j.messages(case, "cand")
    assert "REQUIRED POINTS" in msgs[1]["content"] and "cand" in msgs[1]["content"]


def test_build_scorers_rejects_unknown():
    with pytest.raises(ValueError):
        build_scorers([{"type": "bleu"}])
