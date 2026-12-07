import json
from pathlib import Path

import pytest

from evalh.golden import GoldenSetError, load_suite

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name,n", [("ticket_routing", 40), ("invoice_extraction", 20), ("finance_qa", 14)])
def test_shipped_suites_load(name, n):
    s = load_suite(ROOT / "golden" / f"{name}.yaml")
    assert len(s.cases) == n and len(s.fingerprint) == 12


def test_jsonl_with_header(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({"__suite__": True, "name": "s", "task": "qa"}) + "\n"
                 + json.dumps({"id": 1, "input": "hi", "expected": "x"}) + "\n")
    s = load_suite(p)
    assert s.name == "s" and s.cases[0].input == {"text": "hi"} and s.scorers == [{"type": "exact_match"}]


@pytest.mark.parametrize("body,msg", [
    ("name: s\ncases: []\n", "no cases"),
    ("cases:\n- {id: a, input: x}\n", "missing expected"),
    ("cases:\n- {id: a, input: x, expected: 1}\n- {id: a, input: y, expected: 2}\n", "duplicate"),
])
def test_bad_suites(tmp_path, body, msg):
    p = tmp_path / "s.yaml"
    p.write_text(body)
    with pytest.raises(GoldenSetError, match=msg):
        load_suite(p)


def test_bad_jsonl_line_reports_line_number(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text('{"id":1,"input":"a","expected":"b"}\n{oops\n')
    with pytest.raises(GoldenSetError, match=r"s.jsonl:2"):
        load_suite(p)


def test_fingerprint_changes_with_expected(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("cases:\n- {id: a, input: x, expected: 1}\n")
    f1 = load_suite(p).fingerprint
    p.write_text("cases:\n- {id: a, input: x, expected: 2}\n")
    assert load_suite(p).fingerprint != f1
