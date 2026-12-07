"""End-to-end CLI test with the HTTP provider swapped for a fake."""
from pathlib import Path

import pytest

from evalh import cli
from evalh.golden import load_suite
from evalh.providers import FunctionProvider

ROOT = Path(__file__).resolve().parents[1]
GOLD = {c.input["text"]: c.expected for c in load_suite(ROOT / "golden" / "ticket_routing.yaml").cases}


def fake_factory(a):
    def fn(messages, model):
        text = messages[-1]["content"].split("Ticket: ")[-1].strip()
        lab = GOLD.get(text, "other")
        sysmsg = messages[0]["content"] if messages[0]["role"] == "system" else ""
        if "support (anything broken)" in sysmsg:   # v3's renamed queue
            return "support" if lab == "technical" else lab
        return lab
    return FunctionProvider(fn, latency_s=0.3)


@pytest.fixture(autouse=True)
def fake_provider(monkeypatch):
    monkeypatch.setattr(cli, "_provider", fake_factory)


def test_ab_one_command_regression_exits_nonzero(tmp_path, capsys):
    code = cli.main(["ab", str(ROOT / "golden/ticket_routing.yaml"), str(ROOT / "prompts/routing/v2.yaml"),
                     str(ROOT / "prompts/routing/v3.yaml"), "--runs-dir", str(tmp_path / "runs"),
                     "--html", str(tmp_path / "r.html")])
    out = capsys.readouterr().out
    assert code == 1 and "REGRESSED" in out
    assert (tmp_path / "r.html").exists() and len(list((tmp_path / "runs").glob("*.json"))) == 2


def test_run_history_compare(tmp_path, capsys):
    rd = str(tmp_path / "runs")
    assert cli.main(["run", str(ROOT / "golden/ticket_routing.yaml"), str(ROOT / "prompts/routing/v1.yaml"), "--runs-dir", rd]) == 0
    assert cli.main(["run", str(ROOT / "golden/ticket_routing.yaml"), str(ROOT / "prompts/routing/v1.yaml"), "--runs-dir", rd]) == 0
    runs = sorted(Path(rd).glob("*.json"))
    assert cli.main(["compare", str(runs[0]), str(runs[1])]) == 0
    assert "NO CHANGE" in capsys.readouterr().out
    assert cli.main(["history", "ticket_routing", "--runs-dir", rd]) == 0
    assert "router@v1" in capsys.readouterr().out


def test_validate(capsys, tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("cases: []\n")
    assert cli.main(["validate", str(ROOT / "golden/finance_qa.yaml")]) == 0
    assert cli.main(["validate", str(bad)]) == 1


def test_missing_file_is_a_clean_error(capsys):
    assert cli.main(["run", "nope.yaml", "nope.yaml"]) == 2


def test_prompt_that_does_not_fit_the_suite_is_bad_input(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_provider", fake_factory)
    rc = cli.main(["run", str(ROOT / "golden/ticket_routing.yaml"), str(ROOT / "prompts/qa/v1.yaml"),
                   "--runs-dir", str(tmp_path)])
    err = capsys.readouterr().err
    assert rc == 2 and "does not fit golden set ticket_routing" in err and "question" in err
