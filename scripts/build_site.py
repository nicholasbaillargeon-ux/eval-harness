"""Build the showcase site from backtest results: site/dist/index.html + reports/."""
from __future__ import annotations

import json
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evalh.golden import load_suite

BT = ROOT / "backtest"
DIST = ROOT / "site" / "dist"
NAMES = {"ticket_routing": "Ticket routing", "invoice_extraction": "Invoice extraction", "finance_qa": "Finance Q&A"}


def tests():
    junit = BT / "junit.xml"
    # pytest records the machine's hostname; this file is committed, so drop it
    junit.write_text(re.sub(r' hostname="[^"]*"', "", junit.read_text()))
    root = ET.parse(junit).getroot()
    ts = root if root.tag == "testsuite" else root.find("testsuite")
    if ts is None:
        raise SystemExit("backtest/junit.xml has no <testsuite>; rerun pytest --junitxml=backtest/junit.xml")
    cases = []
    for tc in ts.iter("testcase"):
        ok = tc.find("failure") is None and tc.find("error") is None and tc.find("skipped") is None
        cls = tc.get("classname") or "unknown"
        cases.append({"file": cls.split(".")[-1] + ".py", "name": tc.get("name") or "", "ok": ok})
    return {"total": len(cases), "passed": sum(c["ok"] for c in cases),
            "time": round(float(ts.get("time") or 0), 2),
            "cases": cases}


def report_title(name: str) -> str:
    stem = name[:-5]
    for k, v in NAMES.items():
        if stem.startswith(k):
            rest = stem[len(k) + 1:]
            if rest.endswith("_run"):
                return f"{v}: prompt {rest[:-4]} run"
            if "deepseek_vs_qwen" in rest:
                return f"{v}: v2 on DeepSeek vs Qwen"
            a, _, b = rest.partition("_vs_")
            return f"{v}: {a} vs {b}"
    if stem == "cli_v2_v3":
        return "CLI: planted regression, routing v2 vs v3"
    return stem


def main():
    summary = json.loads((BT / "summary.json").read_text())
    cases = {}
    for k in summary["suites"]:
        s = load_suite(ROOT / "golden" / f"{k}.yaml")
        cases[k] = [{"id": c.id, "input": c.input, "expected": c.expected, "tags": c.tags} for c in s.cases]
    if DIST.exists():
        shutil.rmtree(DIST)
    (DIST / "reports").mkdir(parents=True)
    reps = []
    order = ["cli_v2_v3"] + [f"{k}_" for k in NAMES]
    files = sorted((BT / "reports").glob("*.html"),
                   key=lambda p: next((i for i, o in enumerate(order) if p.name.startswith(o)), 9))
    for p in files:
        shutil.copy(p, DIST / "reports" / p.name)
        reps.append({"file": f"reports/{p.name}", "title": report_title(p.name)})
    summary["planted"]["stdout"] = summary["planted"]["stdout"].replace(str(ROOT) + "/", "")  # no home paths on a public page
    data = {"summary": summary, "cases": cases, "tests": tests(), "reports": reps,
            "built": time.strftime("%Y-%m-%d %H:%M")}
    blob = json.dumps(data, ensure_ascii=False, default=str).replace("</", "<\\/")
    html = (ROOT / "site" / "template.html").read_text().replace("__DATA__", blob)
    (DIST / "index.html").write_text(html)
    print(f"wrote {DIST/'index.html'} ({len(html)/1024:.0f} KB), {len(reps)} reports")


if __name__ == "__main__":
    main()
