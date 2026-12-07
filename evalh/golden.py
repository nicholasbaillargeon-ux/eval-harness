"""Golden sets: suites of cases with known-correct answers.

A suite is a YAML file. Cases live inline under `cases:` or in a JSONL file
named by `cases_file:` (one JSON object per line). A bare .jsonl path also
loads; then the first line may be a header object with `"__suite__": true`.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class GoldenSetError(ValueError):
    pass


@dataclass
class Case:
    id: str
    input: dict[str, Any]
    expected: Any
    tags: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Suite:
    name: str
    task: str
    scorers: list[dict[str, Any]]
    cases: list[Case]
    description: str = ""
    path: str = ""

    @property
    def fingerprint(self) -> str:
        blob = json.dumps(
            [self.scorers, [(c.id, c.input, c.expected) for c in self.cases]],
            sort_keys=True, default=str,
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _parse_case(raw: dict[str, Any], where: str) -> Case:
    if not isinstance(raw, dict):
        raise GoldenSetError(f"{where}: case must be a mapping, got {type(raw).__name__}")
    missing = [k for k in ("id", "input", "expected") if k not in raw]
    if missing:
        raise GoldenSetError(f"{where}: case missing {', '.join(missing)}")
    inp = raw["input"]
    if isinstance(inp, str):
        inp = {"text": inp}
    known = {"id", "input", "expected", "tags"}
    return Case(
        id=str(raw["id"]), input=inp, expected=raw["expected"],
        tags=list(raw.get("tags") or []),
        meta={k: v for k, v in raw.items() if k not in known},
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise GoldenSetError(f"{path}:{n}: invalid JSON ({e.msg})") from e
    return rows


def load_suite(path: str | Path) -> Suite:
    path = Path(path)
    if not path.exists():
        raise GoldenSetError(f"golden set not found: {path}")
    if path.suffix == ".jsonl":
        rows = _read_jsonl(path)
        header = rows.pop(0) if rows and rows[0].get("__suite__") else {}
        doc = {**header, "cases": rows}
        doc.setdefault("name", path.stem)
    else:
        doc = yaml.safe_load(path.read_text()) or {}
        if "cases_file" in doc:
            doc["cases"] = _read_jsonl(path.parent / doc["cases_file"])
    cases_raw = doc.get("cases") or []
    if not cases_raw:
        raise GoldenSetError(f"{path}: no cases")
    cases = [_parse_case(c, f"{path} case #{i + 1}") for i, c in enumerate(cases_raw)]
    ids = [c.id for c in cases]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise GoldenSetError(f"{path}: duplicate case ids {dupes}")
    scorers = doc.get("scorers") or [{"type": "exact_match"}]
    return Suite(
        name=doc.get("name", path.stem), task=doc.get("task", "generic"),
        scorers=scorers, cases=cases, description=doc.get("description", ""),
        path=str(path),
    )
