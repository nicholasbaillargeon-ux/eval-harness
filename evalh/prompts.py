"""Prompt versions: a YAML file naming the model, params and templates."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jinja2
import yaml

_env = jinja2.Environment(undefined=jinja2.StrictUndefined, keep_trailing_newline=False)


@dataclass
class PromptSpec:
    name: str
    version: str
    model: str
    user: str
    system: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    output: str = "text"  # text | json
    notes: str = ""
    path: str = ""

    @property
    def fingerprint(self) -> str:
        blob = json.dumps([self.model, self.system, self.user, self.params, self.output], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    @property
    def label(self) -> str:
        return f"{self.name}@{self.version}"

    def render(self, case_input: dict[str, Any]) -> list[dict[str, str]]:
        ctx = {"input": case_input, **case_input}
        msgs = []
        if self.system:
            msgs.append({"role": "system", "content": _env.from_string(self.system).render(**ctx).strip()})
        msgs.append({"role": "user", "content": _env.from_string(self.user).render(**ctx).strip()})
        return msgs


def load_prompt(path: str | Path, model: str | None = None) -> PromptSpec:
    path = Path(path)
    doc = yaml.safe_load(path.read_text()) or {}
    for k in ("model", "user"):
        if not doc.get(k) and not (k == "model" and model):
            raise ValueError(f"{path}: prompt needs '{k}'")
    return PromptSpec(
        name=doc.get("name", path.parent.name), version=str(doc.get("version", path.stem)),
        model=model or doc["model"], user=doc["user"], system=doc.get("system", ""),
        params=doc.get("params") or {}, output=doc.get("output", "text"),
        notes=doc.get("notes", ""), path=str(path),
    )
