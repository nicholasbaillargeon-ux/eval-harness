"""Scorers turn (case, model output) into a per-case score in [0, 1] and roll
case scores up into suite metrics. Each scorer names one `primary` metric,
which is what comparisons and the regression gate look at.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any

from .providers import Provider

# ---------------------------------------------------------------- normalizers

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s.%-]")


def norm_text(v: Any, case_sensitive: bool = False) -> str:
    s = unicodedata.normalize("NFKC", "" if v is None else str(v)).strip()
    s = _WS.sub(" ", s)
    s = s.strip(" .\"'`*")
    return s if case_sensitive else s.lower()


def norm_number(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    neg = s.startswith("(") and s.endswith(")")
    s = re.sub(r"[^\d.,\-]", "", s)
    if "," in s and "." in s:
        # whichever separator comes last is the decimal point
        s = s.replace(",", "") if s.rfind(".") > s.rfind(",") else s.replace(".", "").replace(",", ".")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        s = s.replace(",", "") if len(tail) == 3 else head.replace(",", "") + "." + tail
    try:
        f = float(s)
    except ValueError:
        return None
    return -f if neg else f


_DATE_FORMATS = ["%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d.%m.%Y", "%B %d, %Y", "%b %d, %Y",
                 "%d %B %Y", "%d %b %Y", "%Y-%m-%dT%H:%M:%S", "%b. %d, %Y"]


def norm_date(v: Any) -> str | None:
    if v is None:
        return None
    s = _WS.sub(" ", str(v).strip()).replace("Sept", "Sep")
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s)
    for f in _DATE_FORMATS:
        try:
            return datetime.strptime(s, f).date().isoformat()
        except ValueError:
            pass
    return None


def is_null(v: Any) -> bool:
    return v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a", "na", "unknown"))


def field_match(kind: str, got: Any, want: Any, tol: float = 0.01) -> bool:
    if is_null(want) or is_null(got):
        return is_null(want) and is_null(got)
    if kind == "number":
        g, w = norm_number(got), norm_number(want)
        return g is not None and w is not None and abs(g - w) <= tol
    if kind == "date":
        return norm_date(got) is not None and norm_date(got) == norm_date(want)
    if kind == "fuzzy":
        a, b = norm_text(got), norm_text(want)
        a, b = _PUNCT.sub("", a), _PUNCT.sub("", b)
        return a == b or SequenceMatcher(None, a, b).ratio() >= 0.85 or (len(b) >= 4 and (b in a or a in b))
    if kind == "set":
        to_set = lambda x: {norm_text(i) for i in (x if isinstance(x, list) else str(x).split(","))}
        return to_set(got) == to_set(want)
    if kind == "code":  # currency codes, ids: case-insensitive, no spaces
        return norm_text(got).replace(" ", "").upper() == norm_text(want).replace(" ", "").upper()
    return norm_text(got) == norm_text(want)


def pick(output: Any, field: str | None) -> Any:
    if field and isinstance(output, dict):
        return output.get(field)
    return output


# ---------------------------------------------------------------- scorers

class Scorer:
    type = "base"
    primary = "score"

    def __init__(self, **cfg: Any):
        self.cfg = cfg
        self.name = cfg.get("name", self.type)

    def score(self, case, output: Any) -> dict[str, Any]:
        raise NotImplementedError

    def aggregate(self, rows: list[dict[str, Any]], cases) -> dict[str, Any]:
        n = len(rows) or 1
        return {"score": sum(r["score"] for r in rows) / n, "pass_rate": sum(r["passed"] for r in rows) / n}


class ExactMatch(Scorer):
    type, primary = "exact_match", "accuracy"

    def score(self, case, output):
        got = norm_text(pick(output, self.cfg.get("field")), self.cfg.get("case_sensitive", False))
        wants = case.expected if isinstance(case.expected, list) else [case.expected]
        wants = [norm_text(pick(w, self.cfg.get("field")), self.cfg.get("case_sensitive", False)) for w in wants]
        ok = got in wants
        return {"score": float(ok), "passed": ok, "detail": {"got": got, "want": wants[0] if len(wants) == 1 else wants}}

    def aggregate(self, rows, cases):
        n = len(rows) or 1
        return {"accuracy": sum(r["passed"] for r in rows) / n, "n": len(rows)}


class FieldAccuracy(Scorer):
    """Field-by-field accuracy for structured extraction.
    cfg.fields: {name: kind} or {name: {kind, tol}}; kind in exact|number|date|fuzzy|set|code."""
    type, primary = "field_accuracy", "field_accuracy"

    def _fields(self):
        out = {}
        for k, v in (self.cfg.get("fields") or {}).items():
            out[k] = (v, 0.01) if isinstance(v, str) else (v.get("kind", "exact"), v.get("tol", 0.01))
        return out

    def score(self, case, output):
        fields = self._fields() or {k: ("exact", 0.01) for k in case.expected}
        if not isinstance(output, dict):
            res = {f: False for f in fields}
            return {"score": 0.0, "passed": False, "detail": {"fields": res, "error": "output is not a JSON object"}}
        res, diffs = {}, {}
        for f, (kind, tol) in fields.items():
            want, got = case.expected.get(f), output.get(f)
            res[f] = field_match(kind, got, want, tol)
            if not res[f]:
                diffs[f] = {"got": got, "want": want}
        sc = sum(res.values()) / len(res)
        return {"score": sc, "passed": all(res.values()), "detail": {"fields": res, "diffs": diffs}}

    def aggregate(self, rows, cases):
        n = len(rows) or 1
        per = defaultdict(list)
        for r in rows:
            for f, ok in r["detail"]["fields"].items():
                per[f].append(ok)
        return {"field_accuracy": sum(r["score"] for r in rows) / n,
                "record_exact": sum(r["passed"] for r in rows) / n,
                "per_field": {f: sum(v) / len(v) for f, v in per.items()}}


class Classification(Scorer):
    """Single-label classification: accuracy, per-class precision/recall/F1, macro averages,
    confusion matrix. An output outside `labels` counts as wrong (and as label '<invalid>')."""
    type, primary = "classification", "macro_f1"

    def _label(self, output):
        v = norm_text(pick(output, self.cfg.get("field")))
        labels = [norm_text(l) for l in self.cfg.get("labels", [])]
        if labels and v not in labels:
            # tolerate "Category: billing" or a trailing explanation, but only an unambiguous hit
            hits = [l for l in labels if re.search(rf"\b{re.escape(l)}\b", v)]
            v = hits[0] if len(hits) == 1 else "<invalid>"
        return v

    def score(self, case, output):
        got, want = self._label(output), norm_text(pick(case.expected, self.cfg.get("field")))
        return {"score": float(got == want), "passed": got == want, "detail": {"got": got, "want": want}}

    def aggregate(self, rows, cases):
        labels = [norm_text(l) for l in self.cfg.get("labels", [])] or sorted({r["detail"]["want"] for r in rows})
        pairs = [(r["detail"]["want"], r["detail"]["got"]) for r in rows]
        conf = {w: Counter() for w in labels}
        for w, g in pairs:
            conf.setdefault(w, Counter())[g] += 1
        per = {}
        for l in labels:
            tp = sum(1 for w, g in pairs if w == l and g == l)
            fp = sum(1 for w, g in pairs if w != l and g == l)
            fn = sum(1 for w, g in pairs if w == l and g != l)
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            per[l] = {"precision": p, "recall": r, "f1": f1, "support": tp + fn}
        present = [l for l in labels if per[l]["support"] > 0]
        m = lambda k: sum(per[l][k] for l in present) / (len(present) or 1)
        n = len(pairs) or 1
        return {"accuracy": sum(w == g for w, g in pairs) / n, "macro_precision": m("precision"),
                "macro_recall": m("recall"), "macro_f1": m("f1"), "per_class": per,
                "invalid": sum(g == "<invalid>" for _, g in pairs),
                "confusion": {w: dict(c) for w, c in conf.items()}, "labels": labels}


JUDGE_SYSTEM = """You are a strict grader. Grade the candidate answer against the reference answer and rubric.
Score on a 1-5 scale:
5 = fully correct and complete; covers every required point; nothing false.
4 = correct; minor omission or imprecision that would not mislead.
3 = partly correct; misses a required point OR contains a minor error.
2 = mostly wrong or misleading, with some correct elements.
1 = wrong, irrelevant, or refuses.
Judge substance, not style or length. A confident wrong number is worse than an omission.
Reply with only a JSON object: {"score": <1-5>, "missing": [<required points not covered>], "errors": [<false statements>], "reason": "<one sentence>"}"""


class LLMJudge(Scorer):
    """Grades free-text answers against a reference and rubric with a judge model.
    cfg: model, rubric, pass_threshold (default 4), params. Case.expected is the reference
    answer (str) or {answer, must_include: [...]}."""
    type, primary = "llm_judge", "pass_rate"

    def __init__(self, provider: Provider | None = None, **cfg):
        super().__init__(**cfg)
        self.provider = provider

    def messages(self, case, output) -> list[dict[str, str]]:
        exp = case.expected if isinstance(case.expected, dict) else {"answer": case.expected}
        must = exp.get("must_include") or []
        q = case.input.get("question") or case.input.get("text") or json.dumps(case.input)
        user = (f"QUESTION:\n{q}\n\nREFERENCE ANSWER:\n{exp.get('answer', '')}\n\n"
                + ("REQUIRED POINTS:\n" + "\n".join(f"- {m}" for m in must) + "\n\n" if must else "")
                + (f"RUBRIC:\n{self.cfg['rubric'].strip()}\n\n" if self.cfg.get("rubric") else "")
                + f"CANDIDATE ANSWER:\n{output if isinstance(output, str) else json.dumps(output)}")
        return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]

    def score(self, case, output):
        if self.provider is None:
            raise RuntimeError("llm_judge needs a provider")
        if output in (None, ""):
            return {"score": 0.0, "passed": False, "detail": {"judge_score": 1, "reason": "empty answer"},
                    "judge": {"cost_usd": 0.0, "latency_s": 0.0}}
        params = dict(self.cfg.get("params") or {"temperature": 0, "max_tokens": 3000, "reasoning_effort": "low"})
        model = self.cfg.get("model", "openrouter/deepseek/deepseek-v4-pro")
        cost = lat = 0.0
        attempts = 1 + max(0, int(self.cfg.get("retries", 2)))
        c, parsed, attempt = None, None, 0
        for attempt in range(attempts):
            c = self.provider.complete(model, self.messages(case, output), params)
            cost, lat = cost + (c.cost_usd or 0.0), lat + c.latency_s
            parsed = parse_json(c.text) if not c.error else None
            if isinstance(parsed, dict) and "score" in parsed:
                break
            if c.error and "finish_reason=length" in c.error and params.get("max_tokens"):
                params["max_tokens"] = int(params["max_tokens"]) * 2  # reasoning used the whole budget
        assert c is not None  # attempts >= 1
        judge_meta = {"cost_usd": cost, "latency_s": lat, "cached": c.cached, "attempts": attempt + 1}
        if not isinstance(parsed, dict) or "score" not in parsed:
            # The grader failed, not the answer: the case is unscored, never a silent fail.
            return {"score": 0.0, "passed": False, "judge": judge_meta,
                    "detail": {"judge_score": None, "reason": f"judge failed: {c.error or c.text[:200]}"},
                    "judge_error": True}
        js = max(1, min(5, round(float(parsed["score"]))))
        thr = self.cfg.get("pass_threshold", 4)
        return {"score": (js - 1) / 4, "passed": js >= thr, "judge": judge_meta,
                "detail": {"judge_score": js, "reason": parsed.get("reason", ""),
                           "missing": parsed.get("missing") or [], "errors": parsed.get("errors") or []}}

    def aggregate(self, rows, cases):
        n = len(rows) or 1
        js = [r["detail"].get("judge_score") for r in rows if r["detail"].get("judge_score")]
        # rows reaching here are the scored ones; the runner holds back judge failures
        dist = Counter(js)
        return {"pass_rate": sum(r["passed"] for r in rows) / n,
                "mean_judge_score": sum(js) / len(js) if js else 0.0,
                "judge_errors": sum(1 for r in rows if r.get("judge_error")),
                "judge_cost_usd": sum((r.get("judge") or {}).get("cost_usd", 0) for r in rows),
                "distribution": {str(k): dist.get(k, 0) for k in range(1, 6)}}


REGISTRY: dict[str, type[Scorer]] = {s.type: s for s in (ExactMatch, FieldAccuracy, Classification, LLMJudge)}


def build_scorers(specs: list[dict[str, Any]], judge_provider: Provider | None = None) -> list[Scorer]:
    out = []
    for spec in specs:
        spec = dict(spec)
        t = spec.pop("type")
        if t not in REGISTRY:
            raise ValueError(f"unknown scorer '{t}' (have: {', '.join(REGISTRY)})")
        out.append(LLMJudge(provider=judge_provider, **spec) if t == "llm_judge" else REGISTRY[t](**spec))
    return out


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json(text: str) -> Any:
    """Lenient JSON: strips code fences and surrounding prose; returns None on failure."""
    if not text:
        return None
    m = _FENCE.search(text)
    s = m.group(1) if m else text
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(s)):
            depth += {"{": 1, "}": -1}.get(s[i], 0)
            if depth == 0:
                try:
                    return json.loads(s[start:i + 1])
                except json.JSONDecodeError:
                    break
        start = s.find("{", start + 1)
    return None
