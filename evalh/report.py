"""Self-contained HTML reports for a single run or a comparison of two runs."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import jinja2

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{ title }}</title>
<style>
:root{color-scheme:light dark;--bg:light-dark(#fff,#111315);--ink:light-dark(#15171a,#e9ebee);--mute:light-dark(#5d636b,#9aa1aa);--rule:light-dark(#e3e6ea,#2a2e33);--panel:light-dark(#f5f6f8,#181b1e);--up:light-dark(#0b7a3e,#4cc98a);--down:light-dark(#c62a1c,#ff6b5e);--acc:#ff4f00}
*{box-sizing:border-box;min-width:0}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:auto;padding:28px max(4vw,16px) 60px}h1{font-size:30px;line-height:1.1;margin:0 0 6px;letter-spacing:-.02em}h2{font-size:19px;margin:34px 0 10px}
.sub{color:var(--mute)}.verdict{display:inline-block;padding:4px 10px;border-radius:6px;font-weight:600;margin:12px 0}
.v-improved{background:color-mix(in srgb,var(--up) 18%,transparent);color:var(--up)}.v-regressed{background:color-mix(in srgb,var(--down) 18%,transparent);color:var(--down)}.v-other{background:var(--panel)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(10em,1fr));gap:10px;margin:14px 0}.kpi{background:var(--panel);border:1px solid var(--rule);border-radius:8px;padding:12px}
.kpi b{display:block;font-size:24px;font-variant-numeric:tabular-nums}.kpi span{color:var(--mute);font-size:13px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:7px 9px;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}
th{font-weight:600;color:var(--mute);font-size:13px}td.n{text-align:right;white-space:nowrap}.up{color:var(--up)}.down{color:var(--down)}
details{border:1px solid var(--rule);border-radius:8px;margin:6px 0;background:var(--panel)}summary{cursor:pointer;padding:9px 12px;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.tag{font-size:12px;padding:1px 7px;border-radius:10px;border:1px solid var(--rule);color:var(--mute)}.k-regressed{color:var(--down);font-weight:600}.k-fixed{color:var(--up);font-weight:600}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;padding:0 12px 12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:4px 0;font:12.5px/1.45 ui-monospace,Menlo,monospace;background:var(--bg);border:1px solid var(--rule);border-radius:6px;padding:8px;max-height:320px;overflow:auto}
.bar{height:8px;background:var(--rule);border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;background:var(--acc)}
.cm td{text-align:center}.warn{background:color-mix(in srgb,var(--acc) 14%,transparent);padding:8px 12px;border-radius:6px}
</style></head><body><main>
{% macro pctf(v) %}{{ "%.1f"|format(v*100) }}%{% endmacro %}
{% macro dlt(v, pct=True, invert=False) %}{% set good = (v < 0) if invert else (v > 0) %}<span class="{{ 'up' if good and v != 0 else ('down' if v != 0 else '') }}">{{ '▲' if v > 0 else ('▼' if v < 0 else '·') }} {% if pct %}{{ "%+.1f"|format(v*100) }} pts{% else %}{{ "%+.4g"|format(v) }}{% endif %}</span>{% endmacro %}
{% if cmp %}
<h1>{{ cmp.suite.name }}: {{ cmp.base.label }} → {{ cmp.cand.label }}</h1>
<div class="sub">{{ cmp.base.model }} → {{ cmp.cand.model }} · {{ cmp.score_delta.n }} cases · golden set {{ cmp.suite.fingerprint }}</div>
<div class="verdict {{ 'v-improved' if cmp.verdict=='improved' else ('v-regressed' if cmp.verdict in ('regressed','inconclusive') else 'v-other') }}">Verdict: {{ cmp.verdict }}{% if cmp.gate.failed %} — gate FAILED{% endif %}</div>
{% for w in cmp.warnings %}<p class="warn">{{ w }}</p>{% endfor %}
<div class="kpis">
{% if cmp.headline %}<div class="kpi"><span>{{ cmp.headline.metric }} ({{ cmp.headline.scorer }})</span><b>{{ pctf(cmp.headline.cand) }}</b>{{ dlt(cmp.headline.delta) }} from {{ pctf(cmp.headline.base) }}</div>{% endif %}
<div class="kpi"><span>Case flips</span><b><span class="up">+{{ cmp.flips.fixed }}</span> / <span class="down">−{{ cmp.flips.regressed }}</span></b>McNemar p = {{ "%.3f"|format(cmp.mcnemar_p) }}</div>
<div class="kpi"><span>Case scores up / down</span><b><span class="up">{{ cmp.case_moves.up }}</span> / <span class="down">{{ cmp.case_moves.down }}</span></b>sign test p = {{ "%.3f"|format(cmp.sign_p) }}</div>
<div class="kpi"><span>Mean score Δ (95% CI)</span><b>{{ "%+.3f"|format(cmp.score_delta.mean) }}</b>[{{ "%+.3f"|format(cmp.score_delta.ci95[0]) }}, {{ "%+.3f"|format(cmp.score_delta.ci95[1]) }}]</div>
<div class="kpi"><span>Latency p50</span><b>{{ "%.2f"|format(cmp.ops.latency_p50_s.cand) }} s</b>{{ dlt(cmp.ops.latency_p50_s.delta, False, True) }} s</div>
<div class="kpi"><span>Model cost (run)</span><b>${{ "%.4f"|format(cmp.ops.cost_usd.cand) }}</b>{{ dlt(cmp.ops.cost_usd.delta, False, True) }}</div>
</div>
<h2>Metrics</h2><div class="scroll"><table><tr><th>Scorer</th><th>Metric</th><th class="n">{{ cmp.base.label }}</th><th class="n">{{ cmp.cand.label }}</th><th class="n">Δ</th></tr>
{% for m in cmp.metrics %}<tr><td>{{ m.scorer }}</td><td>{{ m.metric }}{% if m.primary %} <b>(primary)</b>{% endif %}</td><td class="n">{{ "%.3f"|format(m.base) }}</td><td class="n">{{ "%.3f"|format(m.cand) }}</td><td class="n">{{ dlt(m.delta) }}</td></tr>{% endfor %}
</table></div>
<h2>Operations</h2><div class="scroll"><table><tr><th>Measure</th><th class="n">Base</th><th class="n">Candidate</th><th class="n">Change</th></tr>
{% for k, o in cmp.ops.items() %}<tr><td>{{ k }}</td><td class="n">{{ "%.4g"|format(o.base) }}</td><td class="n">{{ "%.4g"|format(o.cand) }}</td><td class="n">{% if o.ratio %}×{{ "%.2f"|format(o.ratio) }}{% else %}—{% endif %}</td></tr>{% endfor %}
</table></div>
<h2>Case-by-case diff <span class="sub">({{ cmp.flips.regressed }} regressed, {{ cmp.flips.fixed }} fixed, {{ cmp.flips.both_fail }} still failing, {{ cmp.flips.both_pass }} unchanged pass)</span></h2>
{% for c in cmp.cases %}<details {% if c.kind in ('regressed','fixed') %}open{% endif %}><summary><b>{{ c.id }}</b><span class="k-{{ c.kind }}">{{ c.kind.replace('_',' ') }}</span><span>{{ "%.2f"|format(c.base_score) }} → {{ "%.2f"|format(c.cand_score) }}</span>{% for t in c.tags %}<span class="tag">{{ t }}</span>{% endfor %}</summary>
<div class="cols"><div><b>Input</b><pre>{{ c.input|tojson(indent=1) }}</pre><b>Expected</b><pre>{{ c.expected|tojson(indent=1) }}</pre></div>
<div><b>{{ cmp.base.label }}</b><pre>{{ c.base_output }}</pre><pre>{{ c.base_scores|tojson(indent=1) }}</pre></div>
<div><b>{{ cmp.cand.label }}</b><pre>{{ c.cand_output }}</pre><pre>{{ c.cand_scores|tojson(indent=1) }}</pre></div></div></details>{% endfor %}
{% else %}
<h1>{{ run.suite.name }} · {{ run.prompt.label }}</h1>
<div class="sub">{{ run.prompt.model }} · {{ run.totals.n }} cases · {{ run.created }}</div>
<div class="kpis">
<div class="kpi"><span>{{ run.headline.metric }}</span><b>{{ pctf(run.headline.value) }}</b></div>
<div class="kpi"><span>Cases passed</span><b>{{ run.totals.passed }}/{{ run.totals.n }}</b>{{ run.totals.errors }} errors{% if run.totals.unscored %}, {{ run.totals.unscored }} unscored (left out of metrics){% endif %}</div>
<div class="kpi"><span>Latency p50 / p95</span><b>{{ "%.2f"|format(run.totals.latency_p50_s) }} s</b>p95 {{ "%.2f"|format(run.totals.latency_p95_s) }} s</div>
<div class="kpi"><span>Cost</span><b>${{ "%.4f"|format(run.totals.cost_usd) }}</b>judge ${{ "%.4f"|format(run.totals.judge_cost_usd) }}</div>
</div>
{% for name, m in run.metrics.items() %}<h2>{{ name }}</h2>
{% if m.per_class %}<div class="scroll"><table><tr><th>Class</th><th class="n">Precision</th><th class="n">Recall</th><th class="n">F1</th><th class="n">Support</th></tr>
{% for l, v in m.per_class.items() %}<tr><td>{{ l }}</td><td class="n">{{ "%.2f"|format(v.precision) }}</td><td class="n">{{ "%.2f"|format(v.recall) }}</td><td class="n">{{ "%.2f"|format(v.f1) }}</td><td class="n">{{ v.support }}</td></tr>{% endfor %}</table></div>
<h2>Confusion matrix <span class="sub">(rows = expected, columns = predicted)</span></h2><div class="scroll"><table class="cm"><tr><th></th>{% for l in m.labels %}<th>{{ l }}</th>{% endfor %}<th>invalid</th></tr>
{% for w in m.labels %}<tr><th>{{ w }}</th>{% for g in m.labels %}<td>{{ m.confusion[w].get(g, 0) or '' }}</td>{% endfor %}<td>{{ m.confusion[w].get('<invalid>', 0) or '' }}</td></tr>{% endfor %}</table></div>{% endif %}
{% if m.per_field %}<div class="scroll"><table><tr><th>Field</th><th>Accuracy</th><th class="n"></th></tr>{% for f, v in m.per_field.items() %}<tr><td>{{ f }}</td><td style="width:60%"><div class="bar"><i style="width:{{ v*100 }}%"></i></div></td><td class="n">{{ pctf(v) }}</td></tr>{% endfor %}</table></div>{% endif %}
{% if m.distribution %}<p>Judge score distribution: {% for k, v in m.distribution.items() %}{{ k }}★ × {{ v }}{% if not loop.last %}, {% endif %}{% endfor %} · mean {{ "%.2f"|format(m.mean_judge_score) }}</p>{% endif %}
{% endfor %}
<h2>Cases</h2>
{% for c in run.cases|sort(attribute='score') %}<details><summary><b>{{ c.id }}</b><span class="{{ 'k-fixed' if c.passed else 'k-regressed' }}">{{ 'pass' if c.passed else 'fail' }}</span><span>{{ "%.2f"|format(c.score) }}</span><span class="sub">{{ "%.2f"|format(c.latency_s) }} s</span></summary>
<div class="cols"><div><b>Input</b><pre>{{ c.input|tojson(indent=1) }}</pre><b>Expected</b><pre>{{ c.expected|tojson(indent=1) }}</pre></div><div><b>Output</b><pre>{{ c.output_text }}</pre>{% if c.error %}<p class="down">{{ c.error }}</p>{% endif %}<pre>{{ c.scores|tojson(indent=1) }}</pre></div></div></details>{% endfor %}
{% endif %}
<p class="sub" style="margin-top:40px">Generated by evalh</p>
</main></body></html>"""

_env = jinja2.Environment(autoescape=True)
_env.policies["json.dumps_kwargs"] = {"sort_keys": False, "ensure_ascii": False, "default": str}


def render(cmp: dict[str, Any] | None = None, run: dict[str, Any] | None = None) -> str:
    if cmp:
        title = f"{cmp['suite']['name']} {cmp['base']['label']} vs {cmp['cand']['label']}"
    elif run:
        title = f"{run['suite']['name']} {run['prompt']['label']}"
    else:
        raise ValueError("report needs a run or a comparison")
    return _env.from_string(TEMPLATE).render(cmp=cmp, run=run, title=title)


def write(path: str | Path, **kw: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render(**kw))
    return p
