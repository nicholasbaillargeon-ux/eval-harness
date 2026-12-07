# evalh — an evaluation harness for prompts and models

Change a prompt, run one command, and learn whether accuracy went up or down, by how much,
whether the change is bigger than run-to-run noise, and what it cost in latency and dollars.

```
evalh ab golden/ticket_routing.yaml prompts/routing/v2.yaml prompts/routing/v3.yaml --html reports/ab.html
```

Exit code 0 = no significant regression, 1 = the gate failed, 2 = bad input. Drop it into CI as is.

**Showcase site:** http://192.168.1.149:8120 (on my home network only; it won't open from
elsewhere). It's the backtest results, scorers, case-by-case diffs and reports in one page.
Build it yourself with `scripts/build_site.py` and serve it with `deploy/run.sh`.

## Pieces

| Piece | File | What it does |
|---|---|---|
| Golden sets | `golden/*.yaml`, `*.jsonl` | Cases with known-correct answers, tags, scorer config. Inline YAML or a JSONL file of cases. Fingerprinted so a silently edited set is flagged. |
| Prompt versions | `prompts/<task>/vN.yaml` | Model, params, system/user Jinja templates, output type (text/json). |
| Providers | `evalh/providers.py` | Any OpenAI-compatible endpoint (LiteLLM here). Retries, disk cache, latency, tokens, cost from the gateway's `x-litellm-response-cost` header. |
| Scorers | `evalh/scorers.py` | `exact_match`, `field_accuracy` (number/date/fuzzy/code/set normalisers), `classification` (P/R/F1, macro, confusion matrix), `llm_judge` (rubric + required points, 1–5). |
| Runner | `evalh/runner.py` | Concurrent run, per-case records, p50/p95 latency, cost, tokens → `runs/*.json`. |
| Compare | `evalh/compare.py` | Metric deltas, per-case flips, exact sign test (McNemar for pass/fail) for the verdict, paired bootstrap 95% CI for the size, unscored-case handling, gate. |
| Report | `evalh/report.py` | Self-contained HTML: verdict, metrics, ops, case-by-case diff. |

## Commands

```
evalh validate golden/*.yaml                          # lint golden sets
evalh run golden/invoice_extraction.yaml prompts/extraction/v2.yaml --html r.html
evalh ab SUITE BASE.yaml CAND.yaml [--max-drop 0.02] [--model M] [--base-model M] [--no-cache]
evalh compare runs/A.json runs/B.json [--json]
evalh history ticket_routing
```

Config: `EVALH_BASE_URL` and `EVALH_API_KEY` (or a `.env` in the working directory).

## Verdict logic

`improved` / `regressed` only when an exact two-sided sign test on per-case score changes (cases that
went up vs. down; McNemar's exact test when scores are pass/fail) gives p < 0.05. Otherwise
`better/worse (not significant)`. The paired bootstrap 95% CI is reported to size the change, not to
decide it: with every changed case moving one way it excludes zero on as few as 4 of 20 cases. The
gate fails on `regressed` or `inconclusive`, or on any headline drop larger than `--max-drop` when set.

A case the provider or the judge failed on (outage, rate limit, OpenRouter's credit-reservation 402,
a reasoning judge that spent its whole token budget) is **unscored**: counted in `errors` and
`unscored`, left out of the metrics and out of the comparison, never scored as a fail. The judge
retries twice, doubling `max_tokens` when reasoning ran out. If more than 10% of shared cases are
unscored in either run the verdict is `inconclusive` and the gate fails closed.

## Tests and backtests

```
.venv/bin/pytest -q              # 63 offline unit + CLI tests (fake provider, no network)
.venv/bin/python scripts/backtest.py
```

The backtest checks that each suite's own answers score 100% (oracle), replays the prompt history, swaps
models, re-samples identical configs to measure the noise floor and check false positives, runs a
planted regression through the real CLI, and calibrates the LLM judge on known-good, partial and
known-bad answers. Results land in `backtest/summary.json` and `backtest/reports/`.

## Serve the showcase site

```
.venv/bin/python scripts/build_site.py   # writes site/dist from backtest/
deploy/run.sh                            # nginx container on port 8120 (PORT=... to change)
```

The container serves `site/dist` read-only, so a rebuild shows up without redeploying. It runs as
your uid so it can read files saved with a restrictive umask.
