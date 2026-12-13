# Verification report — repo and results

**Date:** 2026-12-13. **Who/what:** offline re-verification of the four reported runs and the
draft (`draft.md`). No model API key was used; everything below reads the already-saved
`logs/eval/*.jsonl` and the code.

## What was run

* `aieval/bin/python -m pytest -q tests/` → **145 passed** in ~37 s (Python 3.14.6, pytest 9.2.0;
  `provider=mock`, `source=sim`, logs in `tmp_path`).
* `aieval/bin/python eval/verify_logs.py` → **all checks pass** (exit 0). It reproduces every
  number below from the logs.

## Log identity (matches the report)

* 5 `run_start` / 4 `run_end`; **810 episode records = 720 reported + 90 excluded DeepSeek pilot**
  (`20261212-151713-c23fe3`).
* The four reported runs are 180 episodes each (60 per policy): gemma4:26b (local), GPT-6.2,
  DeepSeek V4 Pro (no reasoning), Sonnet 5.5.
* Exactly `T003–T012`; dataset `tasks_100`, hash `afa89702dd18`; seed **7**; latency profile
  `a5a280f9061a`; `source=sim` everywhere; **0 provider errors** in all five runs.
* Infeasible variants: `T005-P5`, `T008-P4`, `T010-P3`, `T011-P3`, `T011-P5`, `T012-P4` — the
  oracle's cheapest-trip totals match the audit template to the cent.

## Headline results (feasible-only success %, by model × policy)

| Model | replan | cache | budget_aware |
| :--- | ---: | ---: | ---: |
| gemma4:26b | 59.3% | 70.4% | 81.5% |
| GPT-6.2 | 100% | 100% | 98.1% |
| DeepSeek V4 Pro | 90.7% | 98.1% | 96.3% |
| Sonnet 5.5 | 100% | 100% | 100% |

Mean tokens / cost / latency by policy: `replan` 5,130 / \$0.0149 / 23.1 s; `cache` 1,986 /
\$0.0049 / 9.9 s; `budget_aware` 2,299 / \$0.0061 / 11.6 s. CPU-only share: `replan` 0.0%,
`cache` 67.5%, `budget_aware` 62.5%. Fallback replan: 15 episodes (2 recovered).

## Corrections needed in `draft.md` (applied)

1. **Output tokens** (line 22): "all at … 8,192 output tokens" is wrong for the local model —
   Ollama uses `max_output = 4096` (`engine/llm_clients.py:141`), hosted models 8,192.
2. **Hosted spend** (line 141): "about \$7.70" matches no cutoff. Reported runs = **\$6.23**
   (`cost_usd`) / **\$6.60** uncached; all five runs incl. pilot = **\$7.58** / **\$8.06**.
3. **Pilot call count** (line 141): "47% of its calls" is defensible at the provider-call level
   (56/123 = 46%) but ambiguous; the precise statement is **56 of 123 LLM calls hit the
   8,192-token cap, and 24 of 87 plan attempts failed (22 empty output)**.
4. **Dataset audit** (line 26): update "One human annotator" → two reviewers, and fill the blanks
   (reviewer 1: 10/10 tasks, 6/6 labels confirmed, 5/6 scenarios fully realistic + 1 minor).
5. **Broken reference** (line 147): `audit.md` does not exist → point to `eval/A1.md` /
   `eval/A2.md`.

## Notes / anomalies (no action needed, but be aware)

* **Provenance:** the gemma `run_start` records `logs_dir: logs/final`, but its records live in
  `logs/eval/`. The eval logs are a curated copy, not one live directory — say so if anyone asks
  for reproducibility.
* **Excluded pilot was cut mid-episode:** 811 `episode_start` vs 810 `episode_end` (and 1,960 vs
  1,959 action events), consistent with the "runner fault, since fixed" line. It also contains one
  `success=true` episode with an empty `plan.actions` (`T004-P3`) — a pre-fix artifact, so the
  pilot must stay excluded.
* **One action error in the reported results:** DeepSeek `T008-P0` (`budget_aware`) failed at
  `book_hotel` with a malformed action argument and is correctly recorded as a failure (not a
  provider error). 0 reported successes are missing their bookings; 0 failed episodes committed
  actions (invariant 4 holds).
* **Wording still says "one reviewer":** `eval/A1.md` ("one person") and
  `dataset_audit_template.md` ("single reviewer, no inter-rater agreement") predate the second
  reviewer. Decide whether to update them or add an addendum once `eval/A2.md` is filled.

## Remaining human steps

1. Fill `eval/A2.md` verdicts (browser only, ~40 min) **without** reading `eval/A1.md` first.
2. Then compare A1 vs A2 and record agreement (create `eval/A1_vs_A2.md`). With near-universal
   passes, report raw agreement + the specific disagreements, not Cohen's κ.
3. Finalise the audit sentence in `draft.md` with the second reviewer's numbers.
