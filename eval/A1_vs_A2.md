# A1 vs A2 — inter-rater comparison

**Date:** 2026-12-13.
**Files:** `eval/A1.md` (reviewer 1) and `eval/A2.md` (reviewer 2).

## Verdict agreement

| Scope | Cells | Agreed | Disagreed |
| :--- | ---: | ---: | ---: |
| 10 tasks × C1–C9 | 90 | 90 | 0 |
| 7 `P3` destinations × C3–C4 | 14 | 14 | 0 |
| 6 infeasible episodes × I1–I2 | 12 | 12 | 0 |
| **Total** | **116** | **116** | **0** |

**Raw agreement: 100% (116/116).** Both reviewers reached the same verdicts:

* 10 of 10 tasks passed every check (0 minor, 0 major);
* 7 of 7 `P3` destinations passed C3 and C4;
* 6 of 6 infeasible labels confirmed on `I2`, and 5 of 6 fully realistic on `I1`, with the same
  single `minor` on `T011-P5` `I1`.

## The one shared finding

`T011-P5` (refundable-only + hotel rating ≥ 4.0): both reviewers mark `I1` as `minor` — the
request itself is realistic, but the "no eligible hotel" outcome is a property of the simulator's
hotel list, not the real market (real booking sites list refundable ≥ 4.0 Madrid hotels). `I2`
is `pass` for both: the label is correct against the simulated data. Recommend reporting results
with and without this episode.

## Where the two sheets differ (notes only, no verdict changed)

A2 recorded more annotations than A1:

* 9 of 10 descriptions omit `max_stops` 1 (A1 did not note this; A2 treated it as a cosmetic
  omission, not a `minor`).
* The Menorca gateway choice (`BCN` for the ferry, with `MAH` as the island's own airport) is
  noted in A2.
* Tight budgets are flagged in A2 for `T008`/`T010`/`T011`/`T012` (17–28% over the cheapest valid
  trip).

These are additional observations, not disagreements; they do not change any verdict.

## Agreement statistic

With near-universal `pass`, Cohen's κ has no variance to estimate and is unstable/undefined, so
**report the raw agreement (116/116) plus the single shared `minor`**, not κ.

## Sentence for the report

> "Two reviewers independently audited the 10 evaluated tasks (`T003–T012`), the 7 destinations
> used by perturbation `P3` and the 6 infeasible variants against the 9-point realism checklist
> (Appendix F). They agreed on all 116 checks: 10 of 10 tasks passed every check, all 7 `P3`
> destinations passed, and 6 of 6 infeasible labels were confirmed (`I2`), with 5 of 6 scenarios
> fully realistic and 1 minor (`T011-P5`). The dataset was not modified."

## Limits

* Covers the evaluated tasks only (not the whole dataset); not every perturbed variant received a
  real-world check.
* `I2` confirms each label against simulated tool data, not real prices; 2027 schedules/prices
  cannot be verified in advance — only route existence.
