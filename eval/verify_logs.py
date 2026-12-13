"""Offline verification of the reported evaluation runs and results.

Reads ``logs/eval/runs.jsonl`` and ``logs/eval/events.jsonl`` (already saved, so this never
contacts a model or a server) and checks the metadata, counts and headline numbers against the
expected values from the report. Prints one ``PASS``/``FAIL`` line per check and exits non-zero
if any check fails.

Usage (from the project root, inside the venv):

    aieval/bin/python eval/verify_logs.py
"""

from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "logs" / "eval" / "runs.jsonl"
EVENTS = ROOT / "logs" / "eval" / "events.jsonl"

REPORTED = {
    "20261211-235306-16fb1e",  # gemma4:26b (local)
    "20261212-143119-29028f",  # GPT-6.2
    "20261212-173343-2439bf",  # DeepSeek V4 Pro (no reasoning)
    "20261212-180431-52cc75",  # Sonnet 5.5
}
PILOT = "20261212-151713-c23fe3"  # excluded DeepSeek pilot (reasoning on)

# feasible-only success rate (%), rounded to 1 decimal, by (model, policy)
EXPECTED_SUCCESS = {
    ("gemma4:26b", "replan"): 59.3,
    ("gemma4:26b", "cache"): 70.4,
    ("gemma4:26b", "budget_aware"): 81.5,
    ("openai/gpt-6.2-sol", "replan"): 100.0,
    ("openai/gpt-6.2-sol", "cache"): 100.0,
    ("openai/gpt-6.2-sol", "budget_aware"): 98.1,
    ("deepseek/deepseek-v4-pro", "replan"): 90.7,
    ("deepseek/deepseek-v4-pro", "cache"): 98.1,
    ("deepseek/deepseek-v4-pro", "budget_aware"): 96.3,
    ("anthropic/claude-sonnet-5.5", "replan"): 100.0,
    ("anthropic/claude-sonnet-5.5", "cache"): 100.0,
    ("anthropic/claude-sonnet-5.5", "budget_aware"): 100.0,
}

INFEASIBLE = {"T005-P5", "T008-P4", "T010-P3", "T011-P3", "T011-P5", "T012-P4"}

failures: list[str] = []


def check(name: str, expected, actual, tol: float | None = None) -> None:
    ok = actual == expected if tol is None else abs(actual - expected) <= tol
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}: expected {expected!r}, got {actual!r}")
    if not ok:
        failures.append(name)


def load(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    runs = load(RUNS)
    events = load(EVENTS)

    rep = [r for r in runs if r["run_id"] in REPORTED]
    pilot = [r for r in runs if r["run_id"] == PILOT]

    print("== runs ==")
    run_ids = {r["run_id"] for r in runs}
    check("5 runs recorded", 5, len(run_ids))
    check("reported run ids", REPORTED, run_ids & REPORTED)
    check("pilot present", True, PILOT in run_ids)
    check("total episode records", 810, len(runs))
    check("reported episodes", 720, len(rep))
    check("pilot episodes", 90, len(pilot))

    per_run = collections.Counter(r["run_id"] for r in rep)
    for rid in REPORTED:
        check(f"{rid} has 180 episodes", 180, per_run[rid])

    starts = [e for e in events if e.get("type") == "run_start"]
    ends = [e for e in events if e.get("type") == "run_end"]
    check("run_start count", 5, len(starts))
    check("run_end count", 4, len(ends))
    check("run_end run ids == reported", REPORTED, {e["run_id"] for e in ends})
    check("all runs seed 7", True, all(e["config"].get("seed") == 7 for e in starts))

    print("== identity ==")
    check("task ids exactly T003-T012", {f"T{i:03d}" for i in range(3, 13)},
          {r["base_id"] for r in rep})
    check("dataset hash", {"afa89702dd18"}, {r["dataset_hash"] for r in rep})
    check("latency profile", {"a5a280f9061a"}, {r["latency_profile_id"] for r in rep})
    check("tool source sim everywhere", {"sim"}, {r["source"] for r in rep})
    check("no provider_error in reported runs", True, all(r.get("provider_error") is None for r in rep))

    print("== feasibility oracle ==")
    infeasible = {r["task_id"] for r in rep if r.get("feasible") is False}
    check("infeasible variants", INFEASIBLE, infeasible)
    check("no success on infeasible", 0, sum(1 for r in rep if r.get("feasible") is False and r["success"]))

    print("== feasible-only success by model x policy ==")
    for (model, policy), expected in EXPECTED_SUCCESS.items():
        xs = [r for r in rep if r["model"] == model and r["policy"] == policy and r["feasible"]]
        actual = round(100 * sum(1 for r in xs if r["success"]) / len(xs), 1) if xs else None
        check(f"{model} / {policy}", expected, actual)

    print("== cost ==")
    check("reported cost_usd", 6.2343, round(sum(r["cost_usd"] or 0 for r in rep), 4), tol=0.0005)
    check("reported cost_uncached_usd", 6.6039, round(sum(r["cost_uncached_usd"] or 0 for r in rep), 4), tol=0.0005)
    check("all-runs cost_usd (incl. pilot)", 7.5830, round(sum(r["cost_usd"] or 0 for r in runs), 4), tol=0.0005)
    check("all-runs uncached (incl. pilot)", 8.0636, round(sum(r["cost_uncached_usd"] or 0 for r in runs), 4), tol=0.0005)

    print("== metrics ==")
    check("token budget never bound", 0, sum(1 for r in rep if r.get("over_token_budget")))
    check("fallback replan episodes", 15, sum(1 for r in rep if "fallback_replan" in (r.get("decision_path") or "")))

    by_policy = {p: [r for r in rep if r["policy"] == p] for p in ("replan", "cache", "budget_aware")}
    cpu = {p: sum(1 for r in xs if r["llm_calls"] == 0) for p, xs in by_policy.items()}
    print("    cpu-only share:", {p: f"{100 * n / len(by_policy[p]):.1f}%" for p, n in cpu.items()})
    for p, xs in by_policy.items():
        print(f"    {p:<12} tokens {statistics.mean(r['total_tokens'] for r in xs):7.0f}  "
              f"cost {statistics.mean(r['cost_usd'] for r in xs):.4f}  "
              f"latency {statistics.mean(r['latency_ms'] for r in xs):7.0f} ms")

    print("== action commit invariant ==")
    check("no failed episode has actions", 0, sum(1 for r in rep if not r["success"] and (r.get("actions") or [])))
    check("every success has 3 actions", 0, sum(1 for r in rep if r["success"] and len(r.get("actions") or []) != 3))
    check("reported action_error count", 1, sum(1 for r in rep if r.get("action_error")))

    print("== excluded pilot ==")
    p_ends = [e for e in events if e.get("type") == "llm_call_end" and e.get("run_id") == PILOT]
    calls = [c for e in p_ends for c in (e.get("calls") or [])]
    check("pilot llm plan attempts", 87, len(p_ends))
    check("pilot provider calls", 123, len(calls))
    check("pilot calls at 8192-token cap", 56, sum(1 for c in calls if c.get("completion_tokens") == 8192))
    check("pilot failed attempts", 24, sum(1 for e in p_ends if not e.get("ok")))
    check("pilot empty-output failures", 22, sum(1 for e in p_ends if (e.get("error") or "") == "could not parse plan: None"))

    print("== output-token configuration (source) ==")
    llm_src = (ROOT / "engine" / "llm_clients.py").read_text(encoding="utf-8")
    check("local Ollama max_output 4096", True, "max_output = 4096" in llm_src)
    check("hosted max_tokens 8192", True, "max_tokens=8192" in llm_src)

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED: {failures}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

