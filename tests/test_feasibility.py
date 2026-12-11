"""Feasibility oracle: sound against the validator, labels infeasible tasks, and stays out of the episodes."""
from __future__ import annotations

import asyncio
import copy
from pathlib import Path

from engine.batch_runner import RunConfig, run_benchmark, summarize
from engine.feasibility import check_feasibility
from engine.mcp_proxy import MCPProxy
from engine.perturbations import KINDS, load_dataset, perturb

ROOT = Path(__file__).resolve().parent.parent
DATA = load_dataset(ROOT / "data" / "sample_tasks.json")


def oracle(task: dict) -> dict:
    async def go():
        async with MCPProxy(source="sim", record=False) as p:
            return await check_feasibility(task, p.call)
    return asyncio.run(go())


def test_budget_below_the_cheapest_trip_is_infeasible():
    task = copy.deepcopy(DATA["tasks"][0])
    ok = oracle(task)
    assert ok["feasible"] is True and ok["min_feasible_cost"] <= task["budget"]
    task["budget"] = ok["min_feasible_cost"] - 0.01
    bad = oracle(task)
    assert bad["feasible"] is False and any(r.startswith("over_budget") for r in bad["infeasible_reasons"])
    task["budget"] = ok["min_feasible_cost"]
    assert oracle(task)["feasible"] is True


def test_oracle_never_contradicts_a_passing_plan(tmp_path):
    """Soundness: if any episode passed validation, the oracle must call that task feasible, at or below its cost."""
    cfg = RunConfig(logs_dir=str(tmp_path / "logs"), cache_dir=str(tmp_path / "cache"), run_id="feas",
                    policies=("replan",), commit=False)
    records = asyncio.run(run_benchmark(cfg))
    assert all("feasible" in r for r in records)
    for r in records:
        if r["success"]:
            assert r["feasible"] is True, r["task_id"]
            assert r["min_feasible_cost"] <= r["recomputed_total"] + 0.01
    assert "Success by oracle feasibility" in summarize(records)


def test_oracle_is_a_pure_function_of_the_task():
    task = perturb(DATA["tasks"][1], KINDS[3], 7, DATA["cities"])
    before = copy.deepcopy(task)
    assert oracle(task) == oracle(task)
    assert task == before
