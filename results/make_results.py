"""Generate the paper's Results tables and figures from the saved evaluation logs.

Offline by design: reads ``logs/eval/runs.jsonl`` and ``logs/eval/events.jsonl`` only.
No LLM calls, no network, no API key, no Streamlit. Outputs CSV / Markdown / LaTeX tables
and PNG (300 dpi) + PDF figures into ``results/``.

Usage:

    aieval/bin/python results/make_results.py
"""

from __future__ import annotations

import collections
import csv
import json
import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "logs" / "eval" / "runs.jsonl"
EVENTS = ROOT / "logs" / "eval" / "events.jsonl"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

REPORTED = {
    "20261211-235306-16fb1e",  # gemma4:26b (local)
    "20261212-143119-29028f",  # GPT-6.2
    "20261212-173343-2439bf",  # DeepSeek V4 Pro (no reasoning)
    "20261212-180431-52cc75",  # Sonnet 5.5
}
MODEL_ORDER = ["gemma4:26b", "openai/gpt-6.2-sol", "deepseek/deepseek-v4-pro",
               "anthropic/claude-sonnet-5.5"]
MODEL_LABEL = {
    "gemma4:26b": "gemma4:26b (local)",
    "openai/gpt-6.2-sol": "GPT-6.2",
    "deepseek/deepseek-v4-pro": "DeepSeek V4 Pro",
    "anthropic/claude-sonnet-5.5": "Sonnet 5.5",
}
MODEL_MARK = {"gemma4:26b": "o", "openai/gpt-6.2-sol": "s",
              "deepseek/deepseek-v4-pro": "^", "anthropic/claude-sonnet-5.5": "D"}
POLICIES = ["replan", "cache", "budget_aware"]
POLICY_COLOR = {"replan": "#2a78d6", "cache": "#eb6834", "budget_aware": "#1baf7a"}
STATUS_COLOR = {"hit": "#2a78d6", "stale": "#eb6834", "miss": "#1baf7a"}
PERT_ORDER = ["P0", "P1", "P2", "P3", "P4", "P5"]
PERT_USE = ["P1", "P2", "P3", "P4", "P5"]  # perturbations (P0 = cache warm-up)
HOSTED = [m for m in MODEL_ORDER if m != "gemma4:26b"]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "font.family": "serif"})


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def cluster_delta(A, B, key: str, iters: int = 5000, seed: int = 7) -> tuple[float, float, float]:
    """Cluster-bootstrap 95% CI of the mean difference (B - A) over base tasks."""
    random.seed(seed)
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in A:
        by[r["base_id"]]["a"].append(r[key] if isinstance(r[key], (int, float)) else float(r[key]))
    for r in B:
        by[r["base_id"]]["b"].append(r[key] if isinstance(r[key], (int, float)) else float(r[key]))
    tasks = [t for t in by if by[t]["a"] and by[t]["b"]]

    def diff(ts):
        va = [v for t in ts for v in by[t]["a"]]
        vb = [v for t in ts for v in by[t]["b"]]
        return 100 * (sum(vb) / len(vb) - sum(va) / len(va))

    point = diff(tasks)
    vals = sorted(diff([random.choice(tasks) for _ in tasks]) for _ in range(iters))
    return point, vals[int(0.025 * iters)], vals[int(0.975 * iters)]


def cluster_ratio(by, pol: str, iters: int = 5000, seed: int = 7) -> tuple[float, float, float]:
    """Cluster-bootstrap 95% CI of % reduction in a metric vs replan (pooled over tasks)."""
    random.seed(seed)
    tasks = [t for t in by if by[t].get("replan") and by[t].get(pol)]

    def ratio(ts):
        a = [v for t in ts for v in by[t]["replan"]]
        b = [v for t in ts for v in by[t][pol]]
        return 100 * (1 - (sum(b) / len(b)) / (sum(a) / len(a)))

    point = ratio(tasks)
    vals = sorted(ratio([random.choice(tasks) for _ in tasks]) for _ in range(iters))
    return point, vals[int(0.025 * iters)], vals[int(0.975 * iters)]


def load_records():
    return [json.loads(line) for line in RUNS.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_events():
    return [json.loads(line) for line in EVENTS.read_text(encoding="utf-8").splitlines() if line.strip()]


def table1_success(rep):
    """Feasible-only success by model x policy, with Wilson CI and McNemar p vs replan."""
    rows = []
    for m in MODEL_ORDER:
        base = {r["task_id"]: r for r in rep if r["model"] == m and r["policy"] == "replan" and r["feasible"]}
        for pol in POLICIES:
            xs = [r for r in rep if r["model"] == m and r["policy"] == pol and r["feasible"]]
            n = len(xs)
            k = sum(1 for r in xs if r["success"])
            lo, hi = wilson(k, n)
            p = None
            if pol != "replan":
                b = c = 0
                for tid, ra in base.items():
                    rb = next((r for r in rep if r["model"] == m and r["policy"] == pol and r["task_id"] == tid), None)
                    if rb is None:
                        continue
                    if ra["success"] and not rb["success"]:
                        b += 1
                    elif not ra["success"] and rb["success"]:
                        c += 1
                p = mcnemar_exact(b, c)
            rows.append({"model": m, "policy": pol, "n": n, "k": k,
                         "pct": 100 * k / n, "ci_lo": lo, "ci_hi": hi, "mcnemar_p": p})
    return rows


def table2_cost(rep):
    """Policy-level mean tokens / cost / latency / cpu-only share (pooled across models)."""
    rows = []
    for pol in POLICIES:
        xs = [r for r in rep if r["policy"] == pol]
        hosted = [r for r in xs if r["model"] in HOSTED]
        rows.append({
            "policy": pol, "episodes": len(xs),
            "tokens": sum(r["total_tokens"] for r in xs) / len(xs),
            "cost_hosted": sum(r["cost_usd"] or 0 for r in hosted) / len(hosted),
            "latency_s": sum(r["latency_ms"] for r in xs) / len(xs) / 1000,
            "cpu_pct": 100 * sum(1 for r in xs if r["llm_calls"] == 0) / len(xs),
        })
    return rows


def table3_reuse(rep):
    """Reuse outcomes by perturbation (cache + budget_aware, feasible only) vs replan success."""
    rows = []
    for p in PERT_USE:
        cb = [r for r in rep if r["policy"] in ("cache", "budget_aware") and r["feasible"] and r["perturbation"] == p]
        st = collections.Counter(r["cache_status"] for r in cb)
        hits = [r for r in cb if r["cache_status"] == "hit"]
        reuse_ok = sum(1 for r in hits if r["reuse_ok"])
        repl = [r for r in rep if r["policy"] == "replan" and r["feasible"] and r["perturbation"] == p]
        rows.append({
            "perturbation": p, "n": len(cb),
            "hit": st["hit"], "reuse_ok": reuse_ok, "stale": st["stale"], "miss": st["miss"],
            "cache_success": 100 * sum(1 for r in cb if r["success"]) / len(cb),
            "replan_success": 100 * sum(1 for r in repl if r["success"]) / len(repl) if repl else float("nan"),
        })
    return rows


def stale_reasons(rep):
    c = collections.Counter()
    for r in rep:
        if r["policy"] in ("cache", "budget_aware") and r["cache_status"] == "stale":
            for x in (r.get("cache_reasons") or ["(none)"]):
                c[x] += 1
    return c


def table4_failures(rep):
    """Failure taxonomy for feasible episodes, and infeasible reasons."""
    fails = [r for r in rep if r["feasible"] and not r["success"]]
    by_model = collections.Counter(r["model"] for r in fails)
    vio = collections.Counter()
    for r in fails:
        for v in (r.get("violations") or []):
            vio[v.split(":")[0][:40]] += 1
    infeasible = collections.Counter()
    for r in rep:
        if not r["feasible"]:
            for v in (r.get("infeasible_reasons") or []):
                infeasible[v.split(":")[0][:40]] += 1
    fallback = [r for r in rep if "fallback_replan" in (r.get("decision_path") or "")]
    return {"fails": len(fails), "by_model": by_model, "violations": vio,
            "infeasible_reasons": infeasible, "fallback": len(fallback),
            "fallback_ok": sum(1 for r in fallback if r["success"])}


def mean_success(rep, model, pol, pert):
    xs = [r for r in rep if r["model"] == model and r["policy"] == pol
          and r["feasible"] and r["perturbation"] == pert]
    return (100 * sum(1 for r in xs if r["success"]) / len(xs)) if xs else float("nan")


def draw_fig1(rep):
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.6), dpi=300, sharey=True)
    width = 0.27
    x = np.arange(len(PERT_ORDER))
    for ax, m in zip(axes.flat, MODEL_ORDER):
        for i, pol in enumerate(POLICIES):
            vals = [mean_success(rep, m, pol, p) for p in PERT_ORDER]
            ax.bar(x + (i - 1) * width, vals, width, color=POLICY_COLOR[pol],
                   label=pol if m == MODEL_ORDER[0] else None)
        ax.set_xticks(x)
        ax.set_xticklabels(PERT_ORDER)
        ax.set_ylim(0, 105)
        ax.set_ylabel("feasible success (%)")
        ax.set_title(MODEL_LABEL[m], fontsize=8)
        ax.grid(axis="y", color="#e4e3de", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.legend(POLICIES, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "fig1_success_by_perturbation.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig1_success_by_perturbation.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_fig2(rep):
    fig, ax = plt.subplots(figsize=(3.25, 2.5), dpi=300)
    short = {"openai/gpt-6.2-sol": "GPT", "deepseek/deepseek-v4-pro": "DS", "anthropic/claude-sonnet-5.5": "SN"}
    for pol in POLICIES:
        for m in HOSTED:
            rr = [r for r in rep if r["model"] == m and r["policy"] == pol and r["feasible"]]
            cx = sum(r["cost_usd"] or 0 for r in rr) / len(rr)
            cy = 100 * sum(1 for r in rr if r["success"]) / len(rr)
            ax.scatter([cx], [cy], s=55, color=POLICY_COLOR[pol], edgecolors="white",
                       linewidths=1.2, label=pol if m == HOSTED[0] else None, zorder=3)
            ax.annotate(short[m], (cx, cy), xytext=(5, 3), textcoords="offset points", fontsize=6.5)
    ax.set_xlabel("mean cost per episode (USD, hosted)")
    ax.set_ylabel("feasible success (%)")
    ax.set_ylim(80, 105)
    ax.grid(color="#e4e3de", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_cost_vs_success.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig2_cost_vs_success.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.25, 2.5), dpi=300)
    for pol in POLICIES:
        xs, ys = [], []
        for m in MODEL_ORDER:
            rr = [r for r in rep if r["model"] == m and r["policy"] == pol and r["feasible"]]
            xs.append(sum(r["total_tokens"] for r in rr) / len(rr))
            ys.append(100 * sum(1 for r in rr if r["success"]) / len(rr))
        ax.scatter(xs, ys, s=55, color=POLICY_COLOR[pol], edgecolors="white",
                   linewidths=1.2, label=pol, zorder=3)
    ax.set_xlabel("mean tokens per episode")
    ax.set_ylabel("feasible success (%)")
    ax.set_ylim(50, 105)
    ax.grid(color="#e4e3de", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "fig2b_tokens_vs_success.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig2b_tokens_vs_success.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_fig3(rep):
    fig, ax = plt.subplots(figsize=(3.25, 2.3), dpi=300)
    order = ["hit", "stale", "miss"]
    x = np.arange(len(PERT_USE))
    bottom = np.zeros(len(PERT_USE))
    for s in order:
        vals = []
        for p in PERT_USE:
            cb = [r for r in rep if r["policy"] in ("cache", "budget_aware")
                  and r["feasible"] and r["perturbation"] == p]
            vals.append(sum(1 for r in cb if r["cache_status"] == s))
        ax.bar(x, vals, 0.6, bottom=bottom, color=STATUS_COLOR[s], label=s)
        bottom = bottom + np.array(vals)
    ax.set_xticks(x)
    ax.set_xticklabels(PERT_USE)
    ax.set_ylabel("episodes (cache + budget-aware)")
    ax.grid(axis="y", color="#e4e3de", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper center")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_cache_outcomes.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig3_cache_outcomes.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_csv(name, headers, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for r in rows:
            w.writerow([r[h] if isinstance(r, dict) else v for h, v in zip(headers, r)])


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(":---" if i == 0 else "---:" for i in range(len(headers))) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def tex_esc(s):
    return (str(s).replace("\\", "\\textbackslash{}").replace("&", "\\&")
            .replace("%", "\\%").replace("_", "\\_").replace("#", "\\#"))


def tex_table(headers, rows, caption, label):
    col = "l" + "r" * (len(headers) - 1)
    out = ["\\begin{table}[t]", "  \\centering", "  \\caption{%s\\label{%s}}" % (tex_esc(caption), label),
           "  \\small", "  \\begin{tabular}{%s}" % col, "    \\toprule",
           "    " + " & ".join("\\textbf{%s}" % tex_esc(h) for h in headers) + " \\\\",
           "    \\midrule"]
    for r in rows:
        out.append("    " + " & ".join(tex_esc(x) for x in r) + " \\\\")
    out += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}"]
    return "\n".join(out)


def html_table(headers, rows):
    parts = ["<table>", "<tr>" + "".join("<th>%s</th>" % x for x in headers) + "</tr>"]
    for r in rows:
        parts.append("<tr>" + "".join("<td>%s</td>" % x for x in r) + "</tr>")
    parts.append("</table>")
    return "\n".join(parts)


def main():
    runs = load_records()
    rep = [r for r in runs if r["run_id"] in REPORTED]

    t1 = table1_success(rep)
    t2 = table2_cost(rep)
    t3 = table3_reuse(rep)
    sr = stale_reasons(rep)
    t4 = table4_failures(rep)

    draw_fig1(rep)
    draw_fig2(rep)
    draw_fig3(rep)

    def cell(m, pol):
        d = next(x for x in t1 if x["model"] == m and x["policy"] == pol)
        return f"{d['pct']:.1f} ({d['ci_lo']:.0f}–{d['ci_hi']:.0f})"

    rows1 = [[MODEL_LABEL[m]] + [cell(m, p) for p in POLICIES] for m in MODEL_ORDER]
    headers1 = ["Model", "replan", "cache", "budget_aware"]

    headers2 = ["Policy", "Episodes", "Tokens", "Cost (USD, hosted)", "Latency (s)", "CPU-only (%)"]
    rows2 = [[r["policy"], r["episodes"], f"{r['tokens']:.0f}", f"{r['cost_hosted']:.4f}",
              f"{r['latency_s']:.1f}", f"{r['cpu_pct']:.1f}"] for r in t2]

    headers3 = ["Pert.", "n", "hit", "reuse ok", "stale", "miss", "cache succ (%)", "replan succ (%)"]
    rows3 = [[r["perturbation"], r["n"], r["hit"], r["reuse_ok"], r["stale"], r["miss"],
              f"{r['cache_success']:.0f}", f"{r['replan_success']:.0f}"] for r in t3]

    headers4 = ["Violation", "Feasible failures"]
    rows4 = [[k, v] for k, v in t4["violations"].most_common()]

    write_csv("table1_success.csv",
              ["model", "policy", "n", "success", "pct", "ci_lo", "ci_hi", "mcnemar_p"],
              [{"model": r["model"], "policy": r["policy"], "n": r["n"], "success": r["k"],
                "pct": round(r["pct"], 1), "ci_lo": round(r["ci_lo"], 1), "ci_hi": round(r["ci_hi"], 1),
                "mcnemar_p": ("" if r["mcnemar_p"] is None else round(r["mcnemar_p"], 4))} for r in t1])
    write_csv("table2_cost.csv", ["policy", "episodes", "tokens", "cost_hosted_usd", "latency_s", "cpu_pct"],
              [{"policy": r["policy"], "episodes": r["episodes"], "tokens": round(r["tokens"], 1),
                "cost_hosted_usd": round(r["cost_hosted"], 5), "latency_s": round(r["latency_s"], 2),
                "cpu_pct": round(r["cpu_pct"], 1)} for r in t2])
    write_csv("table3_reuse.csv",
              ["perturbation", "n", "hit", "reuse_ok", "stale", "miss", "cache_success_pct", "replan_success_pct"],
              [{"perturbation": r["perturbation"], "n": r["n"], "hit": r["hit"], "reuse_ok": r["reuse_ok"],
                "stale": r["stale"], "miss": r["miss"], "cache_success_pct": round(r["cache_success"], 1),
                "replan_success_pct": round(r["replan_success"], 1)} for r in t3])
    write_csv("table4_failures.csv", ["type", "count"], [[k, v] for k, v in t4["violations"].most_common()])
    write_csv("table4_by_model.csv", ["model", "feasible_failures"],
              [[m, t4["by_model"].get(m, 0)] for m in MODEL_ORDER])
    write_csv("table4_infeasible.csv", ["reason", "count"],
              [[k, v] for k, v in t4["infeasible_reasons"].most_common()])

    (OUT / "table1_success.md").write_text(md_table(headers1, rows1) + "\n", encoding="utf-8")
    (OUT / "table2_cost.md").write_text(md_table(headers2, rows2) + "\n", encoding="utf-8")
    (OUT / "table3_reuse.md").write_text(md_table(headers3, rows3) + "\n", encoding="utf-8")
    (OUT / "table4_failures.md").write_text(md_table(headers4, rows4) + "\n", encoding="utf-8")

    (OUT / "table1_success.tex").write_text(
        tex_table(headers1, rows1, "Feasible-only success rate (%) by model and policy (95% Wilson CI).", "tab:success") + "\n", encoding="utf-8")
    (OUT / "table2_cost.tex").write_text(
        tex_table(headers2, rows2, "Mean tokens, cost, wall-clock and CPU-only share per policy.", "tab:cost") + "\n", encoding="utf-8")
    (OUT / "table3_reuse.tex").write_text(
        tex_table(headers3, rows3, "Reuse outcomes by perturbation versus replan.", "tab:reuse") + "\n", encoding="utf-8")
    (OUT / "table4_failures.tex").write_text(
        tex_table(headers4, rows4, "Failure taxonomy for feasible episodes.", "tab:failure") + "\n", encoding="utf-8")

    cap1 = "Table 1. Feasible-only success rate (%) by model and policy, with 95% Wilson confidence intervals in parentheses (n = 54 feasible variants per cell)."
    cap2 = "Table 2. Mean tokens, cost, wall-clock and CPU-only share per policy across 240 episodes (four models pooled). Cost is per episode over the three hosted models; the local model has $0 API cost."
    cap3 = "Table 3. Reuse outcomes for the cache and budget-aware policies on feasible variants, by perturbation, compared with replan."
    cap4 = "Table 4. Failure taxonomy for the 57 feasible failures (of 648) by violation type."
    html = ["<html><head><meta charset='utf-8'><style>",
            "body{font-family:'Times New Roman',serif;font-size:9pt}",
            "table{border-collapse:collapse;margin:6px 0}",
            "th,td{border-top:1px solid #000;border-bottom:1px solid #000;padding:2px 8px;font-size:8.5pt}",
            "th{font-weight:bold}",
            ".cap{font-size:8pt;margin:3px 0 14px;color:#222}",
            "img{max-width:100%}",
            "h2{font-size:11pt;margin:18px 0 4px}",
            "</style></head><body>",
            "<h2>Results tables</h2>",
            html_table(headers1, rows1), "<div class='cap'>" + cap1 + "</div>",
            html_table(headers2, rows2), "<div class='cap'>" + cap2 + "</div>",
            html_table(headers3, rows3), "<div class='cap'>" + cap3 + "</div>",
            html_table(headers4, rows4), "<div class='cap'>" + cap4 + "</div>",
            "<h2>Figures</h2>",
            "<div class='cap'>Figure 1. Feasible-only success by perturbation and policy, per model.</div>",
            "<img src='fig1_success_by_perturbation.png'>",
            "<div class='cap'>Figure 2. Mean cost vs feasible success (hosted models only).</div>",
            "<img src='fig2_cost_vs_success.png'>",
            "<div class='cap'>Figure 2b (optional). Mean tokens vs feasible success (all four models).</div>",
            "<img src='fig2b_tokens_vs_success.png'>",
            "<div class='cap'>Figure 3. Cache lookup outcomes by perturbation.</div>",
            "<img src='fig3_cache_outcomes.png'>",
            "</body></html>"]
    (OUT / "results_for_word.html").write_text("\n".join(html), encoding="utf-8")

    print("=== TABLE 1 (feasible-only success, Wilson CI) ===")
    for r in rows1:
        print("  " + " | ".join(r))
    print("=== McNemar p vs replan ===")
    for m in MODEL_ORDER:
        ps = [x["mcnemar_p"] for x in t1 if x["model"] == m and x["policy"] != "replan"]
        print(f"  {MODEL_LABEL[m]:<20} cache p={ps[0]:.3f}  budget_aware p={ps[1]:.3f}")
    print("=== all-episode success (%) ===")
    for m in MODEL_ORDER:
        row = []
        for pol in POLICIES:
            xs = [r for r in rep if r["model"] == m and r["policy"] == pol]
            row.append(f"{100*sum(1 for r in xs if r['success'])/len(xs):.1f}")
        print(f"  {MODEL_LABEL[m]:<20} " + "  ".join(row))
    print("=== TABLE 2 (policy means) ===")
    for r in t2:
        print(f"  {r['policy']:<12} tokens={r['tokens']:.0f}  cost_hosted=${r['cost_hosted']:.4f}  lat={r['latency_s']:.1f}s  cpu={r['cpu_pct']:.1f}%")
    print("=== cluster-bootstrap success delta (pp) vs replan ===")
    for m in MODEL_ORDER:
        A = [r for r in rep if r["model"] == m and r["policy"] == "replan" and r["feasible"]]
        for pol in ("cache", "budget_aware"):
            B = [r for r in rep if r["model"] == m and r["policy"] == pol and r["feasible"]]
            p, lo, hi = cluster_delta(A, B, "success")
            print(f"  {MODEL_LABEL[m]:<20} {pol:<12} {p:+.1f} pp  CI [{lo:+.1f}, {hi:+.1f}]")
    print("=== token reduction vs replan (hosted, cluster CI) ===")
    for m in HOSTED:
        by = collections.defaultdict(dict)
        for r in rep:
            if r["model"] == m:
                by[r["base_id"]].setdefault(r["policy"], []).append(r["total_tokens"])
        for pol in ("cache", "budget_aware"):
            p, lo, hi = cluster_ratio(by, pol)
            print(f"  {MODEL_LABEL[m]:<20} {pol:<12} {p:5.1f}%  CI [{lo:4.1f}, {hi:5.1f}]")
    print("=== fallback ===")
    print(f"  {t4['fallback_ok']}/{t4['fallback']} recovered = {100*t4['fallback_ok']/t4['fallback']:.1f}%")
    print("=== failures ===")
    print(f"  feasible failures {t4['fails']}/648; by model {dict(t4['by_model'])}")
    print(f"  infeasible reasons {dict(t4['infeasible_reasons'])}")
    print("=== stale reasons (top) ===")
    for k, v in sr.most_common(8):
        print(f"  {v:3d}  {k}")
    print("=== per-model latency (s) ===")
    for m in MODEL_ORDER:
        xs = [r for r in rep if r["model"] == m]
        print(f"  {MODEL_LABEL[m]:<20} {sum(r['latency_ms'] for r in xs)/len(xs)/1000:.1f}")
    print("=== infeasible episodes: tokens / cost / bookings by policy ===")
    for pol in POLICIES:
        xs = [r for r in rep if not r["feasible"] and r["policy"] == pol]
        hosted = [r for r in xs if r["model"] in HOSTED]
        print(f"  {pol:<12} n={len(xs)} tokens={sum(r['total_tokens'] for r in xs)/len(xs):.0f}  "
              f"hosted_cost=${sum(r['cost_usd'] or 0 for r in hosted)/len(hosted):.4f}  bookings={sum(1 for r in xs if r.get('actions'))}")
    print("done.")


if __name__ == "__main__":
    main()





