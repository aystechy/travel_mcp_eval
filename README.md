# Reuse or Replan? (`travel_mcp_eval`)

A research benchmark for MCP travel agents. It asks whether a plan an LLM has already written can be
cached and re-executed on a changed task, cutting LLM cost without losing task success.

An LLM writes a JSON plan (a DAG of MCP tool calls). The plan is stored as a template and re-run on
perturbed tasks without calling the LLM. A deterministic validator decides whether each itinerary passes.

| Policy | Rule |
|---|---|
| `replan` | Call the LLM every episode (baseline) |
| `cache` | Reuse a compatible plan; call the LLM only when there is none; accept a failed reuse |
| `budget_aware` | Reuse, and re-plan after a failure if the remaining token budget allows |

Each task runs unchanged (P0) and with five perturbations (P1-P5: dates, destination, budget,
constraints). The default run is 10 tasks x 6 variants x 3 policies = 180 episodes.

## Quick start

Requires **Python 3.11+**. No API keys are needed to run the offline benchmark.

### 1. Create and activate a virtual environment

Choose any name you like for your virtual environment (the examples below use `myenv`; `travelenv/` and `aieval/` are already ignored in `.gitignore`).

**macOS / Linux:**
```bash
python3 -m venv myenv
source myenv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv myenv
.\myenv\Scripts\Activate.ps1
```
> If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

You only create the environment once. Whenever you open a new terminal, just run the **activate** line.

### 2. Install dependencies

With your virtual environment active, install **one** of the following:

```bash
# Standard setup (recommended for development)
python -m pip install -r requirements.txt

# Or: exact pinned versions used for the saved results
python -m pip install -r requirements.lock
```

### 3. Verify and run offline

Run the offline test suite to confirm everything is set up properly:

```bash
python -m pytest -q tests/
```

Then run a fast smoke test (1 task = 18 episodes) or the full offline baseline (10 tasks = 180 episodes):

```bash
# Quick smoke test
python -m engine.batch_runner --provider mock --source sim --tasks-limit 1 --label "smoke"

# Full default baseline
python -m engine.batch_runner --provider mock --source sim --label "baseline"
```

### 4. Launch the UI

```bash
python -m streamlit run app.py
```

From the UI sidebar, you can also **start, stop, and delete runs** without needing CLI commands.

## Real LLMs

Enter keys and model names in the **Settings** tab, or copy `.env.example` to `.env`, then (with your virtual environment active):

```bash
python -m engine.batch_runner --provider ollama --policies budget_aware,replan --tasks-limit 3
python -m engine.batch_runner --provider anthropic --tasks data/tasks_100.json
python -m engine.batch_runner --provider openrouter --policies replan --tasks-limit 1 --reset-cache
```

| Option | Values |
|---|---|
| `--provider` | `mock` (offline heuristic), `ollama`, `openai`, `anthropic`, `deepseek`, `mistral`, `openrouter` |
| `--model` | Overrides the provider's default model |
| `--source` | `sim` (simulators, default) or `replay` (recorded responses only). `live` and `auto` are disabled |
| `--tasks` | Dataset file; default `data/sample_tasks.json` |
| `--policies`, `--perturbations` | Comma-separated subsets |
| `--pace` | Wait out the modelled tool delays in real time (demos, small runs; needs `sim`) |
| `--tasks-limit` | Run only the first N tasks |
| `--episode-token-budget` | Default 12000; 0 disables |
| `--reset-cache` | Delete this `--run-id`'s plan caches first (required to re-run into a used run id) |

Run `python -m engine.batch_runner --help` for all options.

### OpenRouter

OpenRouter is reached through its OpenAI-compatible API (`https://openrouter.ai/api/v1`). Set
`OPENROUTER_API_KEY` and, optionally, `OPENROUTER_MODEL` in `.env` or the Settings tab. The default is
`google/gemma-4-31b-it:free` (262K context, JSON mode), which has a zero price in
`config/llm_prices.csv` and therefore logs `cost_usd: 0.0`.

Free variants are rate-limited (checked 30 November 2026: 50 requests/day without at least 10 credits,
1,000/day with). One episode can make several calls (an initial plan plus repairs), so a 180-episode run
will not fit in one day. Use `--tasks-limit` for smoke tests, and `--reset-cache` when re-running the same
`--run-id`; otherwise the old plan cache is reloaded and the run is not a fresh measurement:

```bash
python -m engine.batch_runner --provider openrouter --policies replan --tasks-limit 1 \
  --tasks data/sample_tasks.json --reset-cache --label "openrouter smoke"
```

Do not use `openrouter/free`: it auto-routes to different models, so results are not reproducible.

## Datasets

The **Dataset** tab shows `sample_tasks` (10 tasks) and `tasks_100` (100 tasks, 1,800 episodes) as editable
tables. Edits are saved as copies in `data/custom/`; the built-in sets never change. Select **Use for next
run** to run the one shown. Each run logs its dataset name and content hash.

## Tool latency

Simulated tools answer in milliseconds, so real-server delays were measured **once** and frozen in
`config/latency_profile.json`. Runs add this *modelled* tool time to finished episodes without waiting, and
report it separately from measured time. No run contacts a real server. Method and results:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Layout

| Path | Contents |
|---|---|
| `engine/` | Planner, executor and validator, plan cache, MCP client, simulators, perturbations, batch runner |
| `app.py` | Streamlit UI; displays the logs and launches runs |
| `config/servers.json` | MCP server endpoints (used only for calibration) |
| `config/latency_*.json*` | Calibration timings and the frozen latency profile |
| `data/` | `sample_tasks.json` (10 tasks), `tasks_100.json` and its generator, saved copies in `custom/` |
| `docs/ABOUT.md` | Full description of the experiment (the About tab) |
| `docs/ARCHITECTURE.md` | Architecture diagrams, design decisions, calibration and real-server findings |
| `docs/REPRODUCIBILITY.md` | Pinned environment, run identity, plan-cache reset and reporting checklist |
| `requirements.lock` | Exact versions used for the saved results |
| `tests/` | Offline test suite |
| `travelenv/` | Virtual environment (created locally, not committed) |
| `logs/` | Run output: `runs.jsonl` (one record per episode), `events.jsonl` (trace), `simulated_actions.jsonl`. Committed: `logs/` holds development runs, `logs/eval/` the evaluation runs reported in the results |
| `cache/` | Plan caches and recorded tool responses |

Design rules for contributors are in `CLAUDE.md`. Exact reproduction steps are in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Limitations

- **Tool data, prices and budgets are synthetic.** Results do not show how agents cope with real prices,
  availability or server failures.
- **Real MCP servers are not used in runs.** Checked on 25 November 2026: Kiwi, trivago, Ferryhopper and Mapbox
  responded; Peek searches failed; no weather server was configured. Their formats need adapters, their data
  changes between runs, and rights to store results are unclear or restricted.
- **Tool latency is modelled,** covers normal delays only, and is assumed for experiences and weather.
- Flight and ferry times are not validated, so same-day connections may be unrealistic.
- The `mock` planner is not an LLM: its token counts are estimates and its latency is near zero.
- Costs are estimates from `config/llm_prices.csv` (sources and dates in the file); recheck before reporting cost.
- **OpenRouter free models are rate-limited.** Daily request caps make a full 180-episode run impractical on the
  free tier; use small runs and report the model, date and provider limits with the results.
- Bookings, calendar events and emails are simulated; nothing is booked or sent.
- One seed per run, and the default set has only 10 tasks; use `tasks_100` and several seeds before drawing conclusions.
