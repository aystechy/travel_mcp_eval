# Reproducing a run

This page records what a result depends on and how to repeat it. The experiment itself is described in
[ABOUT.md](ABOUT.md); architecture and calibration are in [ARCHITECTURE.md](ARCHITECTURE.md).

## 1. Pinned environment

The virtual environment is `aieval` (git-ignored). `requirements.txt` gives version ranges;
`requirements.lock` pins the exact versions used for the saved results (Python 3.14.6 at the time of writing).

```bash
python3 -m venv aieval && source aieval/bin/activate        # Windows: .\<venvname>\Scripts\Activate.ps1
python -m pip install -r requirements.lock
python -m pytest -q tests/                                  # must pass before a run is reported
```

If `psutil` is missing on POSIX, run control refuses to write a PID file instead of trusting an
unverifiable process identity. That is deliberate: install the pinned dependencies rather than bypass it.

## 2. What a run records

Every run appends a `run_start` event to `logs/events.jsonl` with:

| Field | Meaning |
|---|---|
| `run_id` | `YYYYMMDD-HHMMSS-xxxxxx`; also names the plan-cache files |
| `config` | the full `RunConfig`, including provider, model, source, seed, policies, perturbations, budgets, `reset_logs`, `reset_cache` |
| `dataset`, `dataset_hash` | dataset name and SHA-256 content hash |
| `model` | the model actually used (including the provider prefix, e.g. `google/gemma-4-31b-it:free`) |
| `latency_profile_id` | frozen latency profile, if one was used |
| `price`, `prices_hash` | the `config/llm_prices.csv` row and the file's hash |

Each episode record in `logs/runs.jsonl` repeats provider, model, dataset hash and source. Report those,
not just the provider name.

Paths in `config` (`tasks_path`, `logs_dir`, `cache_dir`, `replay_dir`, `config_path`, `latency_profile`)
are logged relative to the project root when they lie inside it, so committed logs carry no
machine-specific prefix; the app resolves them against the project root.

**One-off edit to committed logs (2026-12-12).** Runs logged before this rule recorded those paths as
absolute Windows paths. Before the logs were first committed, the `run_start` lines of the 16 runs then
in `logs/` and `logs/eval/` were rewritten once to the relative form. Only those three-to-six path values
changed; run IDs, episode records, traces and bookings were not touched. This is the only edit made to
the logs apart from user-confirmed run deletion.

## 3. Plan-cache identity and `--reset-cache`

Plan caches are files named `cache/plan_cache_<run_id>_<policy>.json`. Reusing a `--run-id` therefore
reloads its old plans, which is useful for resuming but wrong when you intend a fresh measurement.
`--reset-cache` deletes that run id's cache files before the first episode:

```bash
python -m engine.batch_runner --provider mock --run-id 20261130-120000-abc123 --reset-cache
```

The About tab includes `--reset-cache` in the reproduce command when the logged run used it. Without an
explicit `--run-id`, each invocation gets a new id and a new cache; the flag is still safe.

## 4. Provider and cost notes

- **OpenRouter** is OpenAI-compatible (`https://openrouter.ai/api/v1`). The default model is
  `google/gemma-4-31b-it:free`; `OPENROUTER_API_KEY` is required and `OPENROUTER_MODEL` is optional.
- The `:free` rows in `config/llm_prices.csv` have zero input/output prices, so `cost_usd` is `0.0`.
  A paid model that is not listed has `cost_usd: null`, never a guess.
- Free-tier quotas are external to the benchmark: as checked on 30 November 2026, 50 requests/day without
  at least 10 credits (1,000/day with). A 180-episode run does not fit in one day. Use `--tasks-limit 1`
  with `--policies replan` for a smoke test, and record the date and quota with any free-model result.
- Do not use `openrouter/free` for results: it auto-routes between models, so the model is not fixed.

## 5. Minimum reproduction steps

```bash
# Offline reference run (no keys)
python -m engine.batch_runner --provider mock --source sim --label "baseline"

# One real-provider smoke episode (one plan, no repairs expected)
python -m engine.batch_runner --provider openrouter --policies replan \
  --tasks-limit 1 --reset-cache --label "openrouter smoke"

# Full dataset with a local model
python -m engine.batch_runner --provider ollama --tasks data/tasks_100.json
```

Check the smoke run before spending quota:

```bash
python - <<'PY'
import json
for line in open("logs/runs.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r["run_id"] == "<your-run-id>":
        print(r["provider"], r["model"], r["success"], r["cost_usd"], r["provider_error"])
PY
```

A healthy free-model smoke run shows `provider=openrouter`, the chosen `:free` model, `cost_usd=0.0`, and
`provider_error=None`.

## 6. Reporting checklist

Include with every result:

1. `run_id`, provider and model.
2. Dataset name and `dataset_hash`; `tasks` / `tasks-limit` and perturbations.
3. Seed and `latency_profile_id`.
4. Number of episodes excluded for provider errors.
5. Price row and `prices_hash` (or "free tier, zero price").
6. `requirements.lock` commit or hash, and the date of the provider's rate-limit terms.
