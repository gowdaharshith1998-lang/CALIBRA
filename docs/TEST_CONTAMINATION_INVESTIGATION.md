# Test Contamination Investigation (v0.3.0)

**Status:** No order contamination observed in the current sweep.

## Method

`pytest-randomly` is not installed (verified via `pyproject.toml` and
`uv.lock`), so pytest's default declaration order is the only order tests
run in. Without randomisation, there is no source of order randomness for
flaky behaviour to surface from.

Full sweep:

```bash
uv run pytest brain/tests/ --ignore=brain/tests/test_benchmark.py -q
```

Result on v0.3.0 (Phase 5 head):

- **973 passed**
- **0 failed**
- **4 skipped** — the `pytest.importorskip` skips from v0.2.2 phase 3
  (`test_mcp_*`). Same set, same count as v0.2.2.

Compared to v0.2.2 (950 passed / 0 failed / 4 skipped), the +23 is the
v0.3.0 new tests: 7 (`test_skill_invocations`) + 8 (`test_agents_detector`)
+ 6 (`test_model_resources`) + 2 (`test_agentdb_adapter`) = 23.

## What was suspected in v0.2.0

The v0.2.0 ship note flagged "test contamination" as an unresolved item
because earlier suites sometimes saw differing failure counts when run as a
full sweep vs targeted. That symptom does not reproduce against the
v0.3.0 head. Likely cause of the resolution: v0.2.1 and v0.2.2 each fixed
isolated issues (env-var leakage, shared-singleton patterns, frontend
shim cleanups) that were the underlying drivers.

Notable v0.3.0 hygiene improvement from Phase 1:

`test_skill_runtime.py` originally let the runtime fall back to the default
`~/.calibra/calibra.sqlite` recorder during tests, which would write across
test runs and create cross-run state. Phase 1 added an
`isolated_recorder` fixture (`tmp_path`-scoped SQLite per test). This is a
small but real reduction in test side-effects, even though it wasn't
flushing failures.

## What to watch for

If `pytest-randomly` is added in a future release, re-run this audit. The
suite has not been exercised under randomised order; module-level singletons
in:

- `brain/skill_runtime/invocations.py` — `_LOCK` and module-level
  `default_db_path()` consumers
- `brain/models/resources.py` — module-level `_cache` dict (tests use a
  per-test cache argument, but other call sites use the default)
- `brain/local_api/state.py` — `_ollama_has_model` and the runtime
  singletons

…would be the first places to look for order-sensitive failures.

## Action items carried forward

None for v0.3.0. The suite is clean and deterministic at this point.

If `pytest-randomly` adoption is desired for v0.3.1+ to harden against
silent contamination drift, expect a one-day audit pass to land it.
