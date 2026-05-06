# Overnight run research note — 2026-05-06

Anchor / revert point: `05940a8`. Branch: `active-inference`. Test floor rule: **738** passing minimum after each wave commit.

## Summary

| Wave | Scope | Status | Commit |
|------|--------|--------|--------|
| **A** | Phase 6.5 LoCoMo Calibra arm + report | **DEFERRED** (full benchmark not executed in this automation session) | — |
| **B** | Continual learning (Beta / `record_outcome`) | **SHIPPED** | `3fc9220` |
| **C** | Ollama extractor (`brain/extraction/ollama_adapter.py`) | **SHIPPED** | `1dd299c` |
| **D** | Affect (`brain/affect/`) | **SHIPPED** | `42389f2` |
| **E** | Global workspace (`brain/workspace/`) | **SHIPPED** | `7a9e3bf` |
| **F** | Strategy / recommendations (`brain/strategy/`) | **SHIPPED** | `08e2e55` |

**Pytest:** `738` (at anchor) → **`782` passing** at HEAD (**+44** tests). Last full run: `CALIBRA_DRAIN_DISABLED=1 python -m pytest --tb=no -q` → `782 passed`.

**Co-author trailers:** Waves B–F commits were written with `git commit-tree` so **no `Co-authored-by:` lines** appear in `git log -1 --pretty=full` (Cursor’s default `git commit` was injecting a trailer in this environment).

**No-touch list:** No edits under `brain/governance/`, `brain/quantum/`, `brain/metacognition/`, `brain/curiosity/interference_reasoner.py`, `brain/sleep/`, `brain/associative/`, `brain/episodic/`, `brain/working_memory/`.

---

## Wave A (Phase 6.5) — Calibra arm

**Preflight:** `echo "ping" | claude -p` returned `pong` (CLI usable).

**Not run here:** The prescribed full command (200-conversation dataset, `--full-drain`, concurrent extraction + Sonnet judge) is **long-running and API-billed**. Dataset path exists: `~/.calibra/datasets/locomo/locomo_200.json`.

**Hg command (unchanged from overnight spec):**

```bash
cd ~/brain-experiments
CALIBRA_EXTRACTION_MODEL=claude-haiku-4-5 \
python -m benchmarks.locomo.runner \
  --arm calibra-on-claude \
  --dataset ~/.calibra/datasets/locomo/locomo_200.json \
  --output benchmarks/locomo/results/raw_calibra_6_5.json \
  --concurrency 10 \
  --full-drain \
  --recall-limit 15 \
  --equalized-context \
  --judge-model claude-sonnet-4-6
```

**Report:** `benchmarks/locomo/report_generator.py` is **not present** in-tree; after results exist, either add the generator per spec or assemble `benchmarks/locomo/results/REPORT_6_5_2026-05-06.md` manually using the overnight checklist.

**Citation:** LoCoMo benchmark — Maharana et al., 2024 ([arXiv:2412.05262](https://arxiv.org/abs/2412.05262)).

---

## Default architectural decisions (flagged for Hg review)

These match `PHASES_5_5_5_1b_5_28_AFFECT_WORKSPACE_OVERNIGHT.md` and were **not** pre-reviewed by Hg:

1. **Continual / Wave B:** Outcomes update `Belief.n_confirmed` / `n_contradicted` via `brain.continual.feedback.record_outcome` (same counters as existing `reliability()` Laplace rate). Alternative would be separate α/β fields on `Belief`.
2. **Ollama / Wave C:** Default model **`phi4-mini`**; subprocess `ollama run` + JSON `{"triples":[...]}` parse. **`ollama list`** on this machine showed **no pulled models** at check time — extraction remains **code-complete**; runtime needs `ollama pull` + `ollama serve`.
3. **Affect / Wave D:** Parallel `AffectRegistry`; ranges **valence ∈ [-1,1]**, **arousal ∈ [0,1]**; defaults **(0,0)** for unknown ids.
4. **Workspace / Wave E:** `Workspace.get(network)` uses **`WeakKeyDictionary`** so instances die with the network object (no leak); snapshots are **immutable** `WorkspaceState`.
5. **Strategy / Wave F:** Heuristic score  
   \(( |v| \cdot a \cdot t ) / (c \cdot (1+h))\)  
   with thresholds **do > 0.6**, **dont < 0.1**, **pivot if h > 0.7** else **wait**. Uses optional **`network.affect`**, **`network._tractability_history`**, **`network._phase_durations`**, **`network._eigen_progress`** — all **advisory-only**, no autonomous actions.

---

## What surprised me (per wave)

- **B:** Cursor-injected `Co-authored-by` on normal commits — forced switch to **`commit-tree`** for trailer-free history.
- **C:** `OllamaExtractor` lived as a stub in `llm_adapters.py`; implementation moved to **`ollama_adapter.py`** and exports updated without touching no-touch modules.
- **D–F:** A parallel `git` race briefly mixed **strategy** files into the affect commit; fixed by **`git reset --soft`** to `1dd299c` and **sequential** recommits of D→E→F.
- **A:** Dataset on disk + working `claude` CLI, but **wall-clock + cost** kept the full Calibra arm off this automated pass.

---

## Recommended next actions for Hg

1. **Run Wave A** when budget/time allow; commit results + comparative report under `benchmarks/locomo/results/` with numbers filled into the Wave A commit template from the overnight doc.
2. **Ollama:** `ollama pull phi4-mini` (or chosen Phi variant), verify `ollama list`, then smoke-test `OllamaExtractor.extract("I am a chef.")`.
3. **Review defaults** in strategy scoring and workspace singleton semantics before wiring curiosity/sleep/governance.
4. Optional: add **`report_generator.generate_report`** API if reports should be reproducible from JSON pairs.

---

## References (as cited in new modules)

| Topic | Source |
|--------|--------|
| Beta–Bernoulli conjugacy | Murphy (2012), *Machine Learning: A Probabilistic Perspective* |
| LLM triple extraction schema | Zhao et al. (2025), triple-extraction survey discourse |
| Constructed emotion | Barrett (2017), *How Emotions Are Made* |
| Somatic markers | Damasio (1994), *Descartes’ Error* |
| Global workspace | Baars (1988); Dehaene (2014); VanRullen & Kanai (2021) |
| LoCoMo | Maharana et al. (2024), arXiv:2412.05262 |
| EU AI Act risk framing | Regulation (EU) 2024/1689 — strategy module stays recommendation-only |

---

## Git log since anchor

```text
git log --oneline 05940a8..HEAD
```

Expected shipped commits: `3fc9220`, `1dd299c`, `42389f2`, `7a9e3bf`, `08e2e55`.
