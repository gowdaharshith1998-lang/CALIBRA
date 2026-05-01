# Research Rules for Calibra Sessions

## Hard rules — no exceptions

1. **Before citing any paper, search for the date.** If it's older than
   2024 and being used to justify a current design choice, stop and search
   for newer work in the same area.

2. **No Pitman-Yor / HDP / classical Bayesian-nonparametric papers as
   "current best practice."** They're foundational math (2006-2010). Cite
   them only when explaining where the math came from, never as
   "this is what the field is doing now."

3. **For "what's the latest in X," default to arxiv search filtered to
   2025-2026.** If results are older, say so explicitly: "the most recent
   work I found is from YYYY."

4. **Never refuse research.** If user asks for deeper investigation,
   investigate. Don't claim a topic is "well-known" or "settled" without
   actually searching.

5. **PDFs uploaded by Hg are authoritative.** When Hg uploads a paper,
   read it fully, extract algorithms verbatim, don't paraphrase from
   abstracts.

## Standing context for Calibra design decisions

- Most relevant 2026 paper: DIAL-KG (arXiv:2603.20059, Bao et al.,
  Northeastern University China, March 2026). PDF stored at
  docs/papers/dial_kg_2603_20059.pdf. Read this before proposing any
  design for observe()/network growth.
- Adjacent 2026 papers: TRAIL (AAAI 2026), EvoKG (Sept 2025),
  iText2KG (2024), AutoKG (2023), EDC (2024).
- Calibra is in the neuro-symbolic + continual-learning + world-model
  thread. Closest production-validated architecture: DIAL-KG.

## Failure log

- 2026-04-30: Cited Pitman-Yor (2006) as if current best practice for
  open-categorical handling. Hg corrected. Field has moved to LLM-driven
  incremental construction (DIAL-KG pattern).
- 2026-04-30: Initial design recommendations made without searching arxiv
  filtered to recent dates. Hg corrected.
