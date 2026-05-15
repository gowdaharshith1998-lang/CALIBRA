# AgentDB Integration Design (deferred to v0.3.1)

**Status:** Design pass only. The runtime ships an empty adapter
(`brain/graph_memory/agentdb_adapter.py`) so the integration surface is
locked in. Full integration is v0.3.1.

## What AgentDB provides that brain/graph_memory doesn't

`brain/graph_memory` is a SQLite-backed knowledge graph: beliefs, edges,
edge dynamics, and traversal. It owns:

- Authoritative structural relationships (subject → predicate → object)
- Edge-weight dynamics tied to consolidation and decay
- Quantum-traversal (`quantum_traversal.py`) over the structural graph

What it does NOT do efficiently today:

1. **Approximate nearest-neighbour search over belief embeddings.** SQLite
   forces full table scans for cosine similarity, and the in-memory NumPy
   helpers in `brain/extraction/` only work at the conversation scale, not
   long-term memory scale.
2. **HNSW or RaBitQ-style indexed embedding retrieval.** Memory bridge and
   recall paths currently linear-scan.
3. **Per-namespace vector stores** for skill / agent / fact subspaces.

AgentDB (npm package, exposed via the agentic-flow MCP server) offers an
HNSW-indexed embedding store with hybrid metadata filtering, persistent
across sessions.

## Where it slots in

**Secondary index, not replacement.** SQLite graph stays authoritative for
structure (edges, dynamics, consolidation). AgentDB becomes a parallel
embedding index that:

- Mirrors each belief node's text and embedding
- Serves semantic similarity queries to the recall path
- Returns `belief_id` + score; downstream code hydrates the full node from
  SQLite by id

The adapter sits in `brain/graph_memory/agentdb_adapter.py`. The shell
ships in v0.3.0 with `is_available() -> False` so call sites can be wired
defensively now and the real client lands in v0.3.1.

Touch points (v0.3.1):

- `brain/graph_memory/graph.py::Graph.insert_node` → also call
  `adapter.index_belief(...)` when adapter is available.
- `brain/curiosity/` recall path → optional `adapter.search_similar` instead
  of linear cosine.
- `brain/extraction/base.py` → mirror new extractions into adapter on
  consolidation tick.

The eval-gate and calibration math (`brain/eval_gate/`,
`brain/core/calibration.py`, `brain/core/conformal.py`) stay untouched —
they don't depend on retrieval mechanism, only on quality of retrieved
context.

## Open design questions for Hg

1. **Process model.** AgentDB runs as a Node process. Do we:
   - (a) Spawn it as a child of the runtime
   - (b) Require it as an external service users start
   - (c) Embed the SQLite-backed standalone build into the Calibra desktop
     bundle?

2. **Dimensionality.** Existing embeddings in `brain/learning/` are mixed
   (Sentence-Transformers 384d for some paths, BGE 768d for others). Pick
   one for the AgentDB index or maintain two? Single dim is simpler.

3. **Replication semantics.** When SQLite graph diverges from AgentDB
   (e.g. node deleted before adapter ack), what's the reconciliation rule?
   Proposal: SQLite is source of truth; adapter is eventually consistent;
   periodic reconcile job in `brain/consolidation/` walks the graph and
   reissues `index_belief` for any node younger than the adapter's
   oldest-indexed timestamp.

4. **Fallback path.** If AgentDB is unreachable mid-query, fall back to the
   existing linear search? Proposal: yes, with a single warning log per
   process startup.

5. **Embedding cost.** Indexing every belief means an embedder call per
   write. Today's writes use lazy embedding. Do we eagerly embed on
   `index_belief` or batch?

## Estimated v0.3.1 scope

| Subtask | Estimate |
|---|---|
| Choose process model (Hg decision) | 0.5 day |
| Adapter implementation against agentic-flow MCP | 1 day |
| Wire `Graph.insert_node` → `adapter.index_belief` | 0.5 day |
| Wire recall path → `adapter.search_similar` | 0.5 day |
| Reconciliation job | 1 day |
| Tests (8-12 tests) | 1 day |
| Frontend signal — show "AgentDB indexed: N beliefs" on a status page | 0.5 day |
| **Total** | **5 days** |

Out of scope for v0.3.1: replacing SQLite anywhere. Out of scope: adding
AgentDB as a hard dependency. Adapter probes for it and degrades to None if
absent.
