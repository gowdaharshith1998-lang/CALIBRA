-- Phase 5.10 — SQLite persistence for Calibra brains (per-scope .db files).

PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS beliefs (
  belief_id TEXT PRIMARY KEY,
  scope TEXT NOT NULL,
  hint TEXT NOT NULL,
  belief_type TEXT NOT NULL,
  payload TEXT NOT NULL,
  confidence REAL NOT NULL,
  reliability REAL NOT NULL,
  n_confirmed INTEGER DEFAULT 0,
  n_contradicted INTEGER DEFAULT 0,
  n_updates INTEGER DEFAULT 0,
  first_observed_at REAL NOT NULL,
  last_observed_at REAL NOT NULL,
  embedding BLOB
);

CREATE INDEX IF NOT EXISTS idx_beliefs_scope ON beliefs(scope);
CREATE INDEX IF NOT EXISTS idx_beliefs_hint ON beliefs(hint);
CREATE INDEX IF NOT EXISTS idx_beliefs_last_observed ON beliefs(last_observed_at);
CREATE INDEX IF NOT EXISTS idx_beliefs_confidence ON beliefs(confidence);

CREATE TABLE IF NOT EXISTS network_meta (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  n_propagations INTEGER NOT NULL DEFAULT 0,
  levels_json TEXT NOT NULL DEFAULT '{}',
  parents_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS edges (
  src TEXT NOT NULL,
  dst TEXT NOT NULL,
  weight REAL NOT NULL,
  PRIMARY KEY (src, dst)
);

CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);
