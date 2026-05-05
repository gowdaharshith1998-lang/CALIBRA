-- Phase 5.12 — episodic memory (SQLite)

PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS episodes (
  episode_id TEXT PRIMARY KEY,
  scope TEXT NOT NULL,
  summary TEXT NOT NULL,
  start_at REAL NOT NULL,
  end_at REAL NOT NULL,
  observation_count INTEGER NOT NULL,
  related_belief_ids TEXT NOT NULL,
  raw_observations TEXT NOT NULL,
  metadata TEXT
);

CREATE INDEX IF NOT EXISTS idx_episodes_scope ON episodes(scope);
CREATE INDEX IF NOT EXISTS idx_episodes_start ON episodes(start_at);
