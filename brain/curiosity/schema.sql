CREATE TABLE IF NOT EXISTS curiosity_questions (
  question_id TEXT PRIMARY KEY,
  question_text TEXT NOT NULL,
  related_belief_id TEXT NOT NULL,
  expected_information_gain REAL NOT NULL,
  generated_at REAL NOT NULL,
  status TEXT DEFAULT 'pending',
  asked_at REAL,
  answered_at REAL,
  answer TEXT
);
CREATE INDEX IF NOT EXISTS idx_curiosity_status ON curiosity_questions(status);
CREATE INDEX IF NOT EXISTS idx_curiosity_eig ON curiosity_questions(expected_information_gain);
