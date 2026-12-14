-- What the first trainings measured while they ran, and the network each of them trained. Their models were mostly not
-- kept, so these are the only evidence of what they reached.
CREATE TABLE checks (
  run_id TEXT NOT NULL REFERENCES runs(id), episode INTEGER NOT NULL, opponent TEXT NOT NULL,
  games INTEGER NOT NULL, wins INTEGER NOT NULL, draws INTEGER NOT NULL, losses INTEGER NOT NULL,
  PRIMARY KEY (run_id, episode, opponent)) WITHOUT ROWID;
CREATE TABLE run_networks (
  run_id TEXT PRIMARY KEY REFERENCES runs(id),
  arch TEXT NOT NULL,              -- 'mlp' or 'cnn'
  layers TEXT,                     -- JSON: hidden widths of an MLP, or channels of a CNN
  parameters INTEGER,
  observation TEXT) WITHOUT ROWID;
