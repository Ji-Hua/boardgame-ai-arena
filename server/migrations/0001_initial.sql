-- One database holds every record; weights, training data and logs stay files that are referenced by path and SHA-256.
-- Only server/record.py writes; server/rating.py fills the two derived tables.
-- 'source' says where a row came from: 'lab' is this system, everything else was brought over by server/legacy.

CREATE TABLE experiments (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, question TEXT, conclusion TEXT,
  baseline TEXT REFERENCES models(sha256),   -- what its results are compared with; NULL: each model with its own parent
  source TEXT NOT NULL);

-- A run is anything that was started once: training, evaluation, diagnosis, data generation.
CREATE TABLE runs (
  id TEXT PRIMARY KEY, experiment_id TEXT REFERENCES experiments(id), name TEXT NOT NULL, kind TEXT NOT NULL,
  status TEXT NOT NULL, error TEXT, question TEXT, created REAL, started REAL, finished REAL,
  source_commit TEXT, config TEXT, path TEXT, source TEXT NOT NULL);
CREATE INDEX runs_experiment ON runs(experiment_id, created);

-- Curves. One series is one metric of one run; 'part' separates several fits within a run (for example students).
CREATE TABLE series (
  id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id), part TEXT NOT NULL DEFAULT '', metric TEXT NOT NULL,
  axis TEXT NOT NULL,       -- what x counts: 'epoch', 'episode', 'update', 'step'
  UNIQUE (run_id, part, metric));
CREATE TABLE points (series_id INTEGER NOT NULL REFERENCES series(id), x REAL NOT NULL, value REAL NOT NULL, PRIMARY KEY (series_id, x)) WITHOUT ROWID;

CREATE TABLE models (
  sha256 TEXT PRIMARY KEY, name TEXT NOT NULL, run_id TEXT REFERENCES runs(id),
  experiment_id TEXT REFERENCES experiments(id),
  parent TEXT,              -- SHA-256 of the model it started from; may be a file that was never registered
  path TEXT NOT NULL, bytes INTEGER,
  architecture TEXT, parameters INTEGER, input TEXT,
  output TEXT,              -- 'policy_logits', 'q_values' or NULL where the old record does not say
  trained REAL, details TEXT NOT NULL DEFAULT '{}', source TEXT NOT NULL);
CREATE INDEX models_run ON models(run_id);
CREATE TABLE model_names (sha256 TEXT NOT NULL REFERENCES models(sha256), name TEXT NOT NULL, PRIMARY KEY (sha256, name)) WITHOUT ROWID;

-- A player is a way of choosing moves: a model with or without search, or a fixed opponent. Same behaviour, same row.
CREATE TABLE players (
  id INTEGER PRIMARY KEY, key TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('model', 'minimax', 'greedy', 'random')),
  model TEXT REFERENCES models(sha256),
  search TEXT,              -- NULL: plays the network's best move directly; otherwise 'puct' or 'gumbel'
  simulations INTEGER, depth INTEGER, deterministic INTEGER NOT NULL, settings TEXT NOT NULL);
CREATE INDEX players_model ON players(model);

-- Opening positions. 'acceptance' books are for final checks only; 'daily' books are for choosing between models.
CREATE TABLE books (id TEXT PRIMARY KEY, purpose TEXT NOT NULL CHECK (purpose IN ('daily', 'acceptance', 'retired')), size INTEGER NOT NULL);
CREATE TABLE openings (
  id INTEGER PRIMARY KEY, book_id TEXT NOT NULL REFERENCES books(id), number INTEGER NOT NULL,
  position TEXT NOT NULL,   -- hash of the starting position; equal positions in two books share it
  state TEXT NOT NULL, moves BLOB, seed INTEGER, UNIQUE (book_id, number));

CREATE TABLE evaluations (
  id TEXT PRIMARY KEY, run_id TEXT REFERENCES runs(id), experiment_id TEXT REFERENCES experiments(id),
  title TEXT NOT NULL, book_id TEXT REFERENCES books(id), finished REAL, conditions TEXT NOT NULL DEFAULT '{}', source TEXT NOT NULL);

-- moves: one byte per move, the action id 0-208 of dqn_action_v1 (81 squares, 64 horizontal walls, 64 vertical walls).
CREATE TABLE games (
  id INTEGER PRIMARY KEY, evaluation_id TEXT NOT NULL REFERENCES evaluations(id),
  opening_id INTEGER REFERENCES openings(id),   -- NULL: the standard starting position (control games, never rated)
  p1 INTEGER NOT NULL REFERENCES players(id), p2 INTEGER NOT NULL REFERENCES players(id),
  winner INTEGER NOT NULL CHECK (winner IN (0, 1, 2)), ending TEXT NOT NULL, moves BLOB NOT NULL,
  repeat_of INTEGER REFERENCES games(id));      -- an identical earlier game (deterministic players); counted once
CREATE INDEX games_evaluation ON games(evaluation_id);
CREATE INDEX games_p1 ON games(p1, p2);
CREATE INDEX games_p2 ON games(p2, p1);

-- Derived from games (server/rating.py); both directions are stored. error: half-width of the 95 % interval of rate,
-- computed over openings because the two games of one opening belong together.
CREATE TABLE results (
  player INTEGER NOT NULL REFERENCES players(id), opponent INTEGER NOT NULL REFERENCES players(id),
  scope TEXT NOT NULL,      -- 'all' or one evaluation id
  games INTEGER NOT NULL, openings INTEGER NOT NULL, wins INTEGER NOT NULL, draws INTEGER NOT NULL, losses INTEGER NOT NULL,
  rate REAL NOT NULL, error REAL, PRIMARY KEY (player, opponent, scope)) WITHOUT ROWID;
CREATE TABLE ratings (player INTEGER PRIMARY KEY REFERENCES players(id), elo REAL NOT NULL, error REAL NOT NULL, games INTEGER NOT NULL);

-- Games people played on the website.
CREATE TABLE human_games (id TEXT PRIMARY KEY, record TEXT NOT NULL, created REAL NOT NULL);

-- Copying from the old system (server/legacy): what was read so far, and what could not be brought over one to one.
CREATE TABLE import_state (item TEXT PRIMARY KEY, seen TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE import_notes (kind TEXT NOT NULL, item TEXT NOT NULL, detail TEXT NOT NULL, PRIMARY KEY (kind, item)) WITHOUT ROWID;
