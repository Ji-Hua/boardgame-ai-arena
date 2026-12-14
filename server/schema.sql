-- One database holds every record; weights, training data and logs stay files that are referenced by path and SHA-256.
CREATE TABLE info (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE experiments (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, question TEXT, conclusion TEXT, started REAL, source TEXT NOT NULL);

-- A run is anything that was started once: training, evaluation, diagnosis, data generation.
CREATE TABLE runs (
  id TEXT PRIMARY KEY, experiment_id TEXT REFERENCES experiments(id), name TEXT NOT NULL, kind TEXT NOT NULL,
  status TEXT NOT NULL, error TEXT, question TEXT, created REAL, started REAL, finished REAL,
  source_commit TEXT, config TEXT, path TEXT, source TEXT NOT NULL);
CREATE INDEX runs_experiment ON runs(experiment_id, created);

CREATE TABLE models (
  sha256 TEXT PRIMARY KEY, name TEXT NOT NULL, run_id TEXT REFERENCES runs(id),
  experiment_id TEXT REFERENCES experiments(id), path TEXT NOT NULL, bytes INTEGER,
  architecture TEXT, parameters INTEGER, input TEXT,
  output TEXT,              -- 'policy_logits', 'q_values' or NULL where the old record does not say
  trained REAL, details TEXT NOT NULL DEFAULT '{}', source TEXT NOT NULL);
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

-- What the import could not bring over one to one, so that counts can be explained.
CREATE TABLE import_notes (kind TEXT NOT NULL, item TEXT NOT NULL, detail TEXT NOT NULL);
