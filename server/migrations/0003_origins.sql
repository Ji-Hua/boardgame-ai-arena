-- Where the data of a training came from, how it was trained and how that went. The JSON columns are written by
-- server/record.py in the shapes DataRecipe, TrainingRecipe and TrainingCost of server/shapes.py.

-- A set of positions something was trained on: recorded games, or the games a run played while it was learning.
CREATE TABLE datasets (
  id TEXT PRIMARY KEY, name TEXT NOT NULL,
  run_id TEXT REFERENCES runs(id),          -- the run that played the games
  experiment_id TEXT REFERENCES experiments(id),
  games INTEGER, positions INTEGER, seconds REAL, created REAL,
  recipe TEXT NOT NULL,                     -- who played, against whom, who gave the labels
  path TEXT);
CREATE TABLE run_data (
  run_id TEXT NOT NULL REFERENCES runs(id), dataset_id TEXT NOT NULL REFERENCES datasets(id),
  weight REAL NOT NULL DEFAULT 1, PRIMARY KEY (run_id, dataset_id)) WITHOUT ROWID;

CREATE TABLE trainings (run_id TEXT PRIMARY KEY REFERENCES runs(id), recipe TEXT NOT NULL, cost TEXT NOT NULL) WITHOUT ROWID;

-- How a model does on something that was kept out of its training. before: the model it started from, measured the same way.
-- Metric 'greedy': its win rate against Greedy in an old evaluation of which only the summary is left.
CREATE TABLE tests (
  model TEXT NOT NULL REFERENCES models(sha256), dataset TEXT NOT NULL, metric TEXT NOT NULL,
  value REAL NOT NULL, before REAL, positions INTEGER, PRIMARY KEY (model, dataset, metric)) WITHOUT ROWID;

-- How far a run is; a running one is updated all the time.
CREATE TABLE progress (
  run_id TEXT PRIMARY KEY REFERENCES runs(id), done REAL NOT NULL, total REAL, unit TEXT NOT NULL,
  per_second REAL, updated REAL NOT NULL) WITHOUT ROWID;

-- Time for one move, measured alone on an idle machine; the same for every model with this network
-- (server/networks.py: key). search '' and simulations 0: one pass of the network.
CREATE TABLE timings (
  network TEXT NOT NULL, search TEXT NOT NULL, simulations INTEGER NOT NULL,
  ms REAL NOT NULL, setup TEXT NOT NULL, PRIMARY KEY (network, search, simulations)) WITHOUT ROWID;

-- What people say about one box of the model tree. A model without a row shows up under its own name.
CREATE TABLE cards (
  id TEXT PRIMARY KEY,                      -- a model's SHA-256, or a run's id where the old system kept no model
  title TEXT, route TEXT,                   -- the line of work it belongs to (server/views/tree.py: ROUTES)
  comparison TEXT,                          -- the controlled comparison it was part of: cards with the same text
  note TEXT,                                -- what was done and what came of it
  mark TEXT,                                -- a badge, for example 'former champion'
  fate TEXT CHECK (fate IN ('kept', 'dropped')),  -- NULL: decided by the results
  hidden INTEGER NOT NULL DEFAULT 0) WITHOUT ROWID;
ALTER TABLE models ADD COLUMN card TEXT;    -- the box it is shown in when that is not its own
