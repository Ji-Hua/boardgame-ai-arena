-- Games a person plays on this website against a recorded player. moves: one byte per move, as in games; always from the
-- standard starting position. seat: the person's side. ending NULL: the game is still going.
CREATE TABLE matches (
  id TEXT PRIMARY KEY, opponent INTEGER NOT NULL REFERENCES players(id), seat INTEGER NOT NULL CHECK (seat IN (1, 2)),
  moves BLOB NOT NULL DEFAULT x'', winner INTEGER NOT NULL DEFAULT 0 CHECK (winner IN (0, 1, 2)),
  ending TEXT CHECK (ending IN ('goal', 'resigned', 'ply_limit')),
  takebacks INTEGER NOT NULL DEFAULT 0,
  value REAL,               -- the opponent's own chance to win after its last move, if it computes one
  created REAL NOT NULL, updated REAL NOT NULL);
