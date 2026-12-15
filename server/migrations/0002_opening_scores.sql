-- Derived from games (server/rating.py): the mean score of a player against a fixed opponent (Minimax depth 2 and 3) on
-- each opening position, every distinct game once. Comparing two players opening by opening reads only this.
CREATE TABLE opening_scores (
  player INTEGER NOT NULL REFERENCES players(id), opponent INTEGER NOT NULL REFERENCES players(id),
  position INTEGER NOT NULL,   -- the first opening with this position
  score REAL NOT NULL, PRIMARY KEY (opponent, player, position)) WITHOUT ROWID;
