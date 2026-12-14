-- What the games say about a branch and what was decided about it are two different things.
CREATE TABLE findings (
  id TEXT PRIMARY KEY,                      -- the text of cards.comparison, or the id of the single card
  baseline TEXT REFERENCES models(sha256),  -- what it has to beat; NULL: each model the one it came from
  verdict TEXT CHECK (verdict IN ('improved', 'degraded', 'equivalent', 'unclear', 'untested')),  -- said by a report or a person; NULL: decided by the games
  decision TEXT CHECK (decision IN ('adopted', 'stopped', 'open')),  -- said by a person; NULL: follows from what was trained afterwards
  conclusion TEXT,
  edited INTEGER NOT NULL DEFAULT 0) WITHOUT ROWID;  -- changed by a person: the import leaves it alone
INSERT INTO findings SELECT id, baseline, CASE verdict WHEN 'effective' THEN 'improved' WHEN 'ineffective' THEN 'unclear' WHEN 'pending' THEN 'untested' END, NULL, conclusion, edited FROM branches;
DROP TABLE branches;
ALTER TABLE findings RENAME TO branches;
-- games: different ones; played: all that were recorded, with the identical games of deterministic players. wins, draws and losses add up to played.
ALTER TABLE results ADD COLUMN played INTEGER NOT NULL DEFAULT 0;
