-- What came of one branch of the model tree: a controlled comparison (cards.comparison), or one card that stands alone.
-- Which experiments a branch belongs to is not stored: it follows from the models and runs inside it.
CREATE TABLE branches (
  id TEXT PRIMARY KEY,                      -- the text of cards.comparison, or the id of the single card
  baseline TEXT REFERENCES models(sha256),  -- what it has to beat; NULL: each model the one it came from
  verdict TEXT CHECK (verdict IN ('effective', 'ineffective', 'pending')),  -- NULL: decided by the games
  conclusion TEXT,
  edited INTEGER NOT NULL DEFAULT 0) WITHOUT ROWID;  -- changed by a person: the import leaves it alone
