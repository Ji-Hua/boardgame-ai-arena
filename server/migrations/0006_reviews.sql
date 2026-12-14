-- What the judge (server/play/review.py) thought of every position of a game. Computed when a game is opened for the first
-- time; it can always be computed again. game: an id as in the web address, judge: model, simulations and version.
CREATE TABLE reviews (game TEXT NOT NULL, judge TEXT NOT NULL, created REAL NOT NULL, result TEXT NOT NULL, PRIMARY KEY (game, judge)) WITHOUT ROWID;
