-- What a person has written stays; everything else follows the texts of the import.
ALTER TABLE cards ADD COLUMN edited INTEGER NOT NULL DEFAULT 0;
ALTER TABLE experiments ADD COLUMN edited INTEGER NOT NULL DEFAULT 0;
