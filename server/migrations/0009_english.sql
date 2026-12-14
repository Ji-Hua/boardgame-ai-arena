-- The website speaks Chinese and English. Texts of people and of the import are kept in both languages; an English column
-- that is NULL shows the Chinese text. cards.comparison stays the key of a comparison; comparison_en is only its name.
ALTER TABLE experiments ADD COLUMN title_en TEXT;
ALTER TABLE experiments ADD COLUMN question_en TEXT;
ALTER TABLE experiments ADD COLUMN conclusion_en TEXT;
ALTER TABLE cards ADD COLUMN title_en TEXT;
ALTER TABLE cards ADD COLUMN note_en TEXT;
ALTER TABLE cards ADD COLUMN mark_en TEXT;
ALTER TABLE cards ADD COLUMN comparison_en TEXT;
ALTER TABLE branches ADD COLUMN conclusion_en TEXT;
