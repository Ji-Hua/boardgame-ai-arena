"""Opening the database and bringing it to the current version.

A migration is a file migrations/NNNN_name.sql, applied once and in order; PRAGMA user_version holds the last number.
Never edit a migration that has run on the real database: add the next one.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
import time

from . import rating
from .paths import DATABASE

MIGRATIONS = Path(__file__).parent / 'migrations'


def reader(path=DATABASE):
    """A connection that cannot write. Opening one takes well under a millisecond, so each request opens its own."""
    db = sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=10, check_same_thread=False)
    db.row_factory = sqlite3.Row
    return db


def writer(path=DATABASE):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=60, isolation_level=None, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.executescript('PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA foreign_keys = ON;')
    migrate(db)
    return db


def migrate(db):
    """Apply what is missing, then compute the derived tables again: a new version may define them differently."""
    current = before = db.execute('PRAGMA user_version').fetchone()[0]
    for path in sorted(MIGRATIONS.glob('[0-9]*.sql')):
        number = int(path.name.split('_')[0])
        if number > current:
            # executescript commits first, so the transaction and the version number are part of the script itself.
            db.executescript(f'BEGIN IMMEDIATE;\n{path.read_text()}\nPRAGMA user_version = {number};\nCOMMIT;')
            current = number
    if current != before and db.execute('SELECT 1 FROM games LIMIT 1').fetchone():
        with transaction(db):
            rating.compute(db)


@contextmanager
def transaction(db):
    """Everything inside is written together or not at all; readers keep seeing the previous state until the end."""
    db.execute('BEGIN IMMEDIATE')
    try:
        yield db
    except BaseException:
        db.execute('ROLLBACK')
        raise
    db.execute('COMMIT')


def snapshot(db, folder, keep=7):
    """One consistent copy a day, the last ``keep`` days: questions and conclusions exist nowhere else. -> the new file or None"""
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    target = folder / f'lab-{time.strftime("%Y%m%d")}.sqlite'
    if target.exists():
        return None
    part = target.with_suffix('.part')
    part.unlink(missing_ok=True)
    db.execute('VACUUM INTO ?', (str(part),))
    part.replace(target)
    for old in sorted(folder.glob('lab-????????.sqlite'))[:-keep]:
        old.unlink()
    return target
