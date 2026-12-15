"""The language of an answer: Chinese, unless the website asks for English with the header X-Lang: en.

Texts written in code say both (say). Texts kept in the database have an English column next to the Chinese one; for an
English answer, localize() puts views in front of those tables that show the English text where there is one. Every query
of that connection then reads English without knowing it.
"""
from __future__ import annotations

from contextvars import ContextVar

LANG: ContextVar[str] = ContextVar('lang', default='zh')
TEXTS = ('experiments', 'cards', 'branches')
KEYS = {'comparison'}  # stays as it is: it groups cards and names branches; comparison_en is only shown


def english():
    return LANG.get() == 'en'


def say(zh, en):
    return en if english() else zh


def localize(db):
    """Makes this connection read the English texts, if the answer is in English. Changes nothing in the database."""
    if english():
        for table in TEXTS:
            columns = [r[1] for r in db.execute(f'PRAGMA main.table_info({table})')]
            shown = [f'coalesce({c}_en, {c}) AS {c}' if f'{c}_en' in columns and c not in KEYS else c for c in columns]
            db.execute(f"CREATE TEMP VIEW IF NOT EXISTS {table} AS SELECT {', '.join(shown)} FROM main.{table}")
    return db


def originals(db, table, fields):
    """{id: {field: Chinese text, field_en: English text}} as stored, whatever the language of the answer: what an edit starts from."""
    names = [n for f in fields for n in (f, f'{f}_en')]
    return {r['id']: {n: r[n] for n in names} for r in db.execute(f"SELECT id, {', '.join(names)} FROM main.{table}")}
