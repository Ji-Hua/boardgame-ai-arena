"""The only code that writes records.

Everything that produces results goes through here: the copy from the old system now, the website's own changes, and
later the worker on the Training machine. Adding something that is already there changes nothing, so every caller can
simply repeat itself after an interruption.
"""
from __future__ import annotations

import json

SEARCHES = ('puct', 'gumbel')


def describe_player(kind, model=None, search=None, simulations=None, depth=None, deterministic=True, **settings):
    """A way of choosing moves. Only what changes the moves belongs here; leave out names, paths and devices."""
    if (kind == 'model') != (model is not None) or (search is not None) != (simulations is not None):
        raise ValueError('a model player needs a model, a search needs its number of simulations')
    if search is not None and search not in SEARCHES:
        raise ValueError(f'unknown search {search!r}')
    return dict(kind=kind, model=model, search=search, simulations=simulations, depth=depth, deterministic=bool(deterministic),
                settings={k: v for k, v in settings.items() if v not in (None, False)})


def player_key(p):
    return json.dumps({k: p[k] for k in ('kind', 'model', 'search', 'simulations', 'depth', 'settings')}, sort_keys=True)


class Recorder:
    def __init__(self, db):
        self.db = db
        self._players = {r['key']: r['id'] for r in db.execute('SELECT key, id FROM players')}

    def _insert(self, table, on_conflict='', **row):
        return self.db.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))}) {on_conflict}", list(row.values()))

    def has(self, table, key, value):
        return self.db.execute(f'SELECT 1 FROM {table} WHERE {key} = ?', (value,)).fetchone() is not None

    # ---- experiments and runs ----------------------------------------------------------------------------------------

    def experiment(self, id, title=None, question=None, source='lab'):
        """Never overwrites an existing one: its question and conclusion belong to the person who wrote them."""
        self._insert('experiments', 'ON CONFLICT DO NOTHING', id=id, title=title or id, question=question, source=source)
        return id

    def edit_experiment(self, id, **changes):
        allowed = {'title', 'question', 'conclusion', 'baseline', 'title_en', 'question_en', 'conclusion_en'}
        if set(changes) - allowed:
            raise ValueError(f'cannot change {sorted(set(changes) - allowed)}')
        for column, value in changes.items():
            self.db.execute(f'UPDATE experiments SET {column} = ?, edited = 1 WHERE id = ?', (value, id))

    def describe_experiment(self, id, title, question=None, conclusion=None, english=(None, None, None)):
        """The texts of the import, in Chinese and English. Never changes an experiment that a person has edited."""
        self.db.execute('UPDATE experiments SET title = ?, question = ?, conclusion = ?, title_en = ?, question_en = ?, conclusion_en = ? WHERE id = ? AND NOT edited',
                        (title, question, conclusion, *english, id))

    def run(self, id, **row):
        """Add a run, or bring an existing one up to date (status, times, error)."""
        row.setdefault('source', 'lab')
        updates = ', '.join(f'{k} = excluded.{k}' for k in row)
        self._insert('runs', f'ON CONFLICT (id) DO UPDATE SET {updates}', id=id, **row)
        return id

    def curve(self, run, metric, points, axis, part=''):
        """points: [(x, value)]. New points are added; a point that is already there keeps its value."""
        if not points:
            return
        self._insert('series', 'ON CONFLICT DO NOTHING', run_id=run, part=part, metric=metric, axis=axis)
        series = self.db.execute('SELECT id FROM series WHERE (run_id, part, metric) = (?, ?, ?)', (run, part, metric)).fetchone()[0]
        self.db.executemany('INSERT OR IGNORE INTO points VALUES (?, ?, ?)', [(series, x, v) for x, v in points])

    def checks(self, run, network, checks):
        """What a first training measured while it ran, and its network."""
        self._replace('run_networks', ['run_id'], run_id=run, arch=network['arch'], layers=json.dumps(network['layers']) if network['layers'] else None,
                      parameters=network['parameters'], observation=network['observation'])
        self.db.execute('DELETE FROM checks WHERE run_id = ?', (run,))
        self.db.executemany('INSERT INTO checks VALUES (?, ?, ?, ?, ?, ?, ?)', [(run, *c) for c in checks])

    # ---- where the data came from, how it was trained, how that went --------------------------------------------------

    def _replace(self, table, keys, **row):
        updates = ', '.join(f'{k} = excluded.{k}' for k in row if k not in keys) or f'{keys[0]} = excluded.{keys[0]}'
        self._insert(table, f"ON CONFLICT ({', '.join(keys)}) DO UPDATE SET {updates}", **row)

    def dataset(self, id, recipe, **row):
        row.setdefault('name', id)
        self._replace('datasets', ['id'], id=id, recipe=json.dumps(recipe), **row)
        return id

    def training(self, run, recipe, cost, data):
        """data: {dataset id: weight}, exactly what this run learned from."""
        self._replace('trainings', ['run_id'], run_id=run, recipe=json.dumps(recipe), cost=json.dumps(cost))
        self.db.execute('DELETE FROM run_data WHERE run_id = ?', (run,))
        self.db.executemany('INSERT INTO run_data VALUES (?, ?, ?)', [(run, d, weight) for d, weight in data.items()])

    def test(self, model, dataset, metrics, positions=None):
        """metrics: {name: (value, value of the model it started from or None)}."""
        for metric, (value, before) in metrics.items():
            if value is not None:
                self._replace('tests', ['model', 'dataset', 'metric'], model=model, dataset=dataset, metric=metric, value=value, before=before, positions=positions)

    def progress(self, run, **row):
        self._replace('progress', ['run_id'], run_id=run, **row)

    def timing(self, network, search, simulations, ms, setup):
        self._replace('timings', ['network', 'search', 'simulations'], network=network, search=search or '', simulations=simulations or 0, ms=ms, setup=setup)

    def card(self, id, **row):
        """The text of the import. Never changes a card that a person has edited."""
        if not self.db.execute('SELECT 1 FROM cards WHERE id = ? AND edited', (id,)).fetchone():
            self._replace('cards', ['id'], id=id, **row)

    def edit_card(self, id, **changes):
        allowed = {'title', 'route', 'comparison', 'note', 'mark', 'fate', 'hidden', 'title_en', 'note_en', 'mark_en', 'comparison_en'}
        if set(changes) - allowed:
            raise ValueError(f'cannot change {sorted(set(changes) - allowed)}')
        self._replace('cards', ['id'], id=id, edited=1, **changes)

    def branch(self, id, **row):
        """The text of the import, like card()."""
        if not self.db.execute('SELECT 1 FROM branches WHERE id = ? AND edited', (id,)).fetchone():
            self._replace('branches', ['id'], id=id, **row)

    def edit_branch(self, id, **changes):
        if set(changes) - {'verdict', 'decision', 'conclusion', 'conclusion_en'}:
            raise ValueError(f'cannot change {sorted(changes)}')
        self._replace('branches', ['id'], id=id, edited=1, **changes)

    # ---- models and players ------------------------------------------------------------------------------------------

    def model(self, sha256, names, **row):
        """The file's SHA-256 is the identity; a second name for the same file is only a name.

        A model that was seen in a game before anybody recorded it has no path; it and its players get their names now."""
        row.setdefault('source', 'lab')
        seen = self.db.execute("SELECT name FROM models WHERE sha256 = ? AND path = ''", (sha256,)).fetchone()
        if seen and row.get('path'):
            self.db.execute(f"UPDATE models SET name = ?, {', '.join(f'{k} = ?' for k in row)} WHERE sha256 = ?", [names[0], *row.values(), sha256])
            self.db.execute('UPDATE players SET name = ? || substr(name, ?) WHERE model = ?', (names[0], len(seen['name']) + 1, sha256))
            self.db.execute('DELETE FROM model_names WHERE sha256 = ? AND name = ?', (sha256, seen['name']))
        self._insert('models', 'ON CONFLICT DO NOTHING', sha256=sha256, name=names[0], **row)
        self.db.executemany('INSERT OR IGNORE INTO model_names VALUES (?, ?)', [(sha256, n) for n in names])
        return sha256

    def player(self, p):
        key = player_key(p)
        if key not in self._players:
            row = dict(p, settings=json.dumps(p['settings'], sort_keys=True), deterministic=int(p['deterministic']))
            self._players[key] = self._insert('players', key=key, name=self._player_name(p), **row).lastrowid
        return self._players[key]

    def _player_name(self, p):
        if p['kind'] == 'model':
            name = self.db.execute('SELECT name FROM models WHERE sha256 = ?', (p['model'],)).fetchone()[0]
            if p['search']:
                name += f" · {p['search'].upper()} {p['simulations']}"
        else:
            name = {'minimax': f"Minimax D{p['depth']}", 'greedy': 'Greedy', 'random': 'Random'}[p['kind']]
        extra = [k if v is True else f'{k}={v.get("type") if isinstance(v, dict) else str(v)[:8]}' for k, v in sorted(p['settings'].items())]
        return f"{name} ({', '.join(extra)})" if extra else name

    # ---- evaluations ---------------------------------------------------------------------------------------------------

    def book(self, id, purpose, openings):
        """openings: [dict(number, position, state, moves, seed)] -> {number: opening id}. The same positions in the same
        order are one book, whatever name they come with."""
        content = [o['position'] for o in openings]
        for b in self.db.execute('SELECT id FROM books WHERE size = ?', (len(openings),)).fetchall():
            rows = self.db.execute('SELECT number, id, position FROM openings WHERE book_id = ? ORDER BY id', (b['id'],)).fetchall()
            if [r['position'] for r in rows] == content:
                return b['id'], {r['number']: r['id'] for r in rows}
        self._insert('books', id=id, purpose=purpose, size=len(openings))
        return id, {o['number']: self._insert('openings', book_id=id, number=o['number'], position=o['position'], state=json.dumps(o['state'], sort_keys=True),
                                              moves=o.get('moves'), seed=o.get('seed')).lastrowid for o in openings}

    def evaluation(self, id, **row):
        row.setdefault('source', 'lab')
        updates = ', '.join(f'{k} = excluded.{k}' for k in row)
        self._insert('evaluations', f'ON CONFLICT (id) DO UPDATE SET {updates}', id=id, **row)
        return id

    def games(self, evaluation, rows):
        """rows: [(first player, second player, opening id or None, winner 0/1/2, ending, moves as bytes)]."""
        self.db.executemany('INSERT INTO games (evaluation_id, p1, p2, opening_id, winner, ending, moves) VALUES (?,?,?,?,?,?,?)',
                            [(evaluation, *r) for r in rows])
