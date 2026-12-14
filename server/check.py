"""Compare the new database with the old system: ``python -m server.check``. Exit code 1 if any number differs."""
from __future__ import annotations

from collections import defaultdict
import json
import sqlite3
import sys

from . import legacy, rating
from .paths import DATABASE, IMPORTS, OLD


def main(database=DATABASE):
    db = sqlite3.connect(f'file:{database}?mode=ro', uri=True)
    one = lambda q, *a: db.execute(q, a).fetchone()[0]
    api = lambda name: legacy.load(IMPORTS / 'old-api' / f'{name}.json')
    failed = []

    def compare(what, new, old):
        ok = new == old
        print(f"{'ok  ' if ok else 'DIFF'} {what}: new {new}, old {old}")
        if not ok:
            failed.append(what)

    models = api('models')['models']
    compare('registered models', one("SELECT count(*) FROM models WHERE source = 'old'"), len(models))
    names = {n for n, in db.execute("SELECT n.name FROM model_names n JOIN models m USING (sha256) WHERE m.source = 'old'")}
    compare('model names missing', len({n for m in models for n in m['aliases']} - names), 0)
    compare('jobs', one("SELECT count(*) FROM runs WHERE source = 'job'"), len(api('jobs')['jobs']))
    duplicates = one("SELECT count(*) FROM import_notes WHERE kind = 'run'")
    compare(f'earlier runs (plus {duplicates} that are jobs)', one("SELECT count(*) FROM runs WHERE source IN ('mlflow', 'legacy')") + duplicates, len(api('research-runs')['runs']))
    compare('experiments of the old list', one(f"SELECT count(*) FROM experiments WHERE id IN ({','.join('?' * len(api('experiments')['experiments']))})",
                                              *[e['id'] for e in api('experiments')['experiments']]), len(api('experiments')['experiments']))
    human = sqlite3.connect(f"file:{OLD / 'games/games.sqlite'}?mode=ro", uri=True)
    compare('human games', one('SELECT count(*) FROM human_games'), human.execute('SELECT count(*) FROM games').fetchone()[0])

    # Every evaluation batch against the report the old system wrote for it.
    cells = games = batches = 0
    for folder in sorted((OLD / 'arena').iterdir()):
        if not (folder / 'report.json').exists():
            continue
        report = legacy.load(folder / 'report.json')
        keys = {a['id']: db.execute('SELECT id FROM players WHERE key = ?', (legacy.player_key(legacy.arena_player(a)),)).fetchone()[0]
                for a in legacy.load(folder / 'manifest.json')['roster']['agents']}
        batches += 1
        old_total, new_total = report['ranked_games'] + report['control_games'], one('SELECT count(*) FROM games WHERE evaluation_id = ?', folder.name)
        if old_total != new_total:
            compare(f'games in {folder.name}', new_total, old_total)
        games += new_total
        expected = defaultdict(lambda: [0, 0, 0, 0])  # two names of one batch can be the same player; add them up
        for a, row in report['matrix'].items():
            for b, cell in row.items():
                if cell and cell['games'] and keys[a] != keys[b]:  # 0 games: the pairing was not scheduled
                    for i, k in enumerate(('games', 'wins', 'draws', 'losses')):
                        expected[keys[a], keys[b]][i] += cell[k]
        found = {(a, b): list(v) for a, b, *v in db.execute('SELECT player, opponent, games, wins, draws, losses FROM results WHERE scope = ?', (folder.name,))}
        cells += len(expected)
        wrong = [k for k in set(expected) | set(found) if list(expected[k]) != found.get(k)]
        if wrong:
            compare(f'pairings in {folder.name}', [(k, found.get(k)) for k in wrong[:3]], [(k, expected[k]) for k in wrong[:3]])
    compare('batches with a report', one("SELECT count(*) FROM evaluations WHERE source = 'arena' AND json_extract(conditions, '$.status') != 'no report'"), batches)
    print(f'     {batches} batches, {games} games, {cells} pairings compared with the old reports')

    # The old ladder, refitted from the new database with the old method (its batches only, repeated games included).
    ladder = api('ladder')
    seasons = ladder['seasons']
    pairs = {}
    for a, b, g, w, d in db.execute(f"""SELECT player, opponent, sum(games), sum(wins), sum(draws) FROM results
            WHERE scope IN ({','.join('?' * len(seasons))}) AND player < opponent GROUP BY 1, 2""", seasons):
        pairs[a, b] = (w + d / 2, g)
    anchor = one("SELECT id FROM players WHERE kind = 'minimax' AND depth = 1 AND settings = '{}'")
    elo = rating.fit(pairs, anchor)
    specs = {a['id']: a for s in seasons for a in legacy.load(OLD / 'arena' / s / 'manifest.json')['roster']['agents']}
    largest = 0.0
    for a in ladder['agents']:
        player = one('SELECT id FROM players WHERE key = ?', legacy.player_key(legacy.arena_player(specs[a['id']])))
        largest = max(largest, abs(elo[player][0] - a['elo']), abs(elo[player][1] - a['ci95']))
    compare(f"old ladder refitted, largest difference of {len(ladder['agents'])} ratings below 0.01", largest < 0.01, True)

    repeats, rated = db.execute('SELECT count(repeat_of), count(*) FROM games WHERE opening_id IS NOT NULL').fetchone()
    print(f'     {repeats} of {rated} rated games ({repeats / rated:.0%}) repeat an earlier identical game and now count once')
    for kind, n in db.execute('SELECT kind, count(*) FROM import_notes GROUP BY kind'):
        print(f'     import notes about {kind}: {n}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
