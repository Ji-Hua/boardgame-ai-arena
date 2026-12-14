"""Build the database from the old system's data: ``python -m server.load``.

The whole database is rebuilt into a temporary file and replaces the previous one only when it is complete, so the
import can be repeated whenever the old system has new results. The old data root is never written.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import glob
import json
import os
from pathlib import Path
import re
import sqlite3
import time

from . import legacy, rating
from .paths import DATABASE, IMPORTS, OLD

ACCEPTANCE = ('gate-v4-d2d3', 'calib-v1')
KINDS = {'train_dqn': 'training', 'train_cnn_experiment': 'training', 'run_arena_matrix': 'evaluation',
         'evaluate_checkpoints': 'evaluation', 'evaluate_policy_heldout': 'evaluation', 'evaluate_search_probe': 'evaluation',
         'diagnose_checkpoint': 'diagnosis', 'diagnose_play': 'diagnosis'}
OLD_STATUS = {'FINISHED': 'succeeded', 'FAILED': 'failed', None: 'unknown'}


class Loader:
    def __init__(self, db, old=OLD, imports=IMPORTS):
        self.db, self.old, self.imports, self.api = db, Path(old), Path(imports), Path(imports) / 'old-api'
        self.players, self.books = {}, {}

    def insert(self, table, **row):
        self.db.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", list(row.values()))

    def note(self, kind, item, detail):
        self.insert('import_notes', kind=kind, item=item, detail=detail)

    def experiment(self, id, title=None, question=None, source='old'):
        if id and not self.db.execute('SELECT 1 FROM experiments WHERE id = ?', (id,)).fetchone():
            self.insert('experiments', id=id, title=title or id, question=question, source=source)
        return id

    # ---- experiments and runs ----------------------------------------------------------------------------------------

    def jobs(self):
        for job in legacy.load(self.api / 'jobs.json')['jobs']:
            spec = job['spec']
            try:
                config = json.loads(spec['config'])
            except ValueError:  # the DQN entry point used YAML
                config = {}
            self.insert('runs', id=job['id'], experiment_id=self.experiment(job['experiment']), name=job['name'],
                        kind=KINDS[job['entrypoint']], status=job['status'], error=job['error'],
                        question=config.get('hypothesis'), created=job['created'], started=job['started'],
                        finished=job['finished'], source_commit=(spec.get('source') or {}).get('commit'),
                        config=spec['config'], path=str(self.old / 'jobs/runs' / job['id']), source='job')

    def old_runs(self):
        """Runs from before the job service: MLflow records and bare training directories."""
        for run in legacy.load(self.api / 'research-runs.json')['runs']:
            path = run['provenance'].get('source_path') or ''
            if '/jobs/runs/' in path:
                self.note('run', run['run_id'], 'the same run as job ' + path.split('/jobs/runs/')[1].split('/')[0])
                continue
            found = re.search(r'/experiments/([^/]+)', path)
            experiment = self.experiment(found[1]) if found else self.experiment('early-dqn', 'Early DQN runs (October 2026)')
            created = legacy.timestamp(run['created_at']) or legacy.timestamp(run['modified_at'])
            self.insert('runs', id=run['run_id'], experiment_id=experiment, name=run.get('run_name') or run['run_id'], kind='training',
                        status=OLD_STATUS[run['status']], created=created, finished=legacy.timestamp(run['modified_at']),
                        config=json.dumps({k: run[k] for k in ('algorithm', 'reward_mode', 'model_arch', 'total_episodes') if run.get(k)}),
                        path=path or None, source=run['source'])

    # ---- models ------------------------------------------------------------------------------------------------------

    def model(self, sha256, names, **row):
        if self.db.execute('SELECT 1 FROM models WHERE sha256 = ?', (sha256,)).fetchone():
            self.note('model', names[0], f'the same file as {sha256[:12]}; kept as a second name')
        else:
            self.insert('models', sha256=sha256, name=names[0], **row)
        self.db.executemany('INSERT OR IGNORE INTO model_names VALUES (?, ?)', [(sha256, n) for n in names])

    def models(self):
        runs = {r for r, in self.db.execute('SELECT id FROM runs')}
        for m in legacy.load(self.api / 'models.json')['models']:
            records = [e['record'] for e in m['evidence']]
            paths = ' '.join(str(r.get(k) or '') for r in records for k in ('training_run', 'source_path'))
            job = next((r['training_job'] for r in records if r.get('training_job')), None) \
                or next(iter(re.findall(r'/jobs/runs/([^/ ]+)', paths)), None)
            run = job or next((r['run_id'] for r in m['run_refs'] if r['run_id'] in runs), None)
            run = run if run in runs else None
            if not run:
                self.note('model', m['sha256'], 'the old records do not name the run that trained it')
            found = re.search(r'/experiments/([^/ ]+)', paths)
            experiment = self.db.execute('SELECT experiment_id FROM runs WHERE id = ?', (run,)).fetchone() if run else None
            experiment = experiment[0] if experiment else (found[1] if found else 'early-dqn')
            meta, path = m['metadata'], Path(m['checkpoints'][0]['path'])
            if m['conflicts']:
                self.note('model', m['sha256'], '; '.join(m['conflicts']))
            self.model(m['sha256'], sorted(m['aliases'], key=lambda n: (len(n), n)), run_id=run, experiment_id=self.experiment(experiment),
                       path=str(path), bytes=path.stat().st_size if path.exists() else None, architecture=m['architecture'],
                       parameters=meta.get('model_config.param_count'), input=meta.get('observation_version'),
                       output=m['output_semantics'], trained=legacy.timestamp(meta.get('created_at')),
                       details=json.dumps(meta, sort_keys=True), source='old')

    def side_models(self):
        """Networks of the capacity study and the big-network experiments."""
        # The final weights come before '-best', so that where both are one file the plain name is the main one.
        weights = sorted(legacy.load(self.imports / 'side-weights.json'), key=lambda w: (w['file'].removesuffix('.pt').removesuffix('-best'), w['file'].endswith('-best.pt')))
        self.experiment(legacy.STUDY, 'Capacity study', 'Does a larger network help without search?', 'side')
        self.experiment(legacy.BIG, 'Big networks', 'How far do larger networks and more search-labelled games lift play without search?', 'side')
        names = dict(legacy.KNOWN)
        for w in weights:
            stem = Path(w['file']).stem
            big = w['file'].startswith('bignet/')
            experiment, base = (legacy.BIG, stem.removesuffix('-best')) if big else (legacy.STUDY, stem)
            run = f'{experiment}/{base}'
            if not self.db.execute('SELECT 1 FROM runs WHERE id = ?', (run,)).fetchone():
                self.insert('runs', id=run, experiment_id=experiment, name=base, kind='training', status='succeeded',
                            finished=w['modified'], config=json.dumps(w['config']) if w['config'] else None, source='side')
            arch = w['arch'] or re.sub('-pool$', '', stem)
            self.model(w['sha256'], [stem if big else 'capacity ' + stem], run_id=run, experiment_id=experiment,
                       path=str(self.imports / w['file']), bytes=w['bytes'], architecture=arch, parameters=w['parameters'],
                       input='dqn_obs_cnn_v2', output='policy_logits', trained=w['modified'],
                       details=json.dumps({k: w[k] for k in ('config', 'epoch') if w[k] is not None}), source='side')
            names[stem if big else 'cap:' + stem] = w['sha256']
        return names

    # ---- players, openings, games ------------------------------------------------------------------------------------

    def player(self, p):
        key = legacy.player_key(p)
        if key not in self.players:
            if p['kind'] == 'model':
                found = self.db.execute('SELECT name FROM models WHERE sha256 = ?', (p['model'],)).fetchone()
                if not found:  # an evaluation of weights that no catalogue lists
                    self.note('model', p['model'], 'played in an evaluation but is in no old catalogue; its file was not found')
                    self.model(p['model'], [p['model'][:8]], path='', source='old')
                    found = (p['model'][:8],)
                how = [f"{p['search'].upper()} {p['simulations']}"] if p['search'] else []
                name = ' · '.join([found[0]] + how)
            else:
                name = {'minimax': f"Minimax D{p['depth']}", 'greedy': 'Greedy', 'random': 'Random'}[p['kind']]
            if p['settings']:
                name += ' (' + ', '.join(k if v is True else f'{k}={str(v)[:8] if not isinstance(v, dict) else v.get("type")}'
                                         for k, v in sorted(p['settings'].items())) + ')'
            row = dict(p, settings=json.dumps(p['settings'], sort_keys=True), deterministic=int(p['deterministic']))
            self.insert('players', key=key, name=name, **row)
            self.players[key] = self.db.execute('SELECT last_insert_rowid()').fetchone()[0]
        return self.players[key]

    def book(self, name, openings):
        """Openings identified by content: the same positions in the same order are one book, whatever the old name."""
        content = tuple(o['state_hash'] for o in openings)
        if content not in self.books:
            purpose = 'acceptance' if name in ACCEPTANCE else 'daily' if name == 'daily-v1' else 'retired'
            self.insert('books', id=name, purpose=purpose, size=len(openings))
            ids = {}
            for o in openings:
                self.insert('openings', book_id=name, number=o['id'], position=o['state_hash'], state=json.dumps(o['state'], sort_keys=True),
                            moves=bytes(map(legacy.action_id, o['actions'])) if o.get('actions') is not None else None, seed=o.get('seed'))
                ids[o['id']] = self.db.execute('SELECT last_insert_rowid()').fetchone()[0]
            self.books[content] = (name, ids)
        return self.books[content]

    def arena(self, workers=3):
        manifests = []
        for folder in sorted((self.old / 'arena').iterdir()):
            if (folder / 'manifest.json').is_file():
                m = legacy.load(folder / 'manifest.json')
                manifests.append((m['roster'].get('gate') or '', folder, m))
        # Named books first, so a book carries its published name rather than that of a batch that reused it.
        for gate, folder, m in sorted(manifests, key=lambda x: (x[0] == '', x[0], x[1].name)):
            book, openings = self.book(gate or folder.name, m['book'])
            report = legacy.load(folder / 'report.json') if (folder / 'report.json').exists() else {}
            run = self.db.execute('SELECT name, experiment_id, finished FROM runs WHERE id = ?', (folder.name,)).fetchone()
            experiment = run[1] if run else folder.name if (self.old / 'experiments' / folder.name).is_dir() else 'early-arena'
            self.insert('evaluations', id=folder.name, run_id=folder.name if run else None,
                        experiment_id=self.experiment(experiment, None if run or experiment != 'early-arena' else 'Early arena matrices'),
                        title=run[0] if run else folder.name, book_id=book,
                        finished=run[2] if run else (folder / 'report.json').stat().st_mtime if report else None,
                        conditions=json.dumps(dict(gate=gate or None, pairs=m['pairs'], max_plies=m.get('max_plies'), versions=m.get('versions'),
                                                   source_commit=m.get('git_head'), status=report.get('status', 'no report'))), source='arena')
            ids = {a['id']: self.player(legacy.arena_player(a)) for a in m['roster']['agents']}
            files = sorted(Path(folder).rglob('*.json.gz'))
            with ProcessPoolExecutor(workers) as pool:
                for games in pool.map(legacy.arena_block, files, chunksize=200):
                    self.games(folder.name, [(ids[a], ids[b], openings[o] if o is not None else None, w, end, moves) for a, b, o, w, end, moves in games])

    def games(self, evaluation, rows):
        self.db.executemany('INSERT INTO games (evaluation_id, p1, p2, opening_id, winner, ending, moves) VALUES (?,?,?,?,?,?,?)',
                            [(evaluation, *r) for r in rows])

    def side_games(self, weights):
        book, openings = self.book('daily-v1', legacy.load(self.imports / 'side-openings.json'))
        opponents = {d: self.player(legacy.player('minimax', dict(depth=d), dict(type='top_k', k=1))) for d in (2, 3)}
        files = [('bignet', self.imports / 'bignet/out/repro.jsonl'), ('bignet', self.imports / 'bignet/out/dev.jsonl')] \
            + [('analysis', Path(p)) for p in sorted(glob.glob(str(self.imports / 'analysis/out/*.jsonl')))]
        skipped = Counter()
        for source, path in files:
            with open(path) as f:
                for line in f:
                    g = json.loads(line)
                    spec = legacy.side_player(g['rule'], weights)
                    if spec is None:
                        skipped[path.name, g['rule']] += 1
                        continue
                    evaluation = f"{source}-{path.stem}/{g['rule']}"
                    if not self.db.execute('SELECT 1 FROM evaluations WHERE id = ?', (evaluation,)).fetchone():
                        self.insert('evaluations', id=evaluation, experiment_id=legacy.BIG if source == 'bignet' else legacy.STUDY,
                                    title=g['rule'], book_id=book, conditions=json.dumps(dict(max_plies=300, file=path.name)), source='side')
                    me, other = self.player(spec), opponents[g['depth']]
                    first, number, winner, ending, moves = legacy.side_game(g)
                    self.games(evaluation, [(*((me, other) if first else (other, me)), openings[number], winner, ending, moves)])
        for (file, rule), n in skipped.items():
            self.note('games', f'{file}: {rule}', f'{n} games of a one-off decision rule were not imported')

    def human_games(self):
        source = sqlite3.connect(f"file:{self.old / 'games/games.sqlite'}?mode=ro", uri=True)
        source.row_factory = sqlite3.Row
        for row in source.execute('SELECT * FROM games'):
            self.insert('human_games', id=row['id'], record=json.dumps({k: row[k] for k in row.keys() if not k.endswith('_hash')}), created=row['created'])
        source.close()


def build(target=DATABASE, old=OLD, imports=IMPORTS, workers=3):
    target = Path(target)
    part = target.with_suffix('.building')
    for leftover in glob.glob(f'{part}*'):
        os.unlink(leftover)
    started = time.time()
    db = sqlite3.connect(part)
    db.executescript('PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF; PRAGMA foreign_keys = ON;' + (Path(__file__).parent / 'schema.sql').read_text())
    loader = Loader(db, old, imports)
    for e in legacy.load(loader.api / 'experiments.json')['experiments']:
        loader.experiment(e['id'])
    loader.jobs()
    loader.old_runs()
    loader.models()
    weights = loader.side_models()
    loader.arena(workers)
    loader.side_games(weights)
    loader.human_games()
    rating.compute(db)
    db.execute('UPDATE experiments SET started = (SELECT min(coalesce(r.created, r.finished)) FROM runs r WHERE r.experiment_id = experiments.id)')
    loader.insert('info', key='built', value=str(time.time()))
    loader.insert('info', key='seconds', value=f'{time.time() - started:.0f}')
    db.commit()
    broken = db.execute('PRAGMA foreign_key_check').fetchall()
    if broken:
        raise RuntimeError(f'dangling references: {broken[:5]}')
    db.execute('ANALYZE')
    db.commit()
    db.close()
    os.replace(part, target)
    return target


if __name__ == '__main__':
    path = build()
    db = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    print(path, f'{path.stat().st_size / 2**20:.0f} MB in', db.execute("SELECT value FROM info WHERE key = 'seconds'").fetchone()[0], 's')
    for table in ('experiments', 'runs', 'models', 'players', 'books', 'openings', 'evaluations', 'games', 'results', 'ratings', 'human_games', 'import_notes'):
        print(f'{table:13}', db.execute(f'SELECT count(*) FROM {table}').fetchone()[0])
