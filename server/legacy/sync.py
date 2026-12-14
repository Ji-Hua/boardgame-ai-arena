"""Bring everything new in the old system into the database: ``python -m server.legacy.sync``.

Repeatable at any time: finished batches, models and curves that are already there are skipped, and questions or
conclusions written in the new system are never touched. The old data root is only read.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import sqlite3
import time
import urllib.request

from .. import db as database, rating
from ..paths import DATABASE, IMPORTS, OLD
from ..record import Recorder
from . import read

OLD_API = 'http://192.168.68.102:8790/api/v1'
ACCEPTANCE = ('gate-v4-d2d3', 'calib-v1')
KINDS = {'train_dqn': 'training', 'train_cnn_experiment': 'training', 'run_arena_matrix': 'evaluation',
         'evaluate_checkpoints': 'evaluation', 'evaluate_policy_heldout': 'evaluation', 'evaluate_search_probe': 'evaluation',
         'diagnose_checkpoint': 'diagnosis', 'diagnose_play': 'diagnosis'}
OLD_STATUS = {'FINISHED': 'succeeded', 'FAILED': 'failed', None: 'unknown'}
ACTIVE = ('queued', 'preparing', 'running')


class Sync:
    def __init__(self, db, old=OLD, imports=IMPORTS):
        self.db, self.old, self.imports, self.api = db, Path(old), Path(imports), Path(imports) / 'old-api'
        self.record = Recorder(db)

    def note(self, kind, item, detail):
        self.db.execute('INSERT OR REPLACE INTO import_notes VALUES (?, ?, ?)', (kind, item, detail))

    def unchanged(self, item, seen):
        """True if this item was read before in exactly this state; otherwise remember the new state."""
        row = self.db.execute('SELECT seen FROM import_state WHERE item = ?', (item,)).fetchone()
        if row and row[0] == str(seen):
            return True
        self.db.execute('INSERT OR REPLACE INTO import_state VALUES (?, ?)', (item, str(seen)))
        return False

    def path(self, text):
        """An old path as it is reachable here: the research API saw the early runs under another mount."""
        return self.old / 'legacy-artifacts/training-artifacts' / text.removeprefix('/data/training_artifacts/') \
            if text.startswith('/data/training_artifacts/') else Path(text)

    def curves(self, run, folder):
        files = [p for base in (folder, folder / 'experiment') if base.is_dir() for p in base.iterdir() if p.suffix in ('.json', '.jsonl')]
        if files and not self.unchanged(f'curves {run}', max(p.stat().st_mtime_ns for p in files)):
            for part, axis, metrics in read.run_curves(folder):
                for metric, points in metrics.items():
                    self.record.curve(run, metric, points, axis, part)

    # ---- experiments, runs, models -------------------------------------------------------------------------------------

    def jobs(self):
        for job in read.load(self.api / 'jobs.json')['jobs']:
            spec = job['spec']
            try:
                config = json.loads(spec['config'])
            except ValueError:  # the DQN entry point used YAML
                config = {}
            folder = self.old / 'jobs/runs' / job['id']
            self.record.run(job['id'], experiment_id=self.record.experiment(job['experiment'], source='job'), name=job['name'],
                            kind=KINDS.get(job['entrypoint'], job['entrypoint']), status=job['status'], error=read.failure(job, folder),
                            question=config.get('hypothesis'), created=job['created'], started=job['started'], finished=job['finished'],
                            source_commit=(spec.get('source') or {}).get('commit'), config=spec['config'], path=str(folder), source='job')
            self.curves(job['id'], folder)

    def early_runs(self):
        """Runs from before the job service: MLflow records and bare training directories. This list no longer grows."""
        for run in read.load(self.api / 'research-runs.json')['runs']:
            path = run['provenance'].get('source_path') or ''
            if '/jobs/runs/' in path:
                self.note('run', run['run_id'], 'the same run as job ' + path.split('/jobs/runs/')[1].split('/')[0])
                continue
            found = re.search(r'/experiments/([^/]+)', path)
            experiment = self.record.experiment(found[1], source='early') if found else \
                self.record.experiment('early-dqn', 'Early DQN runs', source='early')
            created = read.timestamp(run['created_at']) or read.timestamp(run['modified_at'])
            self.record.run(run['run_id'], experiment_id=experiment, name=run.get('run_name') or run['run_id'], kind='training',
                            status=OLD_STATUS[run['status']], created=created, finished=read.timestamp(run['modified_at']),
                            config=json.dumps({k: run[k] for k in ('algorithm', 'reward_mode', 'model_arch', 'total_episodes') if run.get(k)}),
                            path=path or None, source='early')
            if path:
                self.curves(run['run_id'], self.path(path))

    def model_records(self):
        """Old catalogue entries by SHA-256: the merged list the old API gave once, then whatever jobs registered since."""
        models = {}
        for m in read.load(self.api / 'models.json')['models']:
            models[m['sha256']] = dict(names=m['aliases'], records=[e['record'] for e in m['evidence']], runs=[r['run_id'] for r in m['run_refs']],
                                       metadata=m['metadata'], output=m['output_semantics'], path=m['checkpoints'][0]['path'],
                                       architecture=m['architecture'], conflicts=m['conflicts'])
        for m in read.load(self.old / 'catalog-jobs.json')['models']:
            if m['sha256'] not in models:
                meta = m.get('metadata') or {}
                flat = {k: v for k, v in meta.items() if k != 'model_config'} | {f'model_config.{k}': v for k, v in (meta.get('model_config') or {}).items()}
                models[m['sha256']] = dict(names=[m['id']], records=[m], runs=[], metadata=flat, output=m.get('output_semantics'),
                                           path=m['checkpoint'], architecture=flat.get('model_config.model_arch'), conflicts=[])
        return models

    def models(self):
        for sha, m in self.model_records().items():
            if self.record.has('models', 'sha256', sha):
                continue
            paths = ' '.join(str(r.get(k) or '') for r in m['records'] for k in ('training_run', 'source_path'))
            jobs = [r['training_job'] for r in m['records'] if r.get('training_job')] + re.findall(r'/jobs/runs/([^/ ]+)', paths)
            run = next((r for r in jobs + m['runs'] if self.record.has('runs', 'id', r)), None)
            if not run:
                self.note('model', sha, 'the old records do not name the run that trained it')
            if m['conflicts']:
                self.note('model', sha, '; '.join(m['conflicts']))
            found = re.search(r'/experiments/([^/ ]+)', paths)
            row = self.db.execute('SELECT experiment_id, config FROM runs WHERE id = ?', (run,)).fetchone()
            experiment = row['experiment_id'] if row else self.record.experiment(found[1], source='early') if found else 'early-dqn'
            try:
                config = json.loads(row['config']) if row else {}
            except (TypeError, ValueError):
                config = {}
            meta, path = m['metadata'], Path(m['path'])
            folder = self.path(paths.split()[0]) if paths.split() else None  # newer jobs name the parent only in the file they wrote at the start
            started = [read.load(f) for base in ((folder, folder / 'experiment') if folder else ()) if (f := base / 'initialization.json').is_file()]
            parent = read.parent_of(meta, config, *started)
            self.record.model(sha, sorted(m['names'], key=lambda n: (len(n), n)), run_id=run, experiment_id=experiment,
                              parent=parent if parent != sha else None, path=str(path), bytes=path.stat().st_size if path.exists() else None,
                              architecture=m['architecture'], parameters=meta.get('model_config.param_count'), input=meta.get('observation_version'),
                              output=m['output'], trained=read.timestamp(meta.get('created_at')), details=json.dumps(meta, sort_keys=True), source='old')

    def side(self):
        """The capacity study and the big-network experiments -> {the name their files use: SHA-256}."""
        self.record.experiment(read.STUDY, 'Capacity study', 'Does a larger network help without search?', 'side')
        self.record.experiment(read.BIG, 'Big networks', 'How far do larger networks and more search-labelled games lift play without search?', 'side')
        names = dict(read.KNOWN)
        # The final weights come before '-best', so that where both are one file the plain name is the main one.
        for w in sorted(read.load(self.imports / 'side-weights.json'), key=lambda w: (w['file'].removesuffix('.pt').removesuffix('-best'), w['file'].endswith('-best.pt'))):
            stem, big = Path(w['file']).stem, w['file'].startswith('bignet/')
            experiment, base = (read.BIG, stem.removesuffix('-best')) if big else (read.STUDY, stem)
            run = f'{experiment}/{base}'
            if not self.record.has('runs', 'id', run):
                self.record.run(run, experiment_id=experiment, name=base, kind='training', status='succeeded', finished=w['modified'],
                                config=json.dumps(w['config']) if w['config'] else None, source='side')
            self.record.model(w['sha256'], [stem if big else 'capacity ' + stem], run_id=run, experiment_id=experiment, path=str(self.imports / w['file']),
                              bytes=w['bytes'], architecture=w['arch'] or re.sub('-pool$', '', stem), parameters=w['parameters'],
                              input='dqn_obs_cnn_v2', output='policy_logits', trained=w['modified'],
                              details=json.dumps({k: w[k] for k in ('config', 'epoch') if w[k] is not None}), source='side')
            names[stem if big else 'cap:' + stem] = w['sha256']
        for experiment in (read.STUDY, read.BIG):
            if self.record.has('models', 'sha256', read.CHAMPION):
                self.db.execute('UPDATE experiments SET baseline = ? WHERE id = ? AND baseline IS NULL', (read.CHAMPION, experiment))
        logs = [(read.BIG, 'run', p) for p in sorted((self.imports / 'bignet/logs').glob('*.log'))] + [(read.STUDY, 'student', self.imports / 'capacity/run.log')]
        for experiment, key, path in logs:
            if not path.exists() or self.unchanged(f'log {path.name}', path.stat().st_size):
                continue
            rows = {}
            for row in read.lines(path):
                if key in row and 'epoch' in row:
                    rows.setdefault(f'{experiment}/{row[key]}', []).append(row)
            for run, found in rows.items():
                if self.record.has('runs', 'id', run):
                    axis, metrics = read.curves(found)
                    for metric, points in metrics.items():
                        self.record.curve(run, metric, points, axis)
        return names

    # ---- games -----------------------------------------------------------------------------------------------------------

    def openings(self, book):
        return [dict(number=o['id'], position=o['state_hash'], state=o['state'], seed=o.get('seed'),
                     moves=bytes(map(read.action_id, o['actions'])) if o.get('actions') is not None else None) for o in book]

    def arena(self, workers=3):
        """Evaluation batches. A batch is read once its report exists, and again if the report has changed since."""
        new = []
        for folder in sorted((self.old / 'arena').iterdir()):
            report = folder / 'report.json'
            if report.is_file() and not self.unchanged(f'arena {folder.name}', report.stat().st_mtime_ns):
                new.append((folder, read.load(folder / 'manifest.json'), read.load(report)))
        # Named books first, so a book carries its published name rather than that of a batch that reused it.
        for folder, m, report in sorted(new, key=lambda x: (not x[1]['roster'].get('gate'), x[1]['roster'].get('gate') or '', x[0].name)):
            gate = m['roster'].get('gate')
            book, openings = self.record.book(gate or folder.name, 'acceptance' if gate in ACCEPTANCE else 'retired', self.openings(m['book']))
            run = self.db.execute('SELECT name, experiment_id, finished FROM runs WHERE id = ?', (folder.name,)).fetchone()
            experiment = run['experiment_id'] if run else self.record.experiment(folder.name, source='early') if (self.old / 'experiments' / folder.name).is_dir() \
                else self.record.experiment('early-arena', 'Early arena matrices', source='early')
            self.record.evaluation(folder.name, run_id=folder.name if run else None, experiment_id=experiment, title=run['name'] if run else folder.name, book_id=book,
                                   finished=run['finished'] if run else (folder / 'report.json').stat().st_mtime, source='arena',
                                   conditions=json.dumps(dict(gate=gate, pairs=m['pairs'], max_plies=m.get('max_plies'), versions=m.get('versions'),
                                                              source_commit=m.get('git_head'), status=report['status'])))
            self.db.execute('UPDATE games SET repeat_of = NULL WHERE repeat_of IN (SELECT id FROM games WHERE evaluation_id = ?)', (folder.name,))
            self.db.execute('DELETE FROM games WHERE evaluation_id = ?', (folder.name,))
            ids = {}
            for a in m['roster']['agents']:
                player = read.arena_player(a)
                if player['model'] and not self.record.has('models', 'sha256', player['model']):
                    self.note('model', player['model'], 'played in an evaluation but is in no old catalogue')
                    self.record.model(player['model'], [player['model'][:8]], path='', source='old')
                ids[a['id']] = self.record.player(player)
            with ProcessPoolExecutor(workers) as pool:
                for games in pool.map(read.arena_block, sorted(folder.rglob('*.json.gz')), chunksize=200):
                    self.record.games(folder.name, [(ids[a], ids[b], openings[o] if o is not None else None, w, end, moves) for a, b, o, w, end, moves in games])
        return len(new)

    def side_games(self, weights):
        """The side experiments append to their game files; only complete new lines are read."""
        files = [('bignet', self.imports / 'bignet/out/repro.jsonl'), ('bignet', self.imports / 'bignet/out/dev.jsonl')] \
            + [('analysis', p) for p in sorted((self.imports / 'analysis/out').glob('*.jsonl'))]
        new, skipped = 0, Counter()
        for source, path in files:
            row = self.db.execute('SELECT seen FROM import_state WHERE item = ?', (f'games {path.name}',)).fetchone()
            with open(path, 'rb') as f:
                f.seek(int(row[0]) if row else 0)
                text = f.read()
                end = f.tell()
            whole = text[:text.rfind(b'\n') + 1]
            if not whole:
                continue
            book, openings = self.record.book('daily-v1', 'daily', self.openings(read.load(self.imports / 'side-openings.json')))
            for line in whole.splitlines():
                g = json.loads(line)
                spec = read.side_player(g['rule'], weights)
                if spec is None:
                    skipped[path.name, g['rule']] += 1
                    continue
                evaluation = f"{source}-{path.stem}/{g['rule']}"
                if not self.record.has('evaluations', 'id', evaluation):
                    self.record.evaluation(evaluation, experiment_id=read.BIG if source == 'bignet' else read.STUDY, title=g['rule'], book_id=book,
                                           conditions=json.dumps(dict(max_plies=300, file=path.name)), source='side')
                me = self.record.player(spec)
                other = self.record.player(read.player('minimax', dict(depth=g['depth']), dict(type='top_k', k=1)))
                first, number, winner, ending, moves = read.side_game(g)
                self.record.games(evaluation, [(*((me, other) if first else (other, me)), openings[number], winner, ending, moves)])
                new += 1
            self.unchanged(f'games {path.name}', end - (len(text) - len(whole)))
        for (file, rule), n in skipped.items():
            self.note('games', f'{file}: {rule}', f'{n} games of a one-off decision rule were not copied')
        return new

    def human_games(self):
        source = sqlite3.connect(f"file:{self.old / 'games/games.sqlite'}?mode=ro", uri=True)
        source.row_factory = sqlite3.Row
        self.db.executemany('INSERT OR REPLACE INTO human_games VALUES (?, ?, ?)',
                            [(r['id'], json.dumps({k: r[k] for k in r.keys() if not k.endswith('_hash')}), r['created']) for r in source.execute('SELECT * FROM games')])
        source.close()


def refresh_jobs(imports=IMPORTS, api=OLD_API):
    """The one answer of the old system that keeps changing; it takes milliseconds there."""
    target = Path(imports) / 'old-api/jobs.json'
    with urllib.request.urlopen(f'{api}/jobs', timeout=20) as answer:
        text = answer.read()
    json.loads(text)
    part = target.with_suffix('.part')
    part.write_bytes(text)
    part.replace(target)


def run(db, old=OLD, imports=IMPORTS, workers=3):
    """One pass -> (new batches, new side games)."""
    with database.transaction(db):
        sync = Sync(db, old, imports)
        for e in read.load(sync.api / 'experiments.json')['experiments']:
            sync.record.experiment(e['id'], source='early')
        sync.jobs()
        if not db.execute("SELECT 1 FROM runs WHERE source = 'early'").fetchone():
            sync.early_runs()
        sync.models()
        weights = sync.side()
        batches, games = sync.arena(workers), sync.side_games(weights)
        sync.human_games()
        if batches or games:
            rating.compute(db)
    return batches, games


if __name__ == '__main__':
    started = time.time()
    db = database.writer(DATABASE)
    refresh_jobs()
    print('new batches and side games:', run(db), f'in {time.time() - started:.1f} s')
    for table, in db.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite%' ORDER BY name").fetchall():
        print(f'{table:13}', db.execute(f'SELECT count(*) FROM {table}').fetchone()[0])
