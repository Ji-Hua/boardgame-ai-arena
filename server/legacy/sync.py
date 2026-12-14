"""Bring everything new in the old system into the database: ``python -m server.legacy.sync``.

Repeatable at any time: finished batches, models and curves that are already there are skipped, and questions or
conclusions written in the new system are never touched. The old data root is only read.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fnmatch import fnmatchcase
import json
from pathlib import Path
import re
import sqlite3
import time
import urllib.request

from .. import db as database, networks, rating
from ..paths import DATABASE, IMPORTS, OLD
from ..record import Recorder
from . import origins, read
from .cards import BRANCHES, CARDS, EXPERIMENTS, HIDDEN
from .english import english

OLD_API = 'http://192.168.68.102:8790/api/v1'
ACCEPTANCE = ('gate-v4-d2d3', 'calib-v1')
KINDS = {'train_dqn': 'training', 'train_cnn_experiment': 'training', 'run_arena_matrix': 'evaluation',
         'evaluate_checkpoints': 'evaluation', 'evaluate_policy_heldout': 'evaluation', 'evaluate_search_probe': 'evaluation',
         'diagnose_checkpoint': 'diagnosis', 'diagnose_play': 'diagnosis'}
OLD_STATUS = {'FINISHED': 'succeeded', 'FAILED': 'failed', None: 'unknown'}
ACTIVE = ('queued', 'preparing', 'running')

UNKNOWN = 'played in an evaluation but is in no old catalogue'


class Sync:
    def __init__(self, db, old=OLD, imports=IMPORTS):
        self.db, self.old, self.imports, self.api = db, Path(old), Path(imports), Path(imports) / 'old-api'
        self.record = Recorder(db)
        self._side_books = None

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
                self.record.experiment('early-dqn', source='early')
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
            if self.db.execute("SELECT 1 FROM models WHERE sha256 = ? AND path != ''", (sha,)).fetchone():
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

    def side_weights(self):
        """The weights of the side experiments. w8big was finished after they were copied and came through the platform, in its
        format; the report (quoridor-bignet-20261213.md) gives its command: that of w8a with the larger network."""
        files, catalogue = read.load(self.imports / 'side-weights.json'), self.old / f'catalog-{read.BIG}.json'
        like = next((w for w in files if w['file'] == 'bignet/models/w8a.pt'), None)
        for m in read.load(catalogue)['models'] if like and catalogue.is_file() else []:
            if m['id'] == 'bignet-w8big':
                path, c = Path(m['checkpoint']), m['metadata']['model_config']
                files.append(like | dict(file='bignet/models/w8big.pt', path=str(path), sha256=m['sha256'], bytes=path.stat().st_size if path.exists() else None, arch='res20x192',
                                         parameters=c['param_count'], config=like['config'] | dict(arch='res20x192'), epoch=20, modified=read.timestamp(m['metadata']['created_at'])))
        return files

    def side(self):
        """The capacity study and the big-network experiments -> {the name their files use: SHA-256}."""
        self.record.experiment(read.STUDY, source='side')
        self.record.experiment(read.BIG, source='side')
        names = dict(read.KNOWN)
        # The final weights come before '-best', so that where both are one file the plain name is the main one.
        for w in sorted(self.side_weights(), key=lambda w: (w['file'].removesuffix('.pt').removesuffix('-best'), w['file'].endswith('-best.pt'))):
            stem, big = Path(w['file']).stem, w['file'].startswith('bignet/')
            experiment, base = (read.BIG, stem.removesuffix('-best')) if big else (read.STUDY, stem)
            run = f'{experiment}/{base}'
            if not self.record.has('runs', 'id', run):
                self.record.run(run, experiment_id=experiment, name=base, kind='training', status='succeeded', finished=w['modified'],
                                config=json.dumps(w['config']) if w['config'] else None, source='side')
            self.record.model(w['sha256'], [stem if big else 'capacity ' + stem], run_id=run, experiment_id=experiment, path=w.get('path') or str(self.imports / w['file']),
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

    # ---- where the data came from, how it was trained, how that went -------------------------------------------------------

    def origin(self, run):
        """One old training, read again only when its files, its state or the reader have changed -> record or None."""
        folder = self.path('/' + run['path'].lstrip('/')) if run['path'] else None
        if folder is None:  # registered models of which only the training directory is left; the model names it
            agent = json.loads((self.db.execute('SELECT details FROM models WHERE run_id = ?', (run['id'],)).fetchone() or ['{}'])[0]).get('agent_id') or ''
            folder = next((f for n in (agent, agent.removeprefix('dqn_')) if n and (f := self.old / 'legacy-artifacts/training-artifacts/dqn' / n).is_dir()), None)
        if folder is None or not folder.is_dir():
            return None
        files = [p.stat().st_mtime_ns for base in (folder, folder / 'experiment') if base.is_dir() for p in base.iterdir() if p.is_file()]
        if self.unchanged(f"origin {run['id']}", f"{origins.VERSION} {run['status']} {max(files, default=0)}"):
            return None
        if (folder / 'train.log').is_file() and not (folder / 'metrics.jsonl').is_file():
            axis, metrics = read.curves(origins.from_log(folder / 'train.log')[1])
            for metric, points in metrics.items():
                self.record.curve(run['id'], metric, points, axis)
            found = origins.summary(folder / 'train.log')
            if found:
                self.record.checks(run['id'], *found)
        record = origins.recorded(run['id'], folder, run['config'] if run['source'] == 'job' else None)
        if record and not run['path']:  # a later run wrote into the same directory; its log no longer covers the model
            trained = max(json.loads(m['details']).get('episode_count') or 0 for m in self.db.execute('SELECT details FROM models WHERE run_id = ?', (run['id'],)))
            for d in record['data']:
                if d['games'] < trained:
                    d.update(games=trained, positions=None)
        return record

    def origins(self, weights):
        found = {}
        for run in self.db.execute("SELECT * FROM runs WHERE kind = 'training' AND source IN ('early', 'job')").fetchall():
            record = self.origin(run)
            if record:
                found[run['id']] = record
        logs = self.imports / 'bignet/logs'
        files = [*logs.glob('*.log'), self.imports / 'capacity/run.log', self.imports / 'side-weights.json', self.old / f'catalog-{read.BIG}.json'] if logs.is_dir() else []
        if files and not self.unchanged('side origins', f'{origins.VERSION} {max(p.stat().st_mtime_ns for p in files if p.exists())}'):
            for d in origins.generated(logs, weights):
                self.record.dataset(d.pop('id'), d.pop('recipe'), experiment_id=read.BIG, **d)
            trained = origins.big_logs(logs)
            for w in self.side_weights():
                name = Path(w['file']).stem.removesuffix('-best')
                if w['file'].startswith('bignet/') and w['config']:
                    found[f'{read.BIG}/{name}'] = origins.big(name, w['config'], trained.get(name))
            found |= {f'{read.STUDY}/{name}': r for name, r in origins.capacity(self.imports / 'capacity/run.log').items()}
        for run, record in found.items():
            row = self.db.execute('SELECT name, experiment_id, finished FROM runs WHERE id = ?', (run,)).fetchone()
            for d in record['data']:
                shared = not d['id'].startswith(run)
                self.record.dataset(d.pop('id'), d.pop('recipe'), run_id=None if shared else run, experiment_id=row['experiment_id'], name=d.pop('name', None) or row['name'], created=row['finished'], **d)
        for run, record in found.items():
            uses = {d: w for d, w in record['uses'].items() if self.record.has('datasets', 'id', d)}
            for missing in record['uses'].keys() - uses.keys():
                self.note('dataset', f'{run} {missing}', 'this training used games that no record describes')
            self.record.training(run, record['recipe'], record['cost'], uses)
            if record['progress']:
                self.record.progress(run, **record['progress'])
            models = self.db.execute('SELECT sha256, name FROM models WHERE run_id = ? ORDER BY trained', (run,)).fetchall()
            for part, dataset, metrics, positions in record['tests']:
                model = next((m for m in reversed(models) if m['name'].endswith(part) and not m['name'].endswith('-best')), None)
                if model:
                    self.record.test(model['sha256'], dataset, metrics, positions)
            # What the run itself says about its start is right; the old catalogue also named a parent for runs that only compared themselves with it.
            parent = record['recipe'].get('parent') if record['recipe'].get('start') != 'random' else None
            self.db.execute('UPDATE models SET parent = ? WHERE run_id = ? AND sha256 != ?', (parent, run, parent or ''))

    def active_evaluations(self):
        for run in self.db.execute("SELECT id FROM runs WHERE kind = 'evaluation' AND status IN ('preparing', 'running')").fetchall():
            report = self.old / 'arena' / run['id'] / 'report.json'
            if report.is_file():
                r = read.load(report)
                self.record.progress(run['id'], done=r['completed_blocks'], total=r['expected_blocks'], unit='openings', updated=report.stat().st_mtime)

    def cards(self):
        """What the reports say about the old models. A card that somebody has edited on the website stays as it is."""
        names = {r['name']: r['sha256'] for r in self.db.execute('SELECT name, sha256 FROM models ORDER BY trained')}
        for card in map(dict, CARDS):
            model, run, also, greedy = (card.pop(k, None) for k in ('model', 'run', 'also', 'greedy'))
            id = names.get(model) if model else (self.db.execute('SELECT id FROM runs WHERE name = ?', (run,)).fetchone() or [None])[0]
            if id is None:
                continue
            texts = dict.fromkeys(('title', 'route', 'comparison', 'note', 'mark', 'fate')) | card
            self.record.card(id, **texts, **{f'{k}_en': english(texts[k]) for k in ('title', 'note', 'mark', 'comparison')})
            for name, sha in names.items():
                if sha != id and any(fnmatchcase(name, pattern) for pattern in also or ()):
                    self.db.execute('UPDATE models SET card = ? WHERE sha256 = ?', (id, sha))
            if greedy:
                value, before = greedy
                self.record.test(id, 'games against Greedy', {'greedy': (value / 100, before / 100 if before is not None else None)})
        for id, (baseline, verdict, conclusion) in BRANCHES.items():
            run = self.db.execute('SELECT id FROM runs WHERE name = ? AND id IN (SELECT id FROM cards)', (id,)).fetchone()  # a card without a model
            self.record.branch(names.get(id) or (run and run[0]) or id, baseline=names.get(baseline), verdict=verdict, conclusion=conclusion, conclusion_en=english(conclusion))
        for id, texts in EXPERIMENTS.items():
            self.record.describe_experiment(id, *texts, english=tuple(map(english, texts)))
        for row in self.db.execute('SELECT sha256, name FROM models').fetchall():
            if any(fnmatchcase(row['name'], pattern) for pattern in HIDDEN):
                self.record.card(row['sha256'], hidden=1)

    def parameters(self):
        for m in self.db.execute('SELECT * FROM models WHERE parameters IS NULL').fetchall():
            network = networks.describe(m)
            if network:
                self.db.execute('UPDATE models SET parameters = ? WHERE sha256 = ?', (network['parameters'], m['sha256']))

    def timings(self):
        path = self.imports / 'timings.json'  # written by side_timings.py
        if path.is_file() and not self.unchanged('timings', path.stat().st_mtime_ns):
            for t in read.load(path):
                self.record.timing(t['network'], t['search'], t['simulations'], t['ms'], 'one thread of an Intel i7-6820HQ')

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
                else self.record.experiment('early-arena', source='early')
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
                    self.note('model', player['model'], UNKNOWN)
                    self.record.model(player['model'], [player['model'][:8]], path='', source='old')
                ids[a['id']] = self.record.player(player)
            with ProcessPoolExecutor(workers) as pool:
                for games in pool.map(read.arena_block, sorted(folder.rglob('*.json.gz')), chunksize=200):
                    self.record.games(folder.name, [(ids[a], ids[b], openings[o] if o is not None else None, w, end, moves) for a, b, o, w, end, moves in games])
        return len(new)

    def side_books(self):
        """{opening number of the side games: (book, opening id)}. 0.. choose models (daily-v1); 5000.. are the untouched final
        test, played once per model; 1000000 + k is opening k of the acceptance book gate-v4."""
        if self._side_books is None:
            self._side_books = {}
            for id, purpose, offset, book in (('daily-v1', 'daily', 0, read.load(self.imports / 'side-openings.json')),
                                              ('final-test-v1', 'acceptance', 0, read.load(self.imports / 'side-test-openings.json')),
                                              ('gate-v4-d2d3', 'acceptance', 1_000_000, read.load(self.old / 'arena/books/gate-v4.json')['book'])):
                name, openings = self.record.book(id, purpose, self.openings(book))
                self._side_books.update({offset + number: (name, opening) for number, opening in openings.items()})
        return self._side_books

    def side_games(self, weights):
        """The side experiments append to their game files; only complete new lines are read."""
        out = self.imports / 'bignet/out'
        files = [('bignet', out / f'{name}.jsonl') for name in ('repro', 'dev', 'test', 'gate-v4')] \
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
            books = self.side_books()
            for line in whole.splitlines():
                g = json.loads(line)
                spec = read.side_player(g['rule'], weights)
                if spec is None:
                    skipped[path.name, g['rule']] += 1
                    continue
                evaluation = f"{source}-{path.stem}/{g['rule']}"
                if not self.record.has('evaluations', 'id', evaluation):
                    self.record.evaluation(evaluation, experiment_id=read.BIG if source == 'bignet' else read.STUDY, title=g['rule'], book_id=books[g['op']][0],
                                           conditions=json.dumps(dict(max_plies=300, file=path.name)), source='side')
                me = self.record.player(spec)
                other = self.record.player(read.player('minimax', dict(depth=g['depth']), dict(type='top_k', k=1)))
                first, number, winner, ending, moves = read.side_game(g)
                self.record.games(evaluation, [(*((me, other) if first else (other, me)), books[number][1], winner, ending, moves)])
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
        # The oldest directories were copied, and their models registered, long after they were made: neither date says when.
        db.execute("UPDATE runs SET created = NULL WHERE source = 'early' AND created > finished")
        db.execute('''UPDATE runs SET created = NULL, finished = m.trained FROM (SELECT run_id, max(trained) trained FROM models GROUP BY run_id) m
                      WHERE m.run_id = runs.id AND runs.source = 'early' AND m.trained < runs.created''')
        sync.models()
        weights = sync.side()
        sync.origins(weights)
        sync.active_evaluations()
        db.execute("DELETE FROM import_notes WHERE kind = 'model' AND detail = ? AND item IN (SELECT sha256 FROM models WHERE path != '')", (UNKNOWN,))
        sync.parameters()
        sync.cards()
        sync.timings()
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
