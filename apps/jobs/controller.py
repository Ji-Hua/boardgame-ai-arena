"""Job scheduling: one GPU Job at a time, bounded CPU Jobs, restart reconciliation.

A queued Job starts once every Job in its ``spec.after`` has succeeded; if one of them fails or is
cancelled it is cancelled without running. Ready Jobs start by priority (higher first, -10..10),
then oldest first. Nothing is preempted: priority only orders the queue.

A training Job may carry ``spec.on_success``, a list of steps run on its final registered checkpoint once it
succeeds: ``arena:<gate id>`` (gate evaluation, published as a ladder season), ``diagnose`` and ``evaluate``
(the entrypoint templates) and ``holdout:<collect_holdout Job id>`` (D2 holdout agreement on that dataset). Each step is queued as its own CPU Job with ``spec.parent`` set; the parent records
what was queued, or why not, in ``follow_ups``. Registration itself always happens and is not a step; promotion
is never automatic.

Every training Job is also calibrated by default (``spec.calibrate``; submit ``"calibrate": false`` to opt out):
once it succeeds, its final checkpoint is evaluated under the calibration protocol (``CALIBRATION``) as argmax and,
when it has a usable value head, PUCT100/PUCT400; configurations already in a complete calibration season are
skipped by the Job itself. The result is published as a season and joins the unified ladder.

Layout under ``<data root>/jobs``:
  jobs.sqlite              Job records
  <id>/job.json            container-facing specification (mounted read-only)
  <id>/source/             read-only snapshot of the submitted commit
  <id>/stdout.log          container output, saved when the container ends
  runs/<id>/               the Job run directory (training artifact contract; a Training artifact root)
Registered checkpoints are copied to ``<data root>/models/<sha>.pt`` and listed in
``<data root>/catalog-jobs.json``, which the model index discovers. Registration
never changes champions, rosters or the MLflow database.
A cancelled (or timed-out) training Job registers the checkpoints it saved before stopping, from the manifest the
Job process writes on SIGTERM; those catalog entries carry ``interrupted: true``. The Job stays cancelled and its
on_success steps do not run.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import threading
import time

import yaml

from agent_system.training.jobs import ENTRYPOINTS
from .health import assess
from .promotions import Promotions
from .store import ACTIVE, Store
from .projects import Projects, LEGACY_PROJECT
from agent_system.games.contracts import QUORIDOR

log = logging.getLogger('quoridor.jobs')
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}\Z')
TEMPLATE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}(/[A-Za-z0-9][A-Za-z0-9._ -]{0,79})?\Z')
# Metric files in preference order: the training contract, then the methods of the CNN experiment runner
# (scripts/train_cnn_repair.py: plain CNN DQN writes experiment/metrics.jsonl, each other method its own file).
METRIC_FILES = ('metrics.jsonl', 'experiment/metrics.jsonl', 'experiment/research-metrics.jsonl',
                'experiment/az-metrics.jsonl', 'experiment/teacher-metrics.jsonl',
                'experiment/distillation-metrics.jsonl', 'experiment/demo-metrics.jsonl')
CHECKPOINT_NAME = re.compile(r'ep(\d+)(?:_step(\d+))?')
LIMITS = dict(cpus=(1, 12), memory_gb=(2, 48), timeout_h=(0.05, 72))
DEFAULTS = dict(gpu=dict(cpus=6, memory_gb=24, timeout_h=12), cpu=dict(cpus=4, memory_gb=8, timeout_h=6))
PRIORITY = (-10, 10)
MAX_AFTER = 20
MAX_STEPS = 5
CALIBRATION = 'calib-v1'
CALIBRATION_RESOURCES = dict(cpus=8, memory_gb=16, timeout_h=24)
CALIBRATION_GAMES = 16  # games per worker with cross-game batched inference
GATE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9-]{0,63}\Z')
STEP_ENTRYPOINTS = dict(arena='run_arena_matrix', diagnose='diagnose_checkpoint', evaluate='evaluate_checkpoints',
                        holdout='evaluate_holdout')


def _sha256(path):
    with open(path, 'rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


class Controller:
    def __init__(self, *, data_root, git, docker, image, source_ref, uid_gid='1000:1000',
                 max_cpu_jobs=2, clock=time.time, mlflow=None, model_store=None):
        self.data_root = Path(data_root).resolve()
        self.root = self.data_root / 'jobs'
        self.runs = self.root / 'runs'
        self.runs.mkdir(parents=True, exist_ok=True)
        self.store = Store(self.root / 'jobs.sqlite')
        self.projects = Projects(self.root / 'projects.sqlite')
        self.git, self.docker, self.image, self.source_ref = git, docker, image, source_ref
        self.uid_gid, self.max_cpu_jobs, self.clock = uid_gid, max_cpu_jobs, clock
        self.lock = threading.RLock()
        self.catalog_lock = threading.Lock()
        self.mlflow, self.mlflow_lock, self.mlflow_busy = mlflow, threading.Lock(), set()
        self.model_store = model_store  # verification ledger and merged index (model_store.ModelStore)
        self.promotions = Promotions(self.data_root, self.store, clock)

    # ---- submission -------------------------------------------------------------------------
    def entrypoints(self):
        commit = self.git.resolve(self.source_ref)
        rows = {}
        for name, meta in ENTRYPOINTS.items():
            row = dict(meta)
            if 'templates' in meta:
                pattern = re.compile(meta.get('template_pattern', r'[^/]+\.ya?ml'))
                row['templates'] = [f for f in self.git.files(commit, meta['templates']) if pattern.fullmatch(f)]
            rows[name] = row
        return dict(source_ref=self.source_ref, source_commit=commit, image=self.image, entrypoints=rows)

    def template(self, entrypoint, name):
        meta = ENTRYPOINTS[entrypoint]
        if 'templates' not in meta or not TEMPLATE.fullmatch(name) or '..' in name:
            raise KeyError(name)
        return self.git.show(self.git.resolve(self.source_ref), f"{meta['templates']}/{name}")

    def submit(self, payload):
        entrypoint = payload.get('entrypoint')
        if entrypoint not in ENTRYPOINTS:
            raise ValueError(f'Unknown entrypoint: {entrypoint}')
        meta = ENTRYPOINTS[entrypoint]
        project_id = payload.get('project_id') or LEGACY_PROJECT
        project = self.projects.get(project_id)
        # Existing entrypoints are Quoridor-only. Never silently train another game's project.
        if project['game_ref'] != QUORIDOR.wire():
            raise ValueError('This entrypoint only supports Quoridor; no training backend is registered for this game')
        if payload.get('game_ref') is not None and payload['game_ref'] != project['game_ref']:
            raise ValueError('Job game_ref does not match its project')
        config = payload.get('config')
        if meta['format'] == 'yaml':
            if not isinstance(config, str) or not isinstance(yaml.safe_load(config), dict):
                raise ValueError('Config must be a YAML mapping')
        else:
            parsed = json.loads(config) if isinstance(config, str) else config
            if not isinstance(parsed, dict):
                raise ValueError('Config must be a JSON object')
            config = json.dumps(parsed)
        name = payload.get('name') or entrypoint
        experiment = payload.get('experiment') or None
        for value in (name, experiment):
            if value is not None and not NAME.fullmatch(value):
                raise ValueError(f'Invalid name: {value!r}')
        gpu = bool(meta['gpu'])
        resources = dict(DEFAULTS['gpu' if gpu else 'cpu'], gpu=gpu)
        for key, (low, high) in LIMITS.items():
            if key in (payload.get('resources') or {}):
                value = float(payload['resources'][key])
                if not low <= value <= high:
                    raise ValueError(f'{key} must be within [{low}, {high}]')
                resources[key] = value
        follow_up = payload.get('follow_up') or {}
        if set(follow_up) - {'gate'}:
            raise ValueError('follow_up only supports {"gate": "<gate id>"}; use on_success')
        steps = list(payload.get('on_success') or []) + ([f"arena:{follow_up['gate']}"] if follow_up.get('gate') else [])
        steps = list(dict.fromkeys(steps))
        if steps and meta['kind'] != 'train':
            raise ValueError('on_success only applies to training Jobs (it runs on their registered checkpoint)')
        priority = self._priority(payload.get('priority'))
        after = list(dict.fromkeys(payload.get('after') or []))
        if len(after) > MAX_AFTER:
            raise ValueError(f'At most {MAX_AFTER} prerequisite Jobs')
        for dependency in after:
            other = self.store.get(dependency) if isinstance(dependency, str) else None
            if other is None:
                raise ValueError(f'Unknown prerequisite Job: {dependency!r}')
            if other['status'] in ('failed', 'cancelled'):
                raise ValueError(f"Prerequisite Job {dependency} is {other['status']}")
        if entrypoint == 'collect_holdout':
            self._fresh_holdout_seed(json.loads(config))
        commit = self.git.resolve(payload.get('source') or self.source_ref)
        steps = self._steps(steps, commit)
        stamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime(self.clock()))
        identifier = f'job-{stamp}-{secrets.token_hex(3)}'
        spec = dict(schema_version=2, project_id=project_id, game_ref=project['game_ref'],
                    entrypoint=entrypoint, config=config, resources=resources, image=self.image,
                    source=dict(ref=payload.get('source') or self.source_ref, commit=commit))
        if steps:
            spec['on_success'] = steps
        if meta['kind'] == 'train' and payload.get('calibrate', True) is not False:
            spec['calibrate'] = True
        if isinstance(payload.get('_parent'), dict):
            spec['parent'] = payload['_parent']
        if after:  # prerequisites only exist before this Job, so the graph cannot have a cycle
            spec['after'] = after
        (self.root / identifier).mkdir()
        (self.runs / identifier).mkdir()
        self.store.insert(dict(id=identifier, name=name, entrypoint=entrypoint, experiment=experiment, project_id=project_id, spec=spec,
                               status='queued', created=self.clock(), priority=priority))
        return self.store.get(identifier)

    def _fresh_holdout_seed(self, config):
        """A holdout is only independent once: refuse a seed another queued, running or finished holdout used."""
        seed = config.get('seed')
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError('collect_holdout needs an integer seed')
        for other in self.store.listing(limit=100000):
            if other['entrypoint'] == 'collect_holdout' and other['status'] not in ('failed', 'cancelled') \
                    and json.loads(other['spec']['config']).get('seed') == seed:
                raise ValueError(f"Holdout seed {seed} was already used by {other['id']}")

    def _steps(self, steps, commit):
        """Validate on_success steps against the submitted commit; arena gates must exist in that tree."""
        if len(steps) > MAX_STEPS:
            raise ValueError(f'At most {MAX_STEPS} on_success steps')
        for step in steps:
            kind, _, argument = step.partition(':') if isinstance(step, str) else ('', '', '')
            if step == 'register_checkpoints':
                raise ValueError('register_checkpoints always runs; it is not an on_success step')
            if kind == 'arena':
                if not GATE_ID.fullmatch(argument):
                    raise ValueError(f'Invalid gate protocol id in {step!r}')
                try:
                    self.git.show(commit, f'agent_system/evaluation/arena/gates/{argument}.json')
                except KeyError:
                    raise ValueError(f'Gate protocol {argument} does not exist at {commit[:12]}') from None
            elif kind == 'holdout':
                self._holdout_dataset(argument)
            elif kind not in ('diagnose', 'evaluate') or argument:
                raise ValueError(f'Unknown on_success step {step!r}: use arena:<gate id>, diagnose, evaluate or holdout:<Job id>')
        return steps

    def _holdout_dataset(self, identifier):
        """Path and SHA-256 of the dataset a succeeded collect_holdout Job produced."""
        other = self.store.get(identifier) if identifier else None
        record = self.runs / str(identifier) / 'dataset.json'
        if other is None or other['entrypoint'] != 'collect_holdout' or other['status'] != 'succeeded' or not record.is_file():
            raise ValueError(f'holdout:{identifier} must name a succeeded collect_holdout Job')
        dataset = json.loads(record.read_text())
        return str(self.runs / identifier / dataset['file']), dataset['sha256']

    def _run_steps(self, job, registered):
        """Queue each on_success step on the final registered checkpoint; never fail the parent."""
        steps = job['spec'].get('on_success') or ([f"arena:{job['spec']['follow_up']['gate']}"]
                                                  if job['spec'].get('follow_up', {}).get('gate') else [])
        calibrate = bool(job['spec'].get('calibrate'))
        if not steps and not calibrate:
            return None
        if not registered:
            return [dict(step=step, error='no registered checkpoint') for step in steps + (['calibrate'] if calibrate else [])]
        sha, results = registered[-1], []
        for step in steps:
            kind, _, argument = step.partition(':')
            entrypoint = STEP_ENTRYPOINTS[kind]
            if kind == 'arena':
                config = dict(candidates=[sha], names={sha: job['name']}, gate=argument, workers=4)
            elif kind == 'holdout':
                try:
                    path, digest = self._holdout_dataset(argument)
                except ValueError as exc:
                    results.append(dict(step=step, error=str(exc)))
                    continue
                config = dict(checkpoints=[sha], dataset=path, dataset_sha256=digest)
            else:
                config = json.loads(json.dumps(ENTRYPOINTS[entrypoint]['template']))
                config['checkpoints'] = [sha]
            suffix = 'gate' if kind == 'arena' else kind
            try:
                follow = self.submit(dict(entrypoint=entrypoint, name=f"{job['name'][:70]}-{suffix}", experiment=job['experiment'],
                                          source=job['spec']['source']['commit'], project_id=job.get('project_id', LEGACY_PROJECT),
                                          priority=job.get('priority', 0), config=config,
                                          _parent=dict(id=job['id'], step=step)))
            except Exception as exc:  # e.g. the commit is gone; the parent result stands
                log.exception('on_success %s after %s could not be queued', step, job['id'])
                results.append(dict(step=step, error=str(exc)))
                continue
            log.info('queued %s %s after %s', step, follow['id'], job['id'])
            results.append(dict(step=step, id=follow['id']))
        if calibrate:
            results.append(self._calibrate(job, sha))
        return results

    def _calibrate(self, job, sha):
        """Queue the calibration of a trained checkpoint: the parent's commit when it has the protocol, else the
        current source ref, so that every calibration season uses the same protocol and book."""
        commit = job['spec']['source']['commit']
        try:
            self.git.show(commit, f'agent_system/evaluation/arena/gates/{CALIBRATION}.json')
        except KeyError:
            commit = self.source_ref
        name = job['name'] or sha[:12]
        try:
            follow = self.submit(dict(entrypoint='run_arena_matrix', name=f'{name[:70]}-calib', experiment=job['experiment'],
                                      source=commit, project_id=job.get('project_id', LEGACY_PROJECT),
                                      priority=job.get('priority', 0), resources=CALIBRATION_RESOURCES,
                                      config=dict(candidates=[sha], names={sha: name}, gate=CALIBRATION, workers=8, calibrate=True,
                                                  games_per_worker=CALIBRATION_GAMES),
                                      _parent=dict(id=job['id'], step='calibrate')))
        except Exception as exc:
            log.exception('calibration after %s could not be queued', job['id'])
            return dict(step='calibrate', error=str(exc))
        log.info('queued calibration %s after %s', follow['id'], job['id'])
        return dict(step='calibrate', id=follow['id'])

    @staticmethod
    def _priority(value):
        if value is None:
            return 0
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
            raise ValueError('priority must be an integer')
        if not PRIORITY[0] <= value <= PRIORITY[1]:
            raise ValueError(f'priority must be within [{PRIORITY[0]}, {PRIORITY[1]}]')
        return int(value)

    def set_priority(self, identifier, value):
        """Reorder a queued Job; a started Job keeps running regardless of priority."""
        priority = self._priority(value)
        with self.lock:
            job = self.store.get(identifier)
            if job is None:
                raise KeyError(identifier)
            if job['status'] != 'queued':
                raise ValueError(f"Only a queued Job can change priority (this one is {job['status']})")
            self.store.update(identifier, priority=priority)
            return self.annotate([self.store.get(identifier)])[0]

    def annotate(self, jobs):
        """Add ``waiting_on``: the prerequisites of each queued Job that have not succeeded yet, with their status."""
        known = {j['id']: j['status'] for j in jobs}
        for job in jobs:
            waiting = []
            if job['status'] == 'queued':
                for dependency in job['spec'].get('after', []):
                    if dependency not in known:
                        other = self.store.get(dependency)
                        known[dependency] = other['status'] if other else 'missing'
                    if known[dependency] != 'succeeded':
                        waiting.append(dict(id=dependency, status=known[dependency]))
            job['waiting_on'] = waiting
        return jobs

    def cancel(self, identifier):
        with self.lock:
            job = self.store.get(identifier)
            if job is None:
                raise KeyError(identifier)
            if job['status'] == 'queued':
                self.store.update(identifier, status='cancelled', finished=self.clock(), error='cancelled before start')
            elif job['status'] in ('preparing', 'running'):
                self.store.update(identifier, cancel_requested=1)
                if job['container']:
                    threading.Thread(target=self.docker.stop, args=(job['container'],), daemon=True).start()
            return self.store.get(identifier)

    # ---- scheduling -------------------------------------------------------------------------
    def tick(self):
        with self.lock:
            for job in self.store.listing(('preparing', 'running')):
                self._reconcile(job)
            active = self.store.listing(('preparing', 'running'))
            gpu_busy = any(j['spec']['resources']['gpu'] for j in active)
            cpu_running = sum(1 for j in active if not j['spec']['resources']['gpu'])
            ready = []
            for job in reversed(self.store.listing(('queued',), limit=10000)):  # oldest first
                states = [(d, self.store.get(d)) for d in job['spec'].get('after', [])]
                ended = next(((d, o['status'] if o else 'missing') for d, o in states
                              if o is None or o['status'] in ('failed', 'cancelled')), None)
                if ended:
                    # Never run on a broken chain; its own dependents are cancelled on the next tick.
                    self.store.update(job['id'], status='cancelled', finished=self.clock(),
                                      error=f'prerequisite {ended[0]} {ended[1]}')
                    log.info('cancelled %s: prerequisite %s %s', job['id'], *ended)
                elif all(o['status'] == 'succeeded' for _, o in states):
                    ready.append(job)
            ready.sort(key=lambda j: -j['priority'])  # stable: oldest first within a priority
            for job in ready:
                if job['spec']['resources']['gpu']:
                    if gpu_busy:
                        continue
                    gpu_busy = True
                else:
                    if cpu_running >= self.max_cpu_jobs:
                        continue
                    cpu_running += 1
                self._start(job)

    def _container_args(self, job):
        r = job['spec']['resources']
        control, run = self.root / job['id'], self.runs / job['id']
        # --init forwards the stop signal to the Job process, so cancellation ends it gracefully.
        args = ['--init', '--name', f"qjob-{job['id']}", '--label', f"org.quoridor.job={job['id']}", '--user', self.uid_gid,
                '--cpus', str(r['cpus']), '--memory', f"{r['memory_gb']}g", '--shm-size', '2g',
                '--network', 'none', '--read-only', '--tmpfs', '/tmp:rw,size=2g',
                '-e', f"OMP_NUM_THREADS={int(r['cpus'])}", '-e', 'HOME=/tmp',
                # The host uid has no passwd entry in the image; getpass and torch caches read these instead.
                '-e', 'USER=quoridor-job', '-e', 'LOGNAME=quoridor-job', '-e', 'TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor',
                '-e', f"QUORIDOR_SOURCE_COMMIT={job['spec']['source']['commit']}",
                '-v', f'{self.data_root}:{self.data_root}:ro',
                '-v', f'{control / "job.json"}:/job/job.json:ro', '-v', f'{control / "source"}:/job/source:ro',
                '-v', f'{run}:/job/run:rw']
        if r['gpu']:
            args += ['--device', 'nvidia.com/gpu=all']
        return args + [job['spec']['image']]

    def _start(self, job):
        identifier = job['id']
        self.store.update(identifier, status='preparing', started=self.clock())
        try:
            source = self.root / identifier / 'source'
            if not source.exists():
                partial = self.root / identifier / 'source.partial'
                shutil.rmtree(partial, ignore_errors=True)
                partial.mkdir()
                self.git.export(job['spec']['source']['commit'], partial)
                partial.rename(source)
            spec = dict(job['spec'], id=identifier, name=job['name'], experiment=job['experiment'],
                        run_dir='/job/run', data_root=str(self.data_root))
            (self.root / identifier / 'job.json').write_text(json.dumps(spec, indent=2))
            container = self.docker.run(self._container_args(job))
            self.store.update(identifier, status='running', container=f'qjob-{identifier}')
            log.info('started %s in %s', identifier, container[:12])
        except Exception as exc:
            log.exception('start failed for %s', identifier)
            self.store.update(identifier, status='failed', finished=self.clock(), error=f'start failed: {exc}')

    def _reconcile(self, job):
        if job['status'] == 'preparing' and not job['container']:
            # The controller stopped while exporting source; nothing ran, so fail visibly rather than rerun.
            self.store.update(job['id'], status='failed', finished=self.clock(), error='controller restarted during preparation')
            return
        state = self.docker.state(job['container'])
        if state is None:
            self.store.update(job['id'], status='failed', finished=self.clock(), error='container lost')
            return
        if state.get('Running'):
            limit = job['spec']['resources']['timeout_h'] * 3600
            if job['started'] and self.clock() - job['started'] > limit and not job['cancel_requested']:
                self.store.update(job['id'], cancel_requested=1, error='timeout')
                threading.Thread(target=self.docker.stop, args=(job['container'],), daemon=True).start()
            return
        self._finalize(job, int(state.get('ExitCode', -1)))

    def _finalize(self, job, exit_code):
        identifier = job['id']
        (self.root / identifier / 'stdout.log').write_text(self.docker.logs(job['container']))
        fields = dict(exit_code=exit_code, finished=self.clock())
        if job['cancel_requested']:
            fields.update(status='cancelled', error=job['error'] or 'cancelled')
            if (self.runs / identifier / 'manifest.json').is_file():
                try:
                    fields['registered'] = self.register(job, interrupted=True)
                except Exception as exc:
                    log.exception('registration of interrupted checkpoints failed for %s', identifier)
                    fields['error'] += f'; saved checkpoints not registered: {exc}'
        elif exit_code == 0:
            try:
                fields.update(status='succeeded', registered=self.register(job))
                self.publish_season(job)
            except Exception as exc:
                log.exception('registration failed for %s', identifier)
                fields.update(status='failed', error=f'registration failed: {exc}')
        else:
            fields.update(status='failed', error=f'exit code {exit_code}')
        self.store.update(identifier, **fields)
        self.docker.remove(job['container'])
        if self.mlflow:
            threading.Thread(target=self.log_mlflow, args=(identifier,), daemon=True).start()
        if self.model_store and fields.get('registered'):
            threading.Thread(target=self.model_store.refresh, daemon=True).start()
        if fields.get('status') == 'succeeded':
            # Steps keep the source commit, experiment and priority of the training Job.
            results = self._run_steps(job, fields.get('registered'))
            if results is not None:
                self.store.update(identifier, follow_ups=results)

    def publish_season(self, job):
        """Copy a complete Arena result to <data root>/arena/<job id>, where the ladder lists it."""
        source = self.runs / job['id'] / 'arena'
        report = source / 'report.json'
        if not report.exists() or json.loads(report.read_text()).get('status') != 'complete':
            return None
        target = self.data_root / 'arena' / job['id']
        if not target.exists():
            partial = target.with_name(target.name + '.partial')
            shutil.rmtree(partial, ignore_errors=True)
            shutil.copytree(source, partial, ignore=shutil.ignore_patterns('.lock'))
            partial.rename(target)
        return job['id']

    # ---- registration -----------------------------------------------------------------------
    def register(self, job, interrupted=False):
        run = self.runs / job['id']
        manifest = run / 'manifest.json'
        if not manifest.is_file():
            return []
        entries, registered = [], []
        models = self.data_root / 'models'
        models.mkdir(exist_ok=True)
        # Only runs that follow the training artifact contract are listed by the Training workspace.
        readable = any((run / name).exists() for name in ('config.yaml', 'metrics.jsonl'))
        for item in json.loads(manifest.read_text())['checkpoints']:
            source = (run / item['file']).resolve()
            if not source.is_relative_to(run) or _sha256(source) != item['sha256']:
                raise ValueError(f"Checkpoint {item['file']} does not match its manifest SHA")
            target = models / f"{item['sha256']}.pt"
            if target.exists():
                if _sha256(target) != item['sha256']:
                    raise ValueError(f'Immutable store corruption: {target}')
            else:
                partial = target.with_suffix('.partial')
                shutil.copyfile(source, partial)
                partial.chmod(0o444)
                partial.rename(target)
            entries.append(dict(id=f"{job['name']}_{source.stem}", sha256=item['sha256'], checkpoint=str(target),
                                source_path=str(source), training_job=job['id'], training_run=str(run),
                                experiment=job['experiment'], project_id=job.get('project_id', LEGACY_PROJECT),
                                game_ref=job['spec'].get('game_ref', QUORIDOR.wire()),
                                # The Job run directory is a Training artifact root entry named by the Job id.
                                **(dict(run_ref=dict(source='legacy', run_id=job['id'])) if readable else {}),
                                output_semantics=item.get('output_semantics'),
                                source_commit=job['spec']['source']['commit'],
                                selection_reason='saved before the platform Job was cancelled; training incomplete'
                                if interrupted else 'registered by platform Job',
                                **(dict(interrupted=True) if interrupted else {}), metadata=item.get('metadata') or {}))
            registered.append(item['sha256'])
        self._append_catalog(entries)
        return registered

    def _append_catalog(self, entries):
        if not entries:
            return
        path = self.data_root / 'catalog-jobs.json'
        with self.catalog_lock:
            catalog = json.loads(path.read_text()) if path.exists() else dict(models=[], description='Checkpoints registered by platform Jobs')
            known = {(m['sha256'], m['training_job']) for m in catalog['models']}
            catalog['models'] += [e for e in entries if (e['sha256'], e['training_job']) not in known]
            partial = path.with_suffix('.partial')
            partial.write_text(json.dumps(catalog, indent=2))
            os.replace(partial, path)

    # ---- MLflow -------------------------------------------------------------------------------
    def log_mlflow(self, identifier):
        """Record a finished Job as an MLflow run once (``<run>/mlflow.json``); errors are logged, never raised."""
        record = self.runs / identifier / 'mlflow.json'
        with self.mlflow_lock:
            if record.exists() or identifier in self.mlflow_busy:
                return None
            self.mlflow_busy.add(identifier)
        try:
            job = self.store.get(identifier)
            if job is None or job['status'] in ACTIVE:
                return None
            data = self.metrics(identifier)
            train = [r for r in data['metrics'] if r.get('type', 'train') == 'train']
            result = self.mlflow.log(job, job['spec']['config'], train, data['evaluations'])
            partial = record.with_suffix('.partial')
            partial.write_text(json.dumps(result, indent=2))
            os.replace(partial, record)
            log.info('logged %s to MLflow run %s', identifier, result['run_id'])
            return result
        except Exception:
            log.exception('MLflow logging failed for %s', identifier)
            return None
        finally:
            with self.mlflow_lock:
                self.mlflow_busy.discard(identifier)

    def backfill_mlflow(self):
        """Log every finished Job that has no MLflow run yet (oldest first)."""
        if self.mlflow:
            for job in reversed(self.store.listing(('succeeded', 'failed', 'cancelled'))):
                self.log_mlflow(job['id'])

    # ---- reads ------------------------------------------------------------------------------
    def detail(self, identifier):
        job = self.store.get(identifier)
        if job is None:
            raise KeyError(identifier)
        run = self.runs / identifier
        events = run / 'events.jsonl'
        job['events'] = [json.loads(x) for x in events.read_text().splitlines() if x.strip()] if events.exists() else []
        job['run_id'] = identifier
        self.annotate([job])
        job['run_files'] = sorted(p.name for p in run.iterdir()) if run.exists() else []
        job['season'] = identifier if (self.data_root / 'arena' / identifier / 'report.json').exists() else None
        diagnoses = next((p for p in (run / 'diagnoses.json', run / 'experiment' / 'diagnoses.json') if p.exists()), run / 'diagnoses.json')
        try:
            job['diagnoses'] = json.loads(diagnoses.read_text()) if diagnoses.exists() else []
        except ValueError:
            job['diagnoses'] = []  # rewritten after every checkpoint; may be mid-write
        job['checkpoints'] = self._checkpoints(run)
        try:
            job['dataset'] = json.loads((run / 'dataset.json').read_text()) if (run / 'dataset.json').exists() else None
        except ValueError:
            job['dataset'] = None
        if job['dataset'] and job['dataset'].get('file'):
            job['dataset']['path'] = str(run / job['dataset']['file'])  # host path, for training configs
        try:
            job['holdout'] = json.loads((run / 'holdout.json').read_text()) if (run / 'holdout.json').exists() else []
        except ValueError:
            job['holdout'] = []  # rewritten after every checkpoint; may be mid-write
        try:
            job['play_diagnosis'] = json.loads((run / 'play-diagnosis.json').read_text()) if (run / 'play-diagnosis.json').exists() else None
        except ValueError:
            job['play_diagnosis'] = None
        try:
            job['policy_heldout'] = json.loads((run / 'policy-heldout.json').read_text()) if (run / 'policy-heldout.json').exists() else None
        except ValueError:
            job['policy_heldout'] = None
        digest = (job['dataset'] or {}).get('sha256') or (job['holdout'][0]['dataset_sha256'] if job['holdout'] else None)
        if digest:
            # Every evaluation of a holdout counts against its independence; show how often this one was used.
            job['holdout_uses'] = self._holdout_uses(digest)
        try:
            job['mlflow'] = json.loads((run / 'mlflow.json').read_text()) if (run / 'mlflow.json').exists() else None
        except ValueError:
            job['mlflow'] = None
        return job

    def _holdout_uses(self, digest):
        uses = []
        for other in self.store.listing(limit=100000):
            if other['entrypoint'] != 'evaluate_holdout' or other['status'] in ('failed', 'cancelled'):
                continue
            pinned = json.loads(other['spec']['config']).get('dataset_sha256')
            rows = self.runs / other['id'] / 'holdout.json'
            if pinned == digest or (pinned is None and rows.is_file() and digest in rows.read_text()):
                uses.append(other['id'])
        return uses

    def _checkpoints(self, run):
        """Saved checkpoints in training order: the manifest (with SHA-256) once written, the files before that.
        Episode and environment step come from the file name (``ep00050_step14841.pt``), as in the evaluation rows."""
        listed = None
        manifest = run / 'manifest.json'
        if manifest.is_file():
            try:
                listed = [(c['file'], c['sha256'], c.get('metadata') or {}) for c in json.loads(manifest.read_text())['checkpoints']]
            except (ValueError, KeyError):
                listed = None
        if listed is None:
            listed = [(str(p.relative_to(run)), None, {}) for d in ('checkpoints', 'experiment/checkpoints')
                      for p in sorted((run / d).glob('*.pt'))]
        rows = []
        for file, sha, metadata in listed:
            match = CHECKPOINT_NAME.search(Path(file).stem)
            episode = int(match[1]) if match else metadata.get('episode_count')
            rows.append(dict(file=file, name=Path(file).name, sha256=sha, episode=episode,
                             step=int(match[2]) if match and match[2] else None))
        return sorted(rows, key=lambda r: (r['episode'] is None, r['episode'] or 0, r['name']))

    def log_text(self, identifier, tail=400):
        job = self.store.get(identifier)
        if job is None:
            raise KeyError(identifier)
        saved = self.root / identifier / 'stdout.log'
        if job['status'] == 'running' and job['container']:
            return self.docker.logs(job['container'], tail=tail)
        if saved.exists():
            return '\n'.join(saved.read_text(errors='replace').splitlines()[-tail:])
        return ''

    def metrics(self, identifier, limit=5000, after=0):
        """Metric rows from line ``after`` on (the stream sends only new lines), evaluations and health alerts."""
        job = self.store.get(identifier)
        if job is None:
            raise KeyError(identifier)
        run = self.runs / identifier

        def flat(value, prefix=''):
            if isinstance(value, dict):
                return {k: v for key, item in value.items() for k, v in flat(item, f'{prefix}{key}.').items()}
            return {prefix[:-1]: value} if isinstance(value, (int, float, str)) and not isinstance(value, bool) else {}

        def rows(name):
            """(line index, row) pairs of the last ``limit`` lines, and the file's line count."""
            path = run / name
            if not path.exists():
                return [], 0
            lines = path.read_text(errors='replace').splitlines()
            values = []
            for index in range(max(0, len(lines) - limit), len(lines)):
                try:
                    values.append((index, flat(json.loads(lines[index]))))
                except ValueError:
                    continue  # a line may be partially written while the Job runs
            return values, len(lines)

        def finite(row):  # JSON responses cannot carry NaN or Inf; the alerts already reported them
            return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in row.items()}
        source = next((name for name in METRIC_FILES if (run / name).exists()), None)
        metrics, total = rows(source) if source else ([], 0)
        evaluations = [row for _, row in rows('eval_results.jsonl')[0]]
        replays = [row for _, row in rows('eval_replays.jsonl')[0]]
        alerts = assess([row for _, row in metrics], evaluations, running=job['status'] == 'running',
                        last_write=(run / source).stat().st_mtime if source else job['started'], now=self.clock())
        start = max(after, total - limit)
        return dict(metrics=[finite(row) for index, row in metrics if index >= start], metric_source=source,
                    offset=start, total=total, evaluations=[finite(row) for row in evaluations], alerts=alerts,
                    replays=[finite(row) for row in replays])

    def loop(self, stop: threading.Event, interval=2.0):
        while not stop.is_set():
            try:
                self.tick()
            except Exception:
                log.exception('scheduler tick failed')
            stop.wait(interval)
