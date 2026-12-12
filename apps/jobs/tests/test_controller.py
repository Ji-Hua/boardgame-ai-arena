"""Job controller: validation, GPU exclusivity, dependencies and priority, on_success steps, registration, cancellation, restart reconciliation, token."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from apps.jobs.app import create_app
from apps.jobs.controller import Controller

COMMIT = 'c' * 40
YAML = 'episodes: 10\nmodel_arch: mlp\n'


class FakeGit:
    def resolve(self, ref):
        if ref not in ('feature/x', COMMIT):
            raise ValueError(f'Unknown source commit or ref: {ref}')
        return COMMIT

    def export(self, commit, target):
        (Path(target) / 'README').write_text(commit)

    def files(self, commit, directory):
        return ['smoke.yaml', 'notes.txt', 'cnn_x/01-arm.json', 'dqn/nested.yaml']

    def show(self, commit, path):
        if path.endswith('smoke.yaml'):
            return YAML
        if path.endswith('cnn_x/01-arm.json'):
            return '{"training": {}}'
        if path == 'agent_system/evaluation/arena/gates/gate-v1.json':
            return '{"agents": []}'
        raise KeyError(path)


class FakeDocker:
    def __init__(self):
        self.runs, self.states, self.stopped, self.removed = [], {}, [], []

    def run(self, args):
        name = args[args.index('--name') + 1]
        self.runs.append(args)
        self.states[name] = dict(Running=True, ExitCode=0)
        return name + '-id'

    def state(self, name):
        return self.states.get(name)

    def logs(self, name, tail=None):
        return 'log line\n'

    def stop(self, name, grace=30):
        self.stopped.append(name)

    def remove(self, name):
        self.removed.append(name)
        self.states.pop(name, None)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.now = [1_760_000_000.0]
        self.docker = FakeDocker()
        self.controller = self.make()

    def make(self):
        return Controller(data_root=self.root, git=FakeGit(), docker=self.docker, image='img:test',
                          source_ref='feature/x', max_cpu_jobs=1, clock=lambda: self.now[0])

    def submit(self, entrypoint='train_dqn', **extra):
        config = YAML if entrypoint == 'train_dqn' else {'checkpoints': ['a' * 64], 'opponents': []}
        extra.setdefault('calibrate', False)  # calibration has its own tests below
        return self.controller.submit(dict(entrypoint=entrypoint, config=config, **extra))

    def finish(self, job, code=0):
        self.docker.states[job['container']] = dict(Running=False, ExitCode=code)

    def test_submission_is_validated_and_pinned_to_a_commit(self):
        job = self.submit(name='smoke-1')
        self.assertEqual((job['status'], job['spec']['source']['commit']), ('queued', COMMIT))
        self.assertTrue(job['spec']['resources']['gpu'])
        for bad in (dict(entrypoint='rm -rf', config=YAML), dict(entrypoint='train_dqn', config='- a list'),
                    dict(entrypoint='train_dqn', config=YAML, name='../x'),
                    dict(entrypoint='train_dqn', config=YAML, source='unknown'),
                    dict(entrypoint='train_dqn', config=YAML, resources={'cpus': 99})):
            with self.assertRaises(ValueError):
                self.controller.submit(bad)
        rows = self.controller.entrypoints()['entrypoints']
        self.assertEqual(rows['train_dqn']['templates'], ['smoke.yaml'])
        self.assertEqual(rows['train_cnn_experiment']['templates'], ['cnn_x/01-arm.json'])
        self.assertEqual(self.controller.template('train_cnn_experiment', 'cnn_x/01-arm.json'), '{"training": {}}')
        with self.assertRaises(KeyError):
            self.controller.template('train_cnn_experiment', 'cnn_x/../../x.json')
        self.assertEqual(self.controller.template('train_dqn', 'smoke.yaml'), YAML)
        with self.assertRaises(KeyError):
            self.controller.template('train_dqn', '../secret.yaml')

    def test_one_gpu_job_at_a_time_and_bounded_cpu_jobs(self):
        first, second = self.submit(), self.submit()
        cpu1, cpu2 = self.submit('evaluate_checkpoints'), self.submit('evaluate_checkpoints')
        self.controller.tick()
        status = {j['id']: j['status'] for j in self.controller.store.listing()}
        self.assertEqual([status[j['id']] for j in (first, second, cpu1, cpu2)], ['running', 'queued', 'running', 'queued'])
        args = self.docker.runs[0]
        self.assertIn('nvidia.com/gpu=all', args)
        self.assertIn('none', args)  # --network none
        self.assertIn('USER=quoridor-job', args)
        self.assertIn('--init', args)
        self.assertIn(f'QUORIDOR_SOURCE_COMMIT={COMMIT}', args)
        self.assertIn(f'{self.root / "jobs" / "runs" / first["id"]}:/job/run:rw', args)
        self.assertNotIn('nvidia.com/gpu=all', self.docker.runs[1])
        spec = json.loads((self.root / 'jobs' / first['id'] / 'job.json').read_text())
        self.assertEqual((spec['run_dir'], spec['source']['commit']), ('/job/run', COMMIT))
        self.finish(self.controller.store.get(first['id']), 1)
        self.controller.tick()
        self.assertEqual(self.controller.store.get(first['id'])['status'], 'failed')
        self.assertEqual(self.controller.store.get(second['id'])['status'], 'running')

    def status(self, *jobs):
        return [self.controller.store.get(j['id'])['status'] for j in jobs]

    def test_higher_priority_starts_first_and_queued_jobs_can_be_reprioritised(self):
        running = self.submit()
        self.controller.tick()
        low, normal, high = self.submit(priority=-3), self.submit(), self.submit(priority=5)
        self.assertEqual((low['priority'], normal['priority'], high['priority']), (-3, 0, 5))
        for bad in (11, -11, 1.5, True, '2'):
            with self.assertRaises(ValueError):
                self.submit(priority=bad)
        self.controller.set_priority(low['id'], 9)  # now above high
        with self.assertRaises(ValueError):
            self.controller.set_priority(running['id'], 1)  # started Jobs are never reordered or preempted
        self.finish(self.controller.store.get(running['id']))
        self.controller.tick()
        self.assertEqual(self.status(low, normal, high), ['running', 'queued', 'queued'])
        self.finish(self.controller.store.get(low['id']))
        self.controller.tick()
        self.assertEqual(self.status(normal, high), ['queued', 'running'])

    def test_prerequisites_gate_the_start_and_a_broken_chain_is_cancelled(self):
        train = self.submit()
        with self.assertRaises(ValueError):
            self.submit('evaluate_checkpoints', after=['job-missing'])
        evaluate = self.submit('evaluate_checkpoints', after=[train['id'], train['id']])
        self.assertEqual(evaluate['spec']['after'], [train['id']])
        later = self.submit('evaluate_checkpoints', after=[evaluate['id']])
        self.controller.tick()
        # The CPU slot is free, but the evaluation waits for its training Job.
        self.assertEqual(self.status(train, evaluate, later), ['running', 'queued', 'queued'])
        self.assertEqual(self.controller.detail(evaluate['id'])['waiting_on'], [dict(id=train['id'], status='running')])
        self.finish(self.controller.store.get(train['id']))
        self.controller.tick()
        self.assertEqual(self.status(evaluate, later), ['running', 'queued'])
        self.finish(self.controller.store.get(evaluate['id']), 1)
        self.controller.tick()
        self.controller.tick()
        self.assertEqual(self.status(evaluate, later), ['failed', 'cancelled'])
        self.assertEqual(self.controller.store.get(later['id'])['error'], f"prerequisite {evaluate['id']} failed")
        with self.assertRaises(ValueError):
            self.submit('evaluate_checkpoints', after=[evaluate['id']])
        self.assertEqual(len(self.docker.runs), 2)  # the cancelled dependent never started

    def test_cancelled_prerequisite_cancels_waiting_dependents(self):
        first = self.submit()
        waiting = self.submit('evaluate_checkpoints', after=[first['id']], priority=4)
        self.controller.cancel(first['id'])
        self.controller.tick()
        self.assertEqual(self.controller.store.get(waiting['id'])['error'], f"prerequisite {first['id']} cancelled")

    def test_success_registers_verified_checkpoints_into_discoverable_catalog(self):
        job = self.submit(name='smoke')
        self.controller.tick()
        run = self.root / 'jobs' / 'runs' / job['id']
        (run / 'checkpoints').mkdir()
        (run / 'metrics.jsonl').write_text('')
        data = b'weights'
        (run / 'checkpoints' / 'ep00010.pt').write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        (run / 'manifest.json').write_text(json.dumps(dict(checkpoints=[dict(
            file='checkpoints/ep00010.pt', sha256=sha, output_semantics='q_values', metadata={'action_count': 209})])))
        self.finish(self.controller.store.get(job['id']))
        self.controller.tick()
        done = self.controller.store.get(job['id'])
        self.assertEqual((done['status'], done['registered']), ('succeeded', [sha]))
        self.assertEqual((self.root / 'models' / f'{sha}.pt').read_bytes(), data)
        catalog = json.loads((self.root / 'catalog-jobs.json').read_text())
        self.assertEqual(catalog['models'][0]['id'], 'smoke_ep00010')
        self.assertEqual(catalog['models'][0]['training_job'], job['id'])
        self.assertEqual(catalog['models'][0]['run_ref'], dict(source='legacy', run_id=job['id']))
        self.assertIsNone(catalog['models'][0]['experiment'])
        self.assertEqual([j['id'] for j in self.controller.store.listing(experiment='none-such')], [])
        self.assertEqual((self.root / 'jobs' / job['id'] / 'stdout.log').read_text(), 'log line\n')
        self.assertIn(f'qjob-{job["id"]}', self.docker.removed)

    def test_research_metrics_are_flattened_and_diagnoses_exposed(self):
        job = self.submit()
        run = self.root / 'jobs' / 'runs' / job['id']
        (run / 'experiment').mkdir()
        (run / 'experiment' / 'research-metrics.jsonl').write_text(
            json.dumps({'episode': 32, 'totals': {'learner_wins': 6}, 'imitation_ce': 1.38, 'flag': True}) + '\n{"partial')
        (run / 'experiment' / 'diagnoses.json').write_text(json.dumps([{'model_id': 'm', 'games': 50}]))
        metrics = self.controller.metrics(job['id'])
        self.assertEqual(metrics['metric_source'], 'experiment/research-metrics.jsonl')
        self.assertEqual(metrics['metrics'], [{'episode': 32, 'totals.learner_wins': 6, 'imitation_ce': 1.38}])
        self.assertEqual(self.controller.detail(job['id'])['diagnoses'][0]['games'], 50)

    def test_play_diagnosis_is_exposed_when_present(self):
        job = self.submit()
        self.assertIsNone(self.controller.detail(job['id'])['play_diagnosis'])
        run = self.root / 'jobs' / 'runs' / job['id']
        (run / 'play-diagnosis.json').write_text('{"partial')
        self.assertIsNone(self.controller.detail(job['id'])['play_diagnosis'])
        (run / 'play-diagnosis.json').write_text(json.dumps({'version': 1, 'reference': 'minimax_d2'}))
        self.assertEqual(self.controller.detail(job['id'])['play_diagnosis']['reference'], 'minimax_d2')
        self.assertIsNone(self.controller.detail(job['id'])['policy_heldout'])
        (run / 'policy-heldout.json').write_text(json.dumps({'version': 1, 'models': []}))
        self.assertEqual(self.controller.detail(job['id'])['policy_heldout']['models'], [])

    def test_every_cnn_method_metric_file_is_read_and_feeds_the_alerts(self):
        for name in ('az-metrics', 'teacher-metrics', 'distillation-metrics', 'demo-metrics'):
            job = self.submit()
            run = self.root / 'jobs' / 'runs' / job['id']
            (run / 'experiment').mkdir()
            (run / 'experiment' / f'{name}.jsonl').write_text(
                json.dumps({'episode': 8, 'truncation_rate': 0.5, 'repeat_rate': 0.4}) + '\n')
            metrics = self.controller.metrics(job['id'])
            self.assertEqual(metrics['metric_source'], f'experiment/{name}.jsonl')
            self.assertEqual({a['code'] for a in metrics['alerts']}, {'truncation', 'repetition'})

    def test_metrics_resume_from_an_offset_with_alerts_and_no_nan(self):
        job = self.submit()
        run = self.root / 'jobs' / 'runs' / job['id']
        rows = [dict(type='train', episode=i, loss=0.01, truncation_rate=0.6 if i == 3 else 0.0) for i in range(4)]
        (run / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n{"type": "train", "episode": 9, "loss": NaN}\n')
        full = self.controller.metrics(job['id'])
        self.assertEqual((full['offset'], full['total'], len(full['metrics'])), (0, 5, 5))
        self.assertIsNone(full['metrics'][-1]['loss'])
        self.assertEqual([a['code'] for a in full['alerts']], ['non_finite'])
        tail = self.controller.metrics(job['id'], after=3)
        self.assertEqual([r['episode'] for r in tail['metrics']], [3, 9])
        self.assertEqual(self.controller.metrics(job['id'], limit=2)['offset'], 3)

    def test_checkpoints_and_sample_games_are_listed_in_training_order(self):
        job = self.submit()
        run = self.root / 'jobs' / 'runs' / job['id']
        (run / 'checkpoints').mkdir()
        for name in ('ep00100_step900.pt', 'ep00050_step400.pt'):
            (run / 'checkpoints' / name).write_bytes(b'x')
        (run / 'eval_replays.jsonl').write_text(json.dumps(dict(episode=50, opponent_name='greedy', game_length=20,
                                                                replay_path='replays/eval_ep00050_greedy_game0000.json')) + '\n')
        rows = self.controller.detail(job['id'])['checkpoints']
        self.assertEqual([(r['episode'], r['step'], r['sha256']) for r in rows], [(50, 400, None), (100, 900, None)])
        (run / 'manifest.json').write_text(json.dumps(dict(checkpoints=[
            dict(file='checkpoints/ep00100_step900.pt', sha256='e' * 64, metadata=dict(episode_count=100))])))
        self.assertEqual([(r['name'], r['sha256']) for r in self.controller.detail(job['id'])['checkpoints']],
                         [('ep00100_step900.pt', 'e' * 64)])
        self.assertEqual(self.controller.metrics(job['id'])['replays'][0]['game_length'], 20)

    def test_finished_jobs_are_logged_to_mlflow_once(self):
        class FakeMlflow:
            def __init__(self):
                self.calls = []

            def log(self, job, config, train, evaluations):
                self.calls.append((job['id'], config, len(train)))
                return dict(run_id='r-' + job['id'], experiment_id='3', experiment='platform/jobs', metrics=len(train))
        self.controller.mlflow = FakeMlflow()
        job = self.submit()
        (self.root / 'jobs' / 'runs' / job['id'] / 'metrics.jsonl').write_text(json.dumps(dict(type='train', episode=1, loss=0.2)) + '\n')
        self.assertIsNone(self.controller.log_mlflow(job['id']))  # still queued
        self.controller.store.update(job['id'], status='succeeded')
        self.controller.backfill_mlflow()
        self.controller.backfill_mlflow()
        self.assertEqual(self.controller.mlflow.calls, [(job['id'], YAML, 1)])
        self.assertEqual(self.controller.detail(job['id'])['mlflow']['run_id'], 'r-' + job['id'])

    def test_stream_sends_rows_then_ends_for_a_finished_job(self):
        job = self.submit()
        run = self.root / 'jobs' / 'runs' / job['id']
        (run / 'metrics.jsonl').write_text(json.dumps(dict(type='train', episode=1, loss=0.2)) + '\n')
        self.controller.store.update(job['id'], status='succeeded')
        client = TestClient(create_app(self.controller, None, stream_interval=0.01))
        body = client.get(f'/api/v1/jobs/{job["id"]}/stream').text
        update = json.loads(body.split('event: update\ndata: ')[1].split('\n\n')[0])
        self.assertEqual((update['status'], update['offset'], update['metrics'][0]['loss']), ('succeeded', 0, 0.2))
        self.assertTrue(body.rstrip().endswith('event: end\ndata: {}'))
        self.assertEqual(client.get('/api/v1/jobs/job-missing/stream').status_code, 404)

    def test_research_runs_register_without_a_training_run_ref(self):
        job = self.submit('evaluate_checkpoints', experiment='exp-1')
        self.controller.tick()
        run = self.root / 'jobs' / 'runs' / job['id']
        (run / 'experiment' / 'checkpoints').mkdir(parents=True)
        (run / 'experiment' / 'checkpoints' / 'ep1.pt').write_bytes(b'r')
        sha = hashlib.sha256(b'r').hexdigest()
        (run / 'manifest.json').write_text(json.dumps(dict(checkpoints=[dict(file='experiment/checkpoints/ep1.pt', sha256=sha)])))
        self.finish(self.controller.store.get(job['id']))
        self.controller.tick()
        entry = json.loads((self.root / 'catalog-jobs.json').read_text())['models'][0]
        self.assertNotIn('run_ref', entry)
        self.assertEqual((entry['experiment'], entry['training_job']), ('exp-1', job['id']))
        self.assertEqual([j['id'] for j in self.controller.store.listing(experiment='exp-1')], [job['id']])

    def test_complete_arena_result_is_published_and_gate_follows_training(self):
        job = self.submit(name='cand', experiment='exp-2', follow_up={'gate': 'gate-v1'}, priority=2)
        with self.assertRaises(ValueError):
            self.submit('evaluate_checkpoints', follow_up={'gate': 'gate-v1'})
        self.controller.tick()
        run = self.root / 'jobs' / 'runs' / job['id']
        (run / 'checkpoints').mkdir()
        (run / 'checkpoints' / 'ep1.pt').write_bytes(b'g')
        sha = hashlib.sha256(b'g').hexdigest()
        (run / 'manifest.json').write_text(json.dumps(dict(checkpoints=[dict(file='checkpoints/ep1.pt', sha256=sha)])))
        self.finish(self.controller.store.get(job['id']))
        self.controller.tick()
        gate = next(j for j in self.controller.store.listing() if j['entrypoint'] == 'run_arena_matrix')
        self.assertEqual((gate['name'], gate['experiment'], gate['spec']['source']['commit']), ('cand-gate', 'exp-2', COMMIT))
        self.assertEqual(json.loads(gate['spec']['config'])['candidates'], [sha])
        self.assertEqual(gate['priority'], 2)
        self.assertEqual((gate['spec']['parent'], self.controller.store.get(job['id'])['follow_ups']),
                         (dict(id=job['id'], step='arena:gate-v1'), [dict(step='arena:gate-v1', id=gate['id'])]))
        self.assertEqual(job['spec']['on_success'], ['arena:gate-v1'])  # the legacy follow_up is stored as a step
        arena = self.root / 'jobs' / 'runs' / gate['id'] / 'arena'
        (arena / 'blocks').mkdir(parents=True)
        (arena / 'report.json').write_text(json.dumps(dict(status='complete')))
        (arena / '.lock').write_text('')
        self.finish(self.controller.store.get(gate['id']))
        self.controller.tick()
        published = self.root / 'arena' / gate['id']
        self.assertTrue((published / 'report.json').exists())
        self.assertFalse((published / '.lock').exists())
        self.assertEqual(self.controller.detail(gate['id'])['season'], gate['id'])
        self.assertIsNone(self.controller.detail(job['id'])['season'])

    def train_to_success(self, job, data=b'g'):
        self.controller.tick()
        run = self.root / 'jobs' / 'runs' / job['id']
        (run / 'checkpoints').mkdir()
        sha = None
        if data is not None:
            (run / 'checkpoints' / 'ep1.pt').write_bytes(data)
            sha = hashlib.sha256(data).hexdigest()
            (run / 'manifest.json').write_text(json.dumps(dict(checkpoints=[dict(file='checkpoints/ep1.pt', sha256=sha)])))
        self.finish(self.controller.store.get(job['id']))
        self.controller.tick()
        return sha

    def test_on_success_steps_are_validated_at_submission(self):
        for bad in (['arena:gate-v9'], ['arena:../x'], ['register_checkpoints'], ['promote'], ['diagnose:extra'],
                    ['diagnose', 'evaluate', 'arena:gate-v1', 'arena:a', 'arena:b', 'arena:c']):
            with self.assertRaises(ValueError, msg=bad):
                self.submit(on_success=bad)
        with self.assertRaises(ValueError):
            self.submit('evaluate_checkpoints', on_success=['diagnose'])  # nothing is registered by an evaluation
        with self.assertRaises(ValueError):
            self.submit(follow_up={'season': 'x'})
        job = self.submit(on_success=['diagnose', 'diagnose', 'arena:gate-v1'], follow_up={'gate': 'gate-v1'})
        self.assertEqual(job['spec']['on_success'], ['diagnose', 'arena:gate-v1'])
        self.assertNotIn('on_success', self.submit()['spec'])

    def test_every_on_success_step_runs_on_the_final_checkpoint(self):
        job = self.submit(name='cand', experiment='exp-3', priority=-2, on_success=['diagnose', 'evaluate', 'arena:gate-v1'])
        sha = self.train_to_success(job)
        follow_ups = self.controller.store.get(job['id'])['follow_ups']
        self.assertEqual([f['step'] for f in follow_ups], ['diagnose', 'evaluate', 'arena:gate-v1'])
        children = {f['step']: self.controller.store.get(f['id']) for f in follow_ups}
        self.assertEqual({k: c['entrypoint'] for k, c in children.items()},
                         dict(diagnose='diagnose_checkpoint', evaluate='evaluate_checkpoints', **{'arena:gate-v1': 'run_arena_matrix'}))
        diagnose = json.loads(children['diagnose']['spec']['config'])
        self.assertEqual((diagnose['checkpoints'], diagnose['probe_suites']), ([sha], ['immediate-win/v1', 'must-block/v1']))
        self.assertEqual(json.loads(children['evaluate']['spec']['config'])['checkpoints'], [sha])
        for step, child in children.items():
            self.assertEqual((child['experiment'], child['priority'], child['spec']['source']['commit'], child['spec']['parent']),
                             ('exp-3', -2, COMMIT, dict(id=job['id'], step=step)))
            self.assertNotIn('on_success', child['spec'])  # steps do not chain further
        self.assertEqual(children['diagnose']['name'], 'cand-diagnose')
        self.assertEqual(self.controller.detail(job['id'])['follow_ups'], follow_ups)

    def test_training_jobs_are_calibrated_by_default(self):
        job = self.submit(name='cand', experiment='exp-4', priority=3, calibrate=True, on_success=['diagnose'])
        self.assertTrue(job['spec']['calibrate'])
        default, opted_out = self.controller.submit(dict(entrypoint='train_dqn', config=YAML)), self.submit()
        self.assertEqual((default['spec'].get('calibrate'), opted_out['spec'].get('calibrate')), (True, None))
        for other in (default, opted_out):
            self.controller.cancel(other['id'])
        self.assertNotIn('calibrate', self.submit('evaluate_checkpoints', calibrate=True)['spec'])  # only training Jobs
        sha = self.train_to_success(job)
        follow_ups = self.controller.store.get(job['id'])['follow_ups']
        self.assertEqual([f['step'] for f in follow_ups], ['diagnose', 'calibrate'])
        child = self.controller.store.get(follow_ups[1]['id'])
        config = json.loads(child['spec']['config'])
        self.assertEqual((child['entrypoint'], child['name'], child['experiment'], child['priority']), ('run_arena_matrix', 'cand-calib', 'exp-4', 3))
        self.assertEqual(config, dict(candidates=[sha], names={sha: 'cand'}, gate='calib-v1', workers=8, calibrate=True, games_per_worker=16))
        self.assertEqual((child['spec']['resources']['cpus'], child['spec']['resources']['gpu']), (8, False))
        self.assertEqual(child['spec']['parent'], dict(id=job['id'], step='calibrate'))
        self.assertNotIn('calibrate', child['spec'])
        empty = self.submit(calibrate=True)
        self.train_to_success(empty, data=None)
        self.assertEqual(self.controller.store.get(empty['id'])['follow_ups'], [dict(step='calibrate', error='no registered checkpoint')])

    def test_on_success_is_skipped_without_success_or_checkpoint(self):
        failed = self.submit(on_success=['diagnose'])
        self.controller.tick()
        self.finish(self.controller.store.get(failed['id']), code=1)
        self.controller.tick()
        self.assertEqual(self.controller.store.get(failed['id'])['follow_ups'], [])
        empty = self.submit(on_success=['diagnose'])
        self.train_to_success(empty, data=None)
        record = self.controller.store.get(empty['id'])
        self.assertEqual((record['status'], record['follow_ups']), ('succeeded', [dict(step='diagnose', error='no registered checkpoint')]))
        self.assertEqual([j['entrypoint'] for j in self.controller.store.listing()].count('diagnose_checkpoint'), 0)

    def test_a_step_that_cannot_be_queued_does_not_fail_the_parent(self):
        job = self.submit(on_success=['evaluate', 'diagnose'])
        submit = self.controller.submit

        def flaky(payload):
            if payload['entrypoint'] == 'evaluate_checkpoints':
                raise ValueError('source commit is gone')
            return submit(payload)
        self.controller.submit = flaky
        self.train_to_success(job)
        record = self.controller.store.get(job['id'])
        self.assertEqual(record['status'], 'succeeded')
        self.assertEqual(record['follow_ups'][0], dict(step='evaluate', error='source commit is gone'))
        self.assertEqual(record['follow_ups'][1]['step'], 'diagnose')

    def test_holdout_seeds_are_used_once_and_the_dataset_is_shown(self):
        keys = {'training_state_keys': '/data/keys.json'}
        first = self.controller.submit(dict(entrypoint='collect_holdout', config=dict(keys, seed=11)))
        self.assertFalse(first['spec']['resources']['gpu'])
        for bad in (dict(keys, seed=11), dict(keys, seed=None), dict(keys, seed=True)):
            with self.assertRaises(ValueError, msg=bad):
                self.controller.submit(dict(entrypoint='collect_holdout', config=bad))
        with self.assertRaises(ValueError):
            self.controller.submit(dict(entrypoint='collect_holdout', config=dict(keys, seed=12), on_success=['diagnose']))
        self.controller.cancel(first['id'])
        again = self.controller.submit(dict(entrypoint='collect_holdout', config=dict(keys, seed=11)))  # the cancelled one produced nothing
        self.controller.tick()
        run = self.root / 'jobs' / 'runs' / again['id']
        (run / 'dataset.json').write_text(json.dumps(dict(file='heldout/heldout.pt', sha256='d' * 64, metadata=dict(validation_positions=5))))
        self.finish(self.controller.store.get(again['id']))
        self.controller.tick()
        detail = self.controller.detail(again['id'])
        self.assertEqual((detail['status'], detail['registered'], detail['dataset']['sha256']), ('succeeded', [], 'd' * 64))
        self.assertIsNone(self.controller.detail(first['id'])['dataset'])
        self.assertEqual(detail['dataset']['path'], str(run / 'heldout' / 'heldout.pt'))

    def collected_holdout(self, seed=21):
        job = self.controller.submit(dict(entrypoint='collect_holdout', config=dict(training_state_keys='/data/k.json', seed=seed)))
        self.controller.tick()
        run = self.root / 'jobs' / 'runs' / job['id']
        (run / 'dataset.json').write_text(json.dumps(dict(file='heldout/heldout.pt', sha256='e' * 64, metadata={})))
        self.finish(self.controller.store.get(job['id']))
        self.controller.tick()
        return job, run

    def test_holdout_step_evaluates_the_final_checkpoint_on_a_collected_dataset(self):
        with self.assertRaises(ValueError):
            self.submit(on_success=['holdout:job-missing'])
        collect, collect_run = self.collected_holdout()
        job = self.submit(name='cand', on_success=[f"holdout:{collect['id']}"])
        sha = self.train_to_success(job)
        follow = self.controller.store.get(job['id'])['follow_ups'][0]
        child = self.controller.store.get(follow['id'])
        self.assertEqual(child['entrypoint'], 'evaluate_holdout')
        self.assertEqual(json.loads(child['spec']['config']),
                         dict(checkpoints=[sha], dataset=str(collect_run / 'heldout' / 'heldout.pt'), dataset_sha256='e' * 64))
        self.controller.tick()
        run = self.root / 'jobs' / 'runs' / child['id']
        (run / 'holdout.json').write_text(json.dumps([dict(sha256=sha, dataset_sha256='e' * 64, strict_action_agreement=0.5)]))
        self.finish(self.controller.store.get(child['id']))
        self.controller.tick()
        detail = self.controller.detail(child['id'])
        self.assertEqual((detail['holdout'][0]['strict_action_agreement'], detail['holdout_uses']), (0.5, [child['id']]))
        self.assertEqual(self.controller.detail(collect['id'])['holdout_uses'], [child['id']])

    def test_tampered_checkpoint_fails_registration(self):
        job = self.submit()
        self.controller.tick()
        run = self.root / 'jobs' / 'runs' / job['id']
        (run / 'checkpoints').mkdir()
        (run / 'checkpoints' / 'a.pt').write_bytes(b'x')
        (run / 'manifest.json').write_text(json.dumps(dict(checkpoints=[dict(file='checkpoints/a.pt', sha256='0' * 64)])))
        self.finish(self.controller.store.get(job['id']))
        self.controller.tick()
        self.assertIn('registration failed', self.controller.store.get(job['id'])['error'])
        self.assertFalse((self.root / 'catalog-jobs.json').exists())

    def test_cancel_queued_and_running(self):
        queued = self.submit('evaluate_checkpoints')
        self.assertEqual(self.controller.cancel(queued['id'])['status'], 'cancelled')
        running = self.submit()
        self.controller.tick()
        self.controller.cancel(running['id'])
        self.finish(self.controller.store.get(running['id']), 137)
        self.controller.tick()
        self.assertEqual(self.controller.store.get(running['id'])['status'], 'cancelled')

    def test_cancelled_training_registers_the_checkpoints_it_saved(self):
        job = self.submit(name='stopped', experiment='exp-c', on_success=['diagnose'])
        self.controller.tick()
        self.controller.cancel(job['id'])
        run = self.root / 'jobs' / 'runs' / job['id']
        (run / 'checkpoints').mkdir()
        (run / 'checkpoints' / 'ep1.pt').write_bytes(b'i')
        sha = hashlib.sha256(b'i').hexdigest()
        (run / 'manifest.json').write_text(json.dumps(dict(interrupted=True, skipped=[], checkpoints=[dict(file='checkpoints/ep1.pt', sha256=sha)])))
        self.finish(self.controller.store.get(job['id']), 143)
        self.controller.tick()
        record = self.controller.store.get(job['id'])
        self.assertEqual((record['status'], record['registered'], record['follow_ups']), ('cancelled', [sha], []))
        self.assertTrue((self.root / 'models' / f'{sha}.pt').exists())
        entry = json.loads((self.root / 'catalog-jobs.json').read_text())['models'][0]
        self.assertEqual((entry['sha256'], entry['interrupted'], entry['training_job']), (sha, True, job['id']))
        self.assertIn('cancelled', entry['selection_reason'])
        self.assertEqual([j['entrypoint'] for j in self.controller.store.listing()].count('diagnose_checkpoint'), 0)

    def test_cancelled_job_without_or_with_a_bad_manifest(self):
        plain = self.submit()
        self.controller.tick()
        self.controller.cancel(plain['id'])
        self.finish(self.controller.store.get(plain['id']), 143)
        bad = self.submit()
        self.controller.tick()
        self.controller.tick()
        self.controller.cancel(bad['id'])
        run = self.root / 'jobs' / 'runs' / bad['id']
        (run / 'checkpoints').mkdir()
        (run / 'checkpoints' / 'ep1.pt').write_bytes(b'x')
        (run / 'manifest.json').write_text(json.dumps(dict(interrupted=True, checkpoints=[dict(file='checkpoints/ep1.pt', sha256='0' * 64)])))
        self.controller.tick()
        self.assertEqual(self.controller.store.get(plain['id'])['registered'], [])
        self.finish(self.controller.store.get(bad['id']), 143)
        self.controller.tick()
        record = self.controller.store.get(bad['id'])
        self.assertEqual((record['status'], record['registered']), ('cancelled', []))
        self.assertIn('saved checkpoints not registered', record['error'])

    def test_restart_reconciles_running_lost_and_interrupted_jobs(self):
        alive, lost = self.submit(), self.submit('evaluate_checkpoints')
        self.controller.tick()
        self.docker.states.pop(f'qjob-{lost["id"]}')
        interrupted = self.submit('evaluate_checkpoints')
        self.controller.store.update(interrupted['id'], status='preparing')
        restarted = self.make()
        restarted.tick()
        self.assertEqual(restarted.store.get(alive['id'])['status'], 'running')
        self.assertEqual(restarted.store.get(lost['id'])['error'], 'container lost')
        self.assertEqual(restarted.store.get(interrupted['id'])['error'], 'controller restarted during preparation')

    def test_timeout_stops_the_container(self):
        job = self.submit(resources={'timeout_h': 0.1})
        self.controller.tick()
        self.now[0] += 0.1 * 3600 + 1
        self.controller.tick()
        self.assertEqual(self.controller.store.get(job['id'])['error'], 'timeout')

    def test_http_writes_need_the_platform_token(self):
        token = self.root / 'token'
        client = TestClient(create_app(self.controller, None))
        self.assertEqual(client.post('/api/v1/jobs', json=dict(entrypoint='train_dqn', config=YAML)).status_code, 403)
        token.write_text('secret\n')
        client = TestClient(create_app(self.controller, str(token)))
        body = dict(entrypoint='train_dqn', config=YAML)
        self.assertEqual(client.post('/api/v1/jobs', json=body, headers={'X-Platform-Token': 'wrong'}).status_code, 401)
        created = client.post('/api/v1/jobs', json=body, headers={'X-Platform-Token': 'secret'}).json()
        self.assertEqual(client.get('/api/v1/jobs').json()['counts']['queued'], 1)
        self.assertEqual(client.get(f'/api/v1/jobs/{created["id"]}').json()['run_id'], created['id'])
        self.assertEqual(client.get('/api/v1/jobs/job-missing').status_code, 404)
        self.assertEqual(client.post(f'/api/v1/jobs/{created["id"]}/cancel').status_code, 401)
        self.assertEqual(client.post(f'/api/v1/jobs/{created["id"]}/priority', json={'priority': 3}).status_code, 401)
        headers = {'X-Platform-Token': 'secret'}
        self.assertEqual(client.post(f'/api/v1/jobs/{created["id"]}/priority', json={'priority': 11}, headers=headers).status_code, 422)
        self.assertEqual(client.post(f'/api/v1/jobs/{created["id"]}/priority', json={'priority': 3}, headers=headers).json()['priority'], 3)
        steps = client.post('/api/v1/jobs', json=dict(body, on_success=['diagnose']), headers=headers)
        self.assertEqual(steps.json()['spec']['on_success'], ['diagnose'])
        self.assertEqual(client.post('/api/v1/jobs', json=dict(body, on_success=['promote']), headers=headers).status_code, 422)
        self.assertEqual(client.post('/api/v1/jobs', json=dict(body, _parent={'id': 'x'}), headers=headers).status_code, 422)
        follower = client.post('/api/v1/jobs', json=dict(body, after=[created['id']]), headers=headers).json()
        listed = {j['id']: j for j in client.get('/api/v1/jobs').json()['jobs']}
        self.assertEqual(listed[follower['id']]['waiting_on'], [dict(id=created['id'], status='queued')])
        self.assertEqual(listed[created['id']]['waiting_on'], [])


if __name__ == '__main__':
    unittest.main()
