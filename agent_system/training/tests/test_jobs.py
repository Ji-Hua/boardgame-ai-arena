"""In-container Job entrypoints: script loading, manifests and validation (CPU only)."""
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import torch

from agent_system.training import jobs

ROOT = Path(__file__).resolve().parents[3]


class JobEntrypointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run_dir = Path(self.tmp.name)

    def test_metadata_is_complete_for_every_runner(self):
        self.assertEqual(set(jobs.ENTRYPOINTS), set(jobs.RUNNERS))
        for meta in jobs.ENTRYPOINTS.values():
            self.assertIn(meta['format'], ('yaml', 'json'))

    def test_train_script_loads_as_a_module(self):
        script = jobs.load_train_script(str(ROOT / 'scripts' / 'train_dqn.py'))
        cfg = script.TrainConfig(eval_games=3, eval_max_steps=50, seed=1)
        self.assertEqual((cfg.eval_games, cfg.seed), (3, 1))
        self.assertTrue(callable(script.run_evaluation))

    def test_window_metrics_summarise_recent_behaviour(self):
        script = jobs.load_train_script(str(ROOT / 'scripts' / 'train_dqn.py'))
        result = script.TrainResult(config=script.TrainConfig(), total_episodes=4)
        result.episode_outcomes = ['win', 'loss', 'truncated', 'truncated']
        result.episode_lengths = [30, 40, 401, 400]
        result.episode_learner_moves = [15, 20, 200, 200]
        result.episode_wall_moves = [5, 0, 10, 10]
        result.episode_repeated_positions = [0, 0, 100, 60]
        result.recent_grad_norm = [1.0, 3.0]
        row = script._window_metrics(result, 2, 8.0)
        self.assertEqual((row['win_rate'], row['truncation_rate'], row['wall_ratio'], row['repeat_rate']), (0.0, 1.0, 0.05, 0.4))
        self.assertEqual((row['max_episode_length'], row['grad_norm'], row['episodes_per_s'], row['q_mean']), (401, 2.0, 0.5, None))

    def test_manifest_lists_checkpoint_sha_and_metadata(self):
        (self.run_dir / 'checkpoints').mkdir()
        torch.save(dict(observation_version='dqn_obs_v1', action_count=209, model_config=dict(obs_size=292), extra=1),
                   self.run_dir / 'checkpoints' / 'ep00001.pt')
        rows = jobs.write_manifest(self.run_dir, 'q_values')
        saved = json.loads((self.run_dir / 'manifest.json').read_text())['checkpoints']
        self.assertEqual(rows, saved)
        self.assertEqual(saved[0]['sha256'], jobs.sha256(self.run_dir / 'checkpoints' / 'ep00001.pt'))
        self.assertEqual(saved[0]['metadata']['action_count'], 209)
        self.assertNotIn('extra', saved[0]['metadata'])

    def test_manifest_semantics_prefer_diagnosis_then_algorithm(self):
        (self.run_dir / 'experiment' / 'checkpoints').mkdir(parents=True)
        for name, algorithm in (('a.pt', 'ppo_imitation'), ('b.pt', 'double_dqn'), ('c.pt', None)):
            torch.save(dict(model_config=dict(algorithm=algorithm)), self.run_dir / 'experiment' / 'checkpoints' / name)
        directory = self.run_dir / 'experiment' / 'checkpoints'
        known = {jobs.sha256(directory / 'c.pt'): 'policy_logits'}
        rows = jobs.write_manifest(self.run_dir, None, directory, known)
        self.assertEqual([r['file'] for r in rows], ['experiment/checkpoints/a.pt', 'experiment/checkpoints/b.pt', 'experiment/checkpoints/c.pt'])
        self.assertEqual([r['output_semantics'] for r in rows], ['policy_logits', 'q_values', 'policy_logits'])

    def test_gate_roster_pairs_each_candidate_with_every_gate_opponent(self):
        import os
        cwd = os.getcwd()
        os.chdir(ROOT)
        self.addCleanup(os.chdir, cwd)
        roster, gate = jobs.gate_roster({'candidates': ['a' * 64, 'a' * 64, 'b' * 64], 'names': {'a' * 64: 'repro-A'}}, '/data')
        ids = [a['id'] for a in roster['agents']]
        self.assertEqual(ids[:2], ['repro-A', 'cand-bbbbbbbbbbbb'])
        self.assertEqual(len(roster['matchups']), 2 * len(gate['agents']))
        self.assertEqual(roster['agents'][0]['algo']['params'], dict(checkpoint='/data/models/' + 'a' * 64 + '.pt', sha256='a' * 64, device='cpu'))
        for bad in ({'candidates': []}, {'candidates': ['a' * 64], 'names': {'a' * 64: 'greedy'}}, {'candidates': ['a' * 64], 'gate': '../x'}):
            with self.assertRaises(ValueError):
                jobs.gate_roster(bad, '/data')

    def test_gate_v2_candidates_may_search_with_several_budgets(self):
        import os
        cwd = os.getcwd()
        os.chdir(ROOT)
        self.addCleanup(os.chdir, cwd)
        a = 'a' * 64
        roster, gate = jobs.gate_roster({'gate': 'gate-v2', 'names': {a: 'az'}, 'candidates': [
            a, {'sha256': a, 'search': {'simulations': 50}}, {'sha256': a, 'search': {'simulations': 200, 'c_puct': 2}},
            {'sha256': a, 'search': {'simulations': 50}}]}, '/data')
        self.assertEqual((gate['id'], gate['pairs'], len(gate['book_sha256'])), ('gate-v2', 200, 64))
        agents = roster['agents'][:3]
        self.assertEqual([x['id'] for x in agents], ['az', 'cand-aaaaaaaaaaaa-mcts50', 'cand-aaaaaaaaaaaa-mcts200'])
        self.assertEqual([x['algo']['type'] for x in agents], ['dqn', 'mcts', 'mcts'])
        self.assertEqual(agents[2]['algo']['params'], dict(checkpoint=f'/data/models/{a}.pt', sha256=a, device='cpu', c_puct=2.0, simulations=200))
        self.assertEqual(len(roster['matchups']), 3 * len(gate['agents']))
        for bad in ({'sha256': a, 'search': {}}, {'sha256': a, 'search': {'simulations': 0}}, {'sha256': a, 'search': {'simulations': 10.5}},
                    {'sha256': a, 'search': {'simulations': 10, 'temperature': 1}}, {'sha256': 'abc'}, {'sha256': a, 'extra': 1}):
            with self.assertRaises(ValueError, msg=bad):
                jobs.gate_roster({'gate': 'gate-v2', 'candidates': [bad]}, '/data')

    def test_gate_v2_search_candidates_may_use_a_path_value(self):
        import os
        cwd = os.getcwd()
        os.chdir(ROOT)
        self.addCleanup(os.chdir, cwd)
        a = 'a' * 64
        roster, gate = jobs.gate_roster({'gate': 'gate-v2', 'candidates': [
            {'sha256': a, 'search': {'simulations': 50, 'value': 'network'}},
            {'sha256': a, 'search': {'simulations': 50}},
            {'sha256': a, 'search': {'simulations': 50, 'value': 'path-v1'}},
            {'sha256': a, 'name': 'A-path-mcts200', 'search': {'simulations': 200, 'value': 'path-v1'}}]}, '/data')
        agents = roster['agents'][:3]
        self.assertEqual([x['id'] for x in agents], ['cand-aaaaaaaaaaaa-mcts50', 'cand-aaaaaaaaaaaa-mcts50-path-v1', 'A-path-mcts200'])
        self.assertNotIn('value', agents[0]['algo']['params'])
        self.assertEqual(agents[2]['algo']['params'], dict(checkpoint=f'/data/models/{a}.pt', sha256=a, device='cpu',
                                                           simulations=200, value='path-v1'))
        for bad in ({'sha256': a, 'search': {'simulations': 50, 'value': 'path-v0'}},
                    {'sha256': a, 'search': {'simulations': 50, 'value': 1}}):
            with self.assertRaises(ValueError, msg=bad):
                jobs.gate_roster({'gate': 'gate-v2', 'candidates': [bad]}, '/data')

    def test_gate_v3_reuses_the_gate_v2_book_and_adds_a_tie_randomised_d2(self):
        import os
        cwd = os.getcwd()
        os.chdir(ROOT)
        self.addCleanup(os.chdir, cwd)
        from agent_system.evaluation.arena.books import load_gate
        v2, v3 = load_gate('gate-v2'), load_gate('gate-v3')
        for key in ('book', 'book_sha256', 'book_recipe', 'pairs', 'seed', 'max_plies'):
            self.assertEqual(v3[key], v2[key], key)
        ids = [a['id'] for a in v3['agents']]
        self.assertEqual(ids, ['random_legal', 'greedy', 'minimax_d2', 'minimax_d2_ties', 'frozen_d2_policy'])
        ties = v3['agents'][3]
        self.assertFalse(ties['deterministic'])
        self.assertEqual((ties['algo']['params'], ties['policy']), ({'depth': 2, 'exact_ties': True}, {'type': 'top_ties', 'same_kind': True}))
        for opponent in v3['agents']:
            if opponent['id'] in ('greedy', 'minimax_d2', 'frozen_d2_policy'):
                self.assertEqual(opponent, next(a for a in v2['agents'] if a['id'] == opponent['id']))
        self.assertTrue(set(v3['primary_opponents']) <= set(ids))
        roster, gate = jobs.gate_roster({'gate': 'gate-v3', 'candidates': ['a' * 64]}, '/data')
        self.assertEqual(len(roster['matchups']), len(ids))
        self.assertEqual(jobs.ENTRYPOINTS['run_arena_matrix']['template']['gate'], 'gate-v3')
        # gate-v3-d3 replays every gate-v3 game (same book and seed; block seeds bind only agents and opening).
        d3 = load_gate('gate-v3-d3')
        for key in ('book', 'book_sha256', 'book_recipe', 'pairs', 'seed', 'max_plies', 'primary_opponents'):
            self.assertEqual(d3[key], v3[key], key)
        self.assertEqual(d3['agents'][:len(v3['agents'])], v3['agents'])
        self.assertEqual([(a['id'], a['algo'], a['deterministic']) for a in d3['agents'][len(v3['agents']):]],
                         [('minimax_d3', {'type': 'minimax', 'params': {'depth': 3}}, True)])

    def test_gumbel_search_candidates_and_the_d2_d3_gates(self):
        from agent_system.evaluation.arena.books import load_gate
        a = 'a' * 64
        roster, gate = jobs.gate_roster({'gate': 'gate-v3-d2d3', 'candidates': [
            {'sha256': a, 'search': {'simulations': 100}},
            {'sha256': a, 'search': {'simulations': 100, 'algorithm': 'gumbel'}},
            {'sha256': a, 'name': 'g-noiseless', 'search': {'simulations': 100, 'algorithm': 'gumbel', 'max_considered': 8, 'gumbel_scale': 0}},
            {'sha256': a, 'search': {'simulations': 100, 'algorithm': 'puct'}}]}, '/data')
        cands = roster['agents'][:3]
        self.assertEqual([c['id'] for c in cands], [f'cand-{a[:12]}-mcts100', f'cand-{a[:12]}-gumbel100', 'g-noiseless'])
        self.assertEqual(cands[1]['algo']['params']['algorithm'], 'gumbel')
        self.assertEqual(cands[2]['algo']['params']['gumbel_scale'], 0.0)
        self.assertNotIn('algorithm', cands[0]['algo']['params'])  # PUCT keeps its historical identity
        self.assertEqual(len(roster['agents']), 3 + 2)  # explicit puct deduplicates with the default
        for bad in ({'simulations': 50, 'algorithm': 'alphago'}, {'simulations': 50, 'max_considered': 8},
                    {'simulations': 50, 'algorithm': 'gumbel', 'c_puct': 2}, {'simulations': 50, 'algorithm': 'gumbel', 'max_considered': 0},
                    {'simulations': 50, 'algorithm': 'gumbel', 'gumbel_scale': -1}):
            with self.assertRaises(ValueError):
                jobs.gate_roster({'gate': 'gate-v3-d2d3', 'candidates': [{'sha256': a, 'search': bad}]}, '/data')
        d3, d2d3, pilot = load_gate('gate-v3-d3'), load_gate('gate-v3-d2d3'), load_gate('gate-v3-d2d3-pilot')
        for key in ('book', 'book_sha256', 'book_recipe', 'seed', 'max_plies'):
            self.assertEqual(d2d3[key], d3[key], key)
            self.assertEqual(pilot[key], d3[key], key)
        self.assertEqual((d2d3['pairs'], pilot['pairs']), (200, 30))
        expected = [x for x in d3['agents'] if x['id'] in ('minimax_d2', 'minimax_d3')]
        self.assertEqual(d2d3['agents'], expected)
        self.assertEqual(pilot['agents'], expected)

    def test_calibration_fixes_configurations_and_skips_rated_ones(self):
        from unittest import mock
        root = Path(self.tmp.name)
        a, b = 'a' * 64, 'b' * 64
        season = root / 'arena' / 'job-calib'
        season.mkdir(parents=True)
        rated = [dict(id='old-argmax', algo=dict(type='dqn', params=dict(checkpoint='/elsewhere/a.pt', sha256=a, device='cuda'))),
                 dict(id='old-puct100', algo=dict(type='mcts', params=dict(checkpoint='/x', sha256=a, device='cpu', simulations=100)))]
        (season / 'manifest.json').write_text(json.dumps(dict(roster=dict(gate='calib-v1', agents=rated))))
        (season / 'report.json').write_text(json.dumps(dict(status='complete')))
        gate_season = root / 'arena' / 'job-gate'  # a gate season never counts as calibrated
        gate_season.mkdir()
        (gate_season / 'manifest.json').write_text(json.dumps(dict(roster=dict(gate='gate-v3', agents=[
            dict(id='b-argmax', algo=dict(type='dqn', params=dict(sha256=b)))]))))
        (gate_season / 'report.json').write_text(json.dumps(dict(status='complete')))
        with mock.patch.object(jobs, '_searchable', side_effect=lambda path, sha: sha == a):
            roster, gate = jobs.gate_roster({'gate': 'calib-v1', 'calibrate': True, 'candidates': [a, b], 'names': {a: 'Ig'}}, str(root))
        self.assertEqual([x['id'] for x in roster['agents'][:-len(gate['agents'])]], ['Ig-puct400', f'cand-{b[:12]}-argmax'])
        self.assertEqual(roster['skipped'], ['Ig-argmax', 'Ig-puct100'])
        self.assertEqual(roster['agents'][0]['algo']['params']['backend'], 'rust')
        for bad in ({'gate': 'gate-v3', 'calibrate': True, 'candidates': [a]},
                    {'gate': 'calib-v1', 'calibrate': True, 'candidates': [{'sha256': a, 'search': {'simulations': 5}}]}):
            with self.assertRaises(ValueError):
                jobs.gate_roster(bad, str(root))
        events = jobs.Events(self.run_dir)
        with mock.patch.object(jobs, '_searchable', return_value=True), mock.patch.object(jobs, 'sha256', return_value=gate['book_sha256']), \
                mock.patch.object(jobs.subprocess, 'run') as run:
            (season / 'manifest.json').write_text(json.dumps(dict(roster=dict(gate='calib-v1', agents=rated + [
                dict(id='old-puct400', algo=dict(type='mcts', params=dict(sha256=a, simulations=400, backend='rust')))]))))
            job = dict(config={'gate': 'calib-v1', 'calibrate': True, 'candidates': [a]}, data_root=str(root), resources=dict(cpus=8))
            self.assertEqual(jobs.run_arena_matrix(job, self.run_dir, events), [])
        run.assert_not_called()
        logged = [json.loads(line) for line in (self.run_dir / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(logged[-1]['status'], 'skipped')

    def test_search_probe_validates_its_settings(self):
        events = jobs.Events(self.run_dir)
        root = Path(self.tmp.name)
        gate = root / 'jobs' / 'runs' / 'job-gate' / 'arena'
        gate.mkdir(parents=True)
        (gate / 'manifest.json').write_text('{}')
        models = root / 'models'
        models.mkdir()
        (models / 'x.pt').write_bytes(b'model')
        sha = jobs.sha256(models / 'x.pt')
        (models / f'{sha}.pt').write_bytes(b'model')
        base = {'gate_jobs': ['job-gate'], 'agents': ['cand'], 'models': {'m': sha}, 'searches': [{'algorithm': 'none'}]}
        for config in ({**base, 'gate_jobs': ['../x']}, {**base, 'agents': []}, {**base, 'models': {'m': 'b' * 64}},
                       {**base, 'searches': []}, {**base, 'searches': [{'algorithm': 'none', 'simulations': 5}]},
                       {**base, 'searches': [{'algorithm': 'gumbel'}]}, {**base, 'searches': [{'algorithm': 'puct', 'simulations': 0}]},
                       {**base, 'searches': [{'algorithm': 'none'}, {'algorithm': 'none'}]}, {**base, 'positions': 0}):
            with self.assertRaises(ValueError):
                jobs.evaluate_search_probe(dict(config=config, data_root=self.tmp.name, resources={'cpus': 2}), self.run_dir, events)

    def test_gate_book_must_match_the_protocol(self):
        import os
        cwd = os.getcwd()
        os.chdir(ROOT)
        self.addCleanup(os.chdir, cwd)
        job = dict(config={'gate': 'gate-v2', 'candidates': ['a' * 64]}, data_root='/data', resources=dict(cpus=4))
        from unittest import mock
        with mock.patch.object(jobs, 'sha256', return_value='0' * 64), self.assertRaises(ValueError) as caught:
            jobs.run_arena_matrix(job, self.run_dir, jobs.Events(self.run_dir))
        self.assertIn('does not match its protocol', str(caught.exception))

    def test_diagnosis_validates_identities_and_book_location(self):
        events = jobs.Events(self.run_dir)
        for config in ({'checkpoints': []}, {'checkpoints': ['a' * 64], 'book': '/etc/passwd'}):
            with self.assertRaises(ValueError):
                jobs.diagnose_checkpoints(dict(config=config, data_root=self.tmp.name), self.run_dir, events)

    def test_cnn_experiment_requires_a_training_object(self):
        with self.assertRaises(ValueError):
            jobs.train_cnn_experiment(dict(id='j', config='{}'), self.run_dir, jobs.Events(self.run_dir))

    def test_evaluation_rejects_abbreviated_or_unregistered_checkpoints(self):
        events = jobs.Events(self.run_dir)
        for config in ({'checkpoints': []}, {'checkpoints': ['abc']}):
            with self.assertRaises(ValueError):
                jobs.evaluate_checkpoints(dict(config=config, data_root=self.tmp.name), self.run_dir, events)

    def holdout_job(self, **config):
        keys = self.run_dir / 'keys.json'
        if not keys.exists():
            keys.write_text(json.dumps(['0' * 64]))
        config = dict(dict(training_state_keys=str(keys), seed=7, episodes=2, workers=1, max_plies=4, random_prefix_max=2), **config)
        return dict(id='job-h', config=config, data_root=self.tmp.name, resources=dict(gpu=False, cpus=4), source=dict(commit='c' * 40))

    def test_holdout_settings_are_validated(self):
        settings, _ = jobs.holdout_config(self.holdout_job()['config'], self.tmp.name)
        self.assertEqual((settings['source_game_family'], settings['episode_start'], settings['exploration']), ('heldout-7', 1_000_000, 0.2))
        for bad in (dict(seed=None), dict(seed=True), dict(seed='7'), dict(training_state_keys='/etc/hostname'),
                    dict(training_state_keys=self.tmp.name + '/missing.json'), dict(episodes=0), dict(workers=50),
                    dict(exploration=1.5), dict(max_plies=2.5)):
            with self.assertRaises(ValueError, msg=bad):
                jobs.holdout_config(self.holdout_job(**bad)['config'], self.tmp.name)

    def test_holdout_collection_records_dataset_hashes(self):
        run = self.run_dir / 'run'
        run.mkdir()
        self.assertEqual(jobs.collect_holdout(self.holdout_job(), run, jobs.Events(run)), [])
        record = json.loads((run / 'dataset.json').read_text())
        self.assertEqual(record['sha256'], jobs.sha256(run / 'heldout' / 'heldout.pt'))
        self.assertEqual(record['training_state_keys']['sha256'], jobs.sha256(self.run_dir / 'keys.json'))
        self.assertEqual((record['metadata']['source_game_family'], record['metadata']['teacher_depth']), ('heldout-7', 2))
        self.assertGreater(record['metadata']['validation_positions'], 0)
        self.assertEqual((record['file'], record['games']['file']), ('heldout/heldout.pt', 'heldout/games.jsonl.gz'))
        data = torch.load(run / record['file'], weights_only=True)
        self.assertEqual(len(data['validation']['obs']), record['metadata']['validation_positions'])
        events = [json.loads(x)['event'] for x in (run / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(events, ['process', 'dataset'])

    def test_interrupted_manifest_skips_unloadable_checkpoints(self):
        (self.run_dir / 'checkpoints').mkdir()
        torch.save(dict(observation_version='dqn_obs_v1', model_config=dict(algorithm='dqn')), self.run_dir / 'checkpoints' / 'ep1.pt')
        (self.run_dir / 'checkpoints' / 'ep2.pt').write_bytes(b'cut off')
        with self.assertRaises(Exception):
            jobs.write_manifest(self.run_dir, None)  # a finished run never hides a broken checkpoint
        rows = jobs.dqn_manifest(dict(config='algorithm: dqn\n'), self.run_dir, interrupted=True)
        saved = json.loads((self.run_dir / 'manifest.json').read_text())
        self.assertEqual(([r['file'] for r in rows], saved['interrupted'], saved['skipped']),
                         (['checkpoints/ep1.pt'], True, ['checkpoints/ep2.pt']))
        self.assertEqual(rows[0]['output_semantics'], 'q_values')

    def test_sigterm_stops_the_trainer_and_lists_saved_checkpoints(self):
        run = self.run_dir / 'run'
        job = dict(id='job-t', entrypoint='train_dqn', config='algorithm: dqn\n', run_dir=str(run), data_root=self.tmp.name,
                   source=dict(commit='c' * 40), resources=dict(gpu=False))
        (self.run_dir / 'job.json').write_text(json.dumps(job))
        script = self.run_dir / 'fake_job.py'
        script.write_text(f"""import subprocess, sys, torch
from pathlib import Path
sys.path.insert(0, {str(ROOT)!r})
from agent_system.training import jobs
def trainer(job, run, events):
    (run / 'checkpoints').mkdir()
    torch.save(dict(model_config=dict(algorithm='dqn')), run / 'checkpoints' / 'ep1.pt')
    (run / 'ready').write_text('')
    subprocess.run(['sleep', '60'], check=True)
jobs.RUNNERS['train_dqn'] = trainer
sys.exit(jobs.main(sys.argv[1]))
""")
        process = subprocess.Popen([sys.executable, str(script), str(self.run_dir / 'job.json')], cwd=str(ROOT))
        deadline = time.time() + 60
        while not (run / 'ready').exists() and time.time() < deadline:
            time.sleep(0.1)
        started = time.time()
        process.send_signal(signal.SIGTERM)
        self.assertEqual(process.wait(timeout=30), jobs.INTERRUPTED_EXIT)
        self.assertLess(time.time() - started, 20)  # the sleeping trainer was stopped, not waited for
        manifest = json.loads((run / 'manifest.json').read_text())
        self.assertEqual((manifest['interrupted'], [c['file'] for c in manifest['checkpoints']]), (True, ['checkpoints/ep1.pt']))
        events = [json.loads(x) for x in (run / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(events[-1]['event'], 'interrupted')
        self.assertEqual(events[-1]['checkpoints'], [manifest['checkpoints'][0]['sha256']])

    def test_interrupted_evaluation_writes_no_manifest(self):
        self.assertNotIn('evaluate_checkpoints', jobs.MANIFESTS)
        self.assertEqual(set(jobs.MANIFESTS), {k for k, v in jobs.ENTRYPOINTS.items() if v['kind'] == 'train'})

    def test_holdout_evaluation_scores_registered_cnn_checkpoints(self):
        from agent_system.training.dqn.checkpoint import save_checkpoint
        from agent_system.training.dqn.model import CNNQNetwork
        run = self.run_dir / 'run'
        run.mkdir()
        collected = self.holdout_job(seed=8)
        jobs.collect_holdout(collected, run, jobs.Events(run))
        dataset = run / 'heldout' / 'heldout.pt'
        (self.run_dir / 'models').mkdir()
        network = CNNQNetwork(cnn_channels=[2, 2])
        staging = self.run_dir / 'policy.pt'
        save_checkpoint(staging, network, checkpoint_id='c', agent_id='a', training_step=1, episode_count=1,
                        obs_version='dqn_obs_cnn_v1', algorithm='policy_distillation', model_arch='cnn', cnn_channels=[2, 2])
        sha = jobs.sha256(staging)
        staging.rename(self.run_dir / 'models' / f'{sha}.pt')
        out = self.run_dir / 'eval'
        out.mkdir()
        job = dict(config=dict(checkpoints=[sha], dataset=str(dataset), dataset_sha256=jobs.sha256(dataset)), data_root=self.tmp.name)
        self.assertEqual(jobs.evaluate_holdout(job, out, jobs.Events(out)), [])
        row = json.loads((out / 'holdout.json').read_text())[0]
        self.assertEqual((row['sha256'], row['dataset_sha256'], row['output_semantics']), (sha, jobs.sha256(dataset), 'policy_logits'))
        self.assertEqual(row['positions'], json.loads((run / 'dataset.json').read_text())['metadata']['validation_positions'])
        for key in ('strict_action_agreement', 'equivalent_optimal_action_rate', 'd1_agreement'):
            self.assertTrue(0 <= row[key] <= 1)
        self.assertGreaterEqual(row['equivalent_optimal_action_rate'], row['strict_action_agreement'])
        self.assertIsNotNone(row['cross_entropy'])
        for bad in (dict(job['config'], dataset_sha256='0' * 64), dict(job['config'], dataset='/etc/hostname'),
                    dict(job['config'], checkpoints=['abc']), dict(job['config'], checkpoints=['f' * 64])):
            with self.assertRaises(ValueError, msg=bad):
                jobs.evaluate_holdout(dict(job, config=bad), out, jobs.Events(out))

    def test_failure_is_recorded_as_an_event(self):
        job = dict(id='job-x', entrypoint='evaluate_checkpoints', config={'checkpoints': []}, run_dir=str(self.run_dir),
                   data_root=self.tmp.name, source=dict(commit='c' * 40), resources=dict(gpu=False))
        path = self.run_dir / 'job.json'
        path.write_text(json.dumps(job))
        with self.assertRaises(ValueError):
            jobs.main(str(path))
        events = [json.loads(x)['event'] for x in (self.run_dir / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(events, ['started', 'failed'])


if __name__ == '__main__':
    unittest.main()



class RegisteredCheckpointTests(unittest.TestCase):
    def test_parent_from_resolves_one_registered_student(self):
        import tempfile
        from agent_system.training.jobs import registered_checkpoint
        with tempfile.TemporaryDirectory() as root:
            rows = [dict(id=f'run_ep04096-{name}', sha256=c * 64, training_job='job-a') for name, c in
                    (('gumbel-lr1e-4', 'a'), ('gumbel-lr3e-4', 'b'))] + [dict(id='v_ep04096', sha256='c' * 64, training_job='job-b')]
            (Path(root) / 'catalog-jobs.json').write_text(json.dumps(dict(models=rows)))
            self.assertEqual(registered_checkpoint(root, {'job': 'job-a', 'student': 'gumbel-lr1e-4'}), 'a' * 64)
            self.assertEqual(registered_checkpoint(root, {'job': 'job-b'}), 'c' * 64)
            for bad in ({'job': 'job-a'}, {'job': 'job-x'}, {'job': 'job-a', 'student': 'lr1e-4x'}, {'jobs': 'job-a'}, 'job-a'):
                with self.assertRaises(ValueError):
                    registered_checkpoint(root, bad)



class ValueProbeHookTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run_dir = Path(self.tmp.name)
        sha, other = 'a' * 64, 'b' * 64
        mcts = lambda s, n, **extra: dict(id=f'{s[:4]}-{n}', algo=dict(type='mcts', params=dict(
            checkpoint=f'/m/{s}.pt', sha256=s, simulations=n, backend='rust', **extra)))
        self.agents = [dict(id='argmax', algo=dict(type='dqn', params=dict(checkpoint=f'/m/{sha}.pt', sha256=sha))),
                       mcts(sha, 400), mcts(sha, 100), mcts(other, 50, value='path-v1'), mcts(other, 60, mirror=True)]

    def test_probes_each_network_once_at_its_puct_budgets(self):
        from unittest import mock
        from agent_system.evaluation import value_probe
        calls = []

        def fake(path, suite, searches):
            calls.append((path, suite['name'], list(searches)))
            return dict(summary=dict(value=dict(passed=1, count=2)))
        with mock.patch.object(value_probe, 'evaluate_checkpoint', side_effect=fake):
            jobs.value_probes(self.agents, self.tmp.name, self.run_dir, jobs.Events(self.run_dir))
        self.assertEqual(calls, [(f"/m/{'a' * 64}.pt", 'human-barrier', [100, 400])])
        report = json.loads((self.run_dir / 'value-probe.json').read_text())
        self.assertEqual(report['human-barrier/v1']['origin'], 'built-in')
        self.assertEqual(list(report['human-barrier/v1']['models']), ['a' * 64])
        logged = [json.loads(line) for line in (self.run_dir / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(logged[-1]['summary'], dict(value=dict(passed=1, count=2)))

    def test_a_failing_probe_is_an_event_not_a_failed_job(self):
        from unittest import mock
        from agent_system.evaluation import value_probe
        with mock.patch.object(value_probe, 'evaluate_checkpoint', side_effect=RuntimeError('boom')):
            jobs.value_probes(self.agents, self.tmp.name, self.run_dir, jobs.Events(self.run_dir))
        logged = [json.loads(line) for line in (self.run_dir / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(logged[-1]['error'], 'RuntimeError: boom')
        self.assertFalse((self.run_dir / 'value-probe.json').exists())


class MirrorCandidateTests(unittest.TestCase):
    def test_mirror_is_a_search_option_named_and_kept_only_when_on(self):
        sha = 'a' * 64
        _, search, name = jobs._candidate(dict(sha256=sha, search=dict(simulations=100, backend='rust', mirror=True)), {})
        self.assertEqual((search, name), (dict(simulations=100, backend='rust', mirror=True), f'cand-{sha[:12]}-mcts100-rust-mirror'))
        _, search, _ = jobs._candidate(dict(sha256=sha, search=dict(simulations=100, mirror=False)), {})
        self.assertEqual(search, dict(simulations=100))
        for bad in (dict(simulations=100, mirror=1), dict(simulations=100, mirror=True, value='path-v1')):
            with self.assertRaises(ValueError):
                jobs._candidate(dict(sha256=sha, search=bad), {})

    def test_stored_games_lists_a_jobs_training_data(self):
        with tempfile.TemporaryDirectory() as root:
            data = Path(root) / 'jobs' / 'runs' / 'job-20261212-040013-2f652e' / 'experiment' / 'training-data'
            data.mkdir(parents=True)
            for name in ('games00065-00128.pt', 'games00001-00064.pt', 'notes.txt'):
                (data / name).write_text('x')
            files = jobs.stored_games(root, {'job': 'job-20261212-040013-2f652e'})
            self.assertEqual([Path(f).name for f in files], ['games00001-00064.pt', 'games00065-00128.pt'])
            for bad in ({'job': '../x'}, {'job': 'job-20261212-040013-000000'}, 'job-20261212-040013-2f652e'):
                with self.assertRaises(ValueError):
                    jobs.stored_games(root, bad)
