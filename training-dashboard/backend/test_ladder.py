import json
import tempfile
import unittest
from pathlib import Path

from backend import ladder


def spec(identifier, algo, params=None, k=1, deterministic=True, name=None):
    out = {'id': identifier, 'display_name': name or identifier, 'algo': {'type': algo, 'params': params or {}},
           'policy': {'type': 'top_k', 'k': k}}
    if deterministic is not None:
        out['deterministic'] = deterministic
    return out


def agent(s, kind='heuristic', sha=None, elo=None):
    return dict(id=s['id'], name=s['display_name'], kind=kind, sha256=sha, spec=s, playable=True, ranking={'elo': elo})


def cell(wins, losses, draws=0):
    return dict(games=wins + losses + draws, wins=wins, losses=losses, draws=draws)


def mirror(matrix):
    out = {}
    for a, row in matrix.items():
        for b, c in row.items():
            out.setdefault(a, {})[b] = c
            out.setdefault(b, {})[a] = cell(c['losses'], c['wins'], c['draws'])
    return out


SHA = 'a' * 64
D2 = spec('minimax_d2', 'minimax', {'depth': 2}, name='Minimax D2')


class LadderTests(unittest.TestCase):
    def test_same_behaviour_under_other_names_paths_or_backends_is_one_agent(self):
        a = spec('x-mcts100', 'mcts', {'sha256': SHA, 'simulations': 100, 'checkpoint': '/a.pt'})
        b = spec('x-puct100', 'mcts', {'sha256': SHA, 'simulations': 100, 'checkpoint': '/b.pt', 'backend': 'rust', 'device': 'cpu'})
        self.assertEqual(ladder.agent_key(a), ladder.agent_key(b))
        self.assertNotEqual(ladder.agent_key(a), ladder.agent_key(spec('x400', 'mcts', {'sha256': SHA, 'simulations': 400})))

    def test_unrecorded_determinism_of_a_top_1_policy_is_deterministic(self):
        self.assertEqual(ladder.agent_key(spec('m', 'minimax', {'depth': 2}, deterministic=None)), ladder.agent_key(D2))
        self.assertNotEqual(ladder.agent_key(spec('r', 'random', k=209, deterministic=None)),
                            ladder.agent_key(spec('r', 'random', k=209, deterministic=False)))

    def test_pools_seasons_into_one_rating_per_agent_anchored_on_minimax_d2(self):
        strong = spec('s-new', 'mcts', {'sha256': SHA, 'simulations': 400})
        strong_old = dict(strong, id='s-old', display_name='s-old')
        weak = spec('weak', 'greedy')
        lone = spec('lone', 'greedy', {'x': 1})
        new = dict(season='new', agents=[agent(strong, 'neural', SHA, 1500), agent(D2, elo=1200)],
                   matrix=mirror({'s-new': {'minimax_d2': cell(70, 30)}}))
        old = dict(season='old', agents=[agent(strong_old, 'neural', SHA, 1900), agent(D2), agent(weak), agent(lone)],
                   matrix=mirror({'s-old': {'minimax_d2': cell(70, 30)}, 'weak': {'minimax_d2': cell(20, 80)}}))
        board = ladder.build([new, old])
        rows = {r['name']: r for r in board['agents']}
        self.assertEqual(len(board['agents']), 4)
        self.assertEqual(rows['s-new']['aliases'], ['s-new', 's-old'])
        self.assertEqual((rows['s-new']['season'], rows['s-new']['games'], rows['s-new']['wins']), ('new', 200, 140))
        self.assertAlmostEqual(rows['Minimax D2']['elo'], 2716.0)
        self.assertGreater(rows['s-new']['elo'], 2716 + 100)
        self.assertLess(rows['weak']['elo'], 2716 - 150)
        self.assertIsNone(rows['lone']['elo'])  # never connected to the anchor
        self.assertEqual([r['rank'] for r in board['agents'] if r['elo'] is not None], [1, 2, 3])
        self.assertGreater(rows['s-new']['ci95'], 0)

    def test_tiers(self):
        self.assertEqual([ladder.tier(e)['label'] for e in (2900, 2800, 2700, 2400, 2000)], ['大师', '高级', '中级', '初级', '入门'])
        self.assertIsNone(ladder.tier(None))

    def test_describe_reads_the_scheme_and_target_from_recorded_metadata(self):
        model = dict(sha256='8db9' + 'f' * 60, architecture='cnn',
                     aliases=['az-r3-gumbel-targets-iter2_ep04096-puct-lr1e-4'],
                     metadata={'model_config.algorithm': 'alphazero_lite', 'observation_version': 'dqn_obs_cnn_v2',
                               'created_at': '2026-12-11T10:02:36+00:00'},
                     evidence=[{'record': {'training_job': 'job-1'}}])
        info = ladder.describe(model)
        self.assertEqual(info['label'], 'Model-8db9')
        self.assertEqual(info['scheme'], 'AlphaZero-lite 专家迭代 · PUCT 目标 · 第二轮 · 距离平面')
        self.assertEqual((info['created_at'][:10], info['training_job']), ('2026-12-11', 'job-1'))
        self.assertEqual(ladder.describe(dict(sha256='f' * 64, architecture='mlp', aliases=['m'], metadata={}))['scheme'], 'MLP DQN 强化学习')

    def test_parent_comes_from_the_training_job_record(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root) / 'jobs' / 'runs' / 'job-1' / 'experiment'
            run.mkdir(parents=True)
            (run / 'initialization.json').write_text(json.dumps({'parent_sha256': 'b' * 64}))
            self.assertEqual(ladder.parent({'evidence': [{'record': {'training_job': 'job-1'}}]}, Path(root)), 'b' * 64)
            self.assertIsNone(ladder.parent({'evidence': [{'record': {}}]}, Path(root)))


if __name__ == '__main__':
    unittest.main()
