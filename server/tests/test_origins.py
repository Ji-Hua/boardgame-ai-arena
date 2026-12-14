"""What the old folders say about data, method and cost."""
import json

from server.legacy import origins


def test_old_opponent_settings():
    assert origins.opponent('random_legal') == [dict(name='Random')] and origins.opponent('minimax(depth=2)') == [dict(name='Minimax D2')]
    assert origins.opponent('random_legal:0.8,minimax(d=1):0.2') == [dict(name='Random', share=.8), dict(name='Minimax D1', share=.2)]
    assert origins.opponent(dict(opponents=[dict(type='greedy', weight=3), dict(type='minimax', depth=2)])) == [dict(name='Greedy', share=.75), dict(name='Minimax D2', share=.25)]


def test_the_first_runs_only_have_a_log(tmp_path):
    (tmp_path / 'train.log').write_text('DQN Training — 5000 episodes\n  batch=64 lr=0.0001 gamma=0.99\n  epsilon: 1.0→0.05\n  opponent: random_legal\n  reward_mode: distance_delta\n'
                                        '  ep    50/5000 | avg_loss 0.5 steps 900\n  ep   100/5000 | avg_loss 0.25 steps 1800\n')
    spec, rows = origins.from_log(tmp_path / 'train.log')
    assert (spec['episodes'], spec['lr'], spec['epsilon_end'], spec['opponent']) == (5000, 0.0001, 0.05, 'random_legal')
    assert rows == [dict(episode=50, avg_loss=.5, steps=900), dict(episode=100, avg_loss=.25, steps=1800)]


def test_what_is_not_recorded_is_left_out():
    assert origins.clean(dict(a=None, b=[], c=0, d=dict(e=None, f=1), g=[dict(h=None)])) == dict(c=0, d=dict(f=1), g=[{}])


def test_a_folder_without_settings_says_nothing(tmp_path):
    assert origins.recorded('x', tmp_path) is None
