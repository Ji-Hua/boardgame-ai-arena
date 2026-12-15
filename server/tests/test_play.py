"""The rules, networks, searches and reviews behind the review page."""
import json
import math

import numpy as np
import pytest
import torch

from server import db as database, networks
from server.app import create_app
from server.play import nets, review, rules, think, worker
from server.record import Recorder, describe_player

START = rules.ENGINE.initial_state()
#        e2     e8     e3      e7     d4h: a wall of player 1
MOVES = [37, 43, 38, 42, 108]


def test_moves_have_one_number_and_one_name():
    assert [rules.name(m) for m in MOVES] == ['e2', 'e8', 'e3', 'e7', 'd4h'] and rules.name(145 + 63) == 'h8v'
    assert rules.number('pawn', 4, 1) == 37 and rules.number('horizontal', 3, 3) == 108 and rules.number('vertical', 7, 7) == 208
    last = rules.describe(rules.states(MOVES)[-1])
    assert last == dict(turn=2, pawns=[38, 42], walls=[108], stock=[9, 10], paths=[7, 7])
    with pytest.raises(ValueError):
        rules.states([38])  # two squares at once


def test_a_game_ends_on_the_goal_row():
    # both step aside first, then walk past each other
    moves = [3 * 9, 5 * 9 + 8] + [m for i in range(1, 9) for m in (3 * 9 + i, 5 * 9 + 8 - i)][:15]
    assert rules.winner(rules.states(moves)[-1]) == 1


def same(a, b, planes, path):
    x, p = torch.rand(3, *((planes, 9, 9) if planes else (292,))), torch.rand(3, 6) if path else None
    for one, other in zip(a.eval()(x, p), b.eval()(x, p)):
        assert (one is None) == (other is None) and (one is None or torch.allclose(one, other, atol=1e-6))


@pytest.mark.parametrize('net, config', [
    (nets.Dense([292, 64, 32, 209]), {}),
    (nets.Convolutional(7, [32, 64, 64], 256, two_stage=True), {}),
    (nets.Convolutional(7, [16, 16], 32, 'deep'), dict(cnn_variant='deep', cnn_channels=[16, 16])),
    (nets.Convolutional(11, [16, 24], 32, 'resnet', True, value=dict(source='hidden', width=None, path=False)), dict(cnn_variant='resnet', cnn_channels=[16, 24], cnn_activation='leaky_relu')),
    (nets.Convolutional(7, [8], 32, value=dict(source='conv', width=16, path=True)), dict(cnn_channels=[8])),
    (nets.Convolutional(7, [8], 32, value=dict(source='none', width=16, path=True)), dict(cnn_channels=[8])),
    (nets.Tower(11, 16, [False, True], True), {}), (nets.Tower(7, 16, [False] * 3, False), {}), (nets.Small(), {}),
])
def test_a_network_is_rebuilt_from_its_weights(net, config):
    same(net, nets.build(net.state_dict(), config), net.planes, net.path)


def test_the_platforms_residual_tower_is_the_same_network_under_other_names():
    net = nets.Tower(11, 16, [False, False, True], True)

    def platform(key):
        part, _, rest = key.partition('.')
        if part == 'blocks':
            n, _, rest = rest.partition('.')
            return f"conv.trunk.{int(n) + 3}.{rest.replace('c1', 'conv1').replace('c2', 'conv2').replace('b1', 'norm1').replace('b2', 'norm2')}"
        for old, new in (('stem.', 'conv.trunk.'), ('head.0.', 'conv.policy.0.'), ('head.3.', 'head.0.'), ('head.5.', 'head.2.'), ('vconv.', 'value_head.conv.'), ('vhead.', 'value_head.mlp.')):
            if key.startswith(old):
                return new + key[len(old):]
    same(net, nets.build({platform(k): v for k, v in net.state_dict().items()}, dict(cnn_variant='tower')), 11, True)
    described = networks.describe(dict(architecture='cnn', parameters=14_861_138, details='{"model_config.model_arch": "cnn", "model_config.cnn_variant": "tower", "model_config.in_channels": 11, '
                                       '"model_config.cnn_channels": [%s], "model_config.cnn_value_head": true}' % ', '.join(['192'] * 20)))
    assert described['title'] == 'ResNet 20×192' and described['parameters'] == 14_861_138


def test_the_mirror_keeps_rows_and_swaps_columns():
    assert (think.MIRROR[think.MIRROR] == np.arange(209)).all()
    assert [rules.name(think.MIRROR[m]) for m in (37, 0, 81, 145 + 3)] == ['e2', 'i1', 'h1h', 'h4v']


def test_players_say_what_they_prefer_and_play():
    net = nets.Small().eval()
    for mirror in (False, True):
        mind = think.Mind(net, mirror=mirror)
        played, = think.direct(mind, [START])
        assert len(played.moves) == 131 and sum(played.share) == pytest.approx(1, abs=1e-5) and played.share == sorted(played.share, reverse=True) and 0 < played.value < 1
        for algorithm in ('puct', 'gumbel'):
            found = think.search(mind, rules.states(MOVES), algorithm, 24)
            assert len(found) == 6 and all(sum(t.share) == pytest.approx(1) and t.value == t.win[0] for t in found)
    symmetric, = think.direct(think.Mind(net, mirror=True), [START])
    share = dict(zip(symmetric.moves, symmetric.share))
    assert all(share[m] == pytest.approx(share[think.MIRROR[m]], abs=1e-6) for m in share)
    assert think.Mind(nets.Dense([292, 8, 209])).valued is False and think.Mind(nets.Dense([292, 8, 209]), 'path-v1').valued


def test_minimax_and_greedy_count_steps():
    best = think.minimax(START, 1)
    assert best.moves[0] == 37 and best.score[0] == 1
    assert think.greedy(START).moves[0] == best.moves[0]


class Judge:
    """Says what it is told: {number of moves played: (chance of the player to move, {move: (share, chance after it)})}."""

    def __init__(self, scan, deep=None):
        self.answers, self.asked = {review.SCAN: scan, review.DEEP: {**scan, **(deep or {})}}, []

    def __call__(self, plies, simulations):
        self.asked.append((simulations, plies))
        out = []
        for ply in plies:
            value, options = self.answers[simulations][ply]
            out.append(think.Thought(list(options), value, [s for s, _ in options.values()], [w for _, w in options.values()]))
        return out


def test_a_mistake_is_measured_against_the_best_other_move():
    # Player 1 wins. Player 2's first move (e8) threw away 0.3 against e8h; what follows is even.
    scan = {0: (0.5, {37: (0.9, 0.5), 28: (0.1, 0.4)}), 1: (0.5, {79: (0.6, 0.5), 43: (0.4, 0.45)}), 2: (0.8, {38: (1.0, 0.8)}), 3: (0.2, {42: (1.0, 0.2)}), 4: (0.8, {108: (1.0, 0.8)}), 5: (0.2, {41: (1.0, 0.2)})}
    judge = Judge(scan)
    found = review.review(judge, MOVES, 0, 1)
    assert [p['loss'] for p in found['positions']] == [0, pytest.approx(0.3), 0, 0, 0, None]
    assert found['sides'][1] == dict(moves=2, loss=0.15, agreement=0.5, mistakes=0, blunders=1) and found['sides'][0]['blunders'] == 0
    assert found['defeat'] == dict(player=2, worst=1, behind=2, start=0.5)
    assert judge.asked == [(review.SCAN, [0, 1, 2, 3, 4, 5]), (review.DEEP, [1, 2])]  # only where the chance jumped
    assert review.review(Judge(scan), MOVES, 0, 0)['defeat'] is None


def test_the_deeper_search_corrects_the_first_look():
    scan = {0: (0.9, {37: (1.0, 0.9)}), 1: (0.5, {43: (1.0, 0.5)}), 2: (0.5, {38: (1.0, 0.5)}), 3: (0.5, {42: (1.0, 0.5)}), 4: (0.5, {108: (1.0, 0.5)}), 5: (0.5, {41: (1.0, 0.5)})}
    found = review.review(Judge(scan, {0: (0.52, {37: (0.9, 0.52), 28: (0.1, 0.5)})}), MOVES, 0, 1)
    assert found['positions'][0]['chance'] == 0.52 and found['positions'][0]['simulations'] == review.DEEP and found['positions'][2]['simulations'] == review.SCAN
    quick = review.review(Judge(scan), MOVES, 0, 1, deep=False)
    assert quick['positions'][0]['chance'] == 0.9 and not quick['complete'] and found['complete']


@pytest.fixture
def site(lab, tmp_path, monkeypatch):
    """The small laboratory with one real game: model 'new' lost against D2 after an opening of two moves."""
    from fastapi.testclient import TestClient
    torch.manual_seed(1)
    torch.save(dict(arch='small', state=nets.Small().state_dict()), tmp_path / 'b.pt')
    db = database.writer(lab)
    db.execute("UPDATE models SET path = ?, output = 'policy_logits' WHERE sha256 = ?", (str(tmp_path / 'b.pt'), 'b' * 64))
    record = Recorder(db)
    book, openings = record.book('tiny', 'daily', [dict(number=7, position='q', state={}, moves=bytes(MOVES[:2]))])
    record.evaluation('real', title='real games', book_id='tiny', finished=9.0)
    b, d2 = record.player(describe_player('model', model='b' * 64)), record.player(describe_player('minimax', depth=2))
    record.games('real', [(b, d2, openings[7], 2, 'ply_limit', bytes(MOVES[2:]))])
    game = str(db.execute("SELECT id FROM games WHERE evaluation_id = 'real'").fetchone()[0])
    identities = [dict(id='human', name='玩家', kind='human'), dict(id='m', name='Minimax D2', kind='heuristic', sha256=None)]
    actions = [dict(type='pawn', target=[m // 9, m % 9]) for m in [27, 53] + [m for i in range(1, 9) for m in (27 + i, 53 - i)][:15]]
    db.execute('INSERT INTO human_games VALUES (?, ?, ?)', ('abc', json.dumps(dict(identities=json.dumps(identities), actions=json.dumps(actions), winner=1, status='closed')), 5.0))
    db.close()
    monkeypatch.setattr(review, 'JUDGE', 'b' * 64); monkeypatch.setattr(review, 'SCAN', 8); monkeypatch.setattr(review, 'DEEP', 16)
    monkeypatch.setattr(worker.Worker, 'think', lambda self, player, moves, plies: worker.think(player, moves, list(plies)))
    with TestClient(create_app(lab, 0)) as client:
        yield client, game, b, d2


def test_games_are_found_by_player_and_result(site):
    client, game, b, d2 = site
    lost = client.get('/api/games', params=dict(player=b, opponent=d2, result='loss', evaluation='real')).json()
    assert [g['id'] for g in lost['games']] == [game] and lost['counts'] == {'loss': 1} and lost['games'][0]['plies'] == 5 and not lost['games'][0]['reviewed']
    every = client.get('/api/games', params=dict(model='b' * 64)).json()
    assert every['total'] == sum(every['counts'].values()) and every['pages'] == -(-every['total'] // 30) and len(every['games']) == 30
    assert client.get('/api/games', params=dict(evaluation='real')).json()['games'][0]['outcome'] is None
    assert client.get('/api/games', params=dict(player=999)).json()['total'] == 0
    assert {p['id'] for p in client.get('/api/players').json()} >= {b, d2}


def test_a_game_is_shown_reviewed_and_remembered(site):
    client, game, b, d2 = site
    detail = client.get(f'/api/games/{game}').json()
    assert detail['moves'] == MOVES and detail['opening'] == 2 and len(detail['positions']) == 6 and detail['positions'][-1]['walls'] == [108] and detail['book'] == 'tiny #7'
    quick = client.get(f'/api/games/{game}/review', params=dict(quick=True)).json()
    assert not quick['complete'] and [p['ply'] for p in quick['positions']] == [2, 3, 4, 5] and not client.get('/api/games', params=dict(evaluation='real')).json()['games'][0]['reviewed']
    full = client.get(f'/api/games/{game}/review').json()
    assert full['complete'] and full['defeat']['player'] == 1 and client.get(f'/api/games/{game}/review', params=dict(quick=True)).json() == full
    assert client.get('/api/games', params=dict(evaluation='real')).json()['games'][0]['reviewed']
    own = client.get(f'/api/games/{game}/thoughts/2', params=dict(player=b)).json()
    assert own['kind'] == 'policy' and any(m['move'] == MOVES[2] for m in own['moves']) and own['rank']
    assert client.get(f'/api/games/{game}/thoughts/3', params=dict(player=d2)).json()['kind'] == 'steps'
    for missing in (f'/api/games/{game}/thoughts/5?player={b}', f'/api/games/{game}/thoughts/1?player=999', '/api/games/999999', '/api/games/x/review'):
        assert client.get(missing).status_code == 404


def test_games_with_people_are_reviewed_too(site):
    client = site[0]
    one, = client.get('/api/games', params=dict(people=True)).json()['games']
    assert (one['id'], one['ending'], one['winner'], one['plies']) == ('play-abc', 'goal', 1, 17) and one['players'][0]['id'] is None and one['players'][1]['id'] == site[3]
    assert client.get('/api/games/play-abc/review').json()['positions'][-1]['chance'] == 1


def test_the_separate_processes_answer_like_this_one(tmp_path):
    torch.save(dict(arch='small', state=nets.Small().state_dict()), tmp_path / 'n.pt')
    player = dict(kind='model', search='puct', simulations=8, path=str(tmp_path / 'n.pt'), value=None, mirror=False)
    work = worker.Worker(2)
    try:
        there, here = work.think(player, MOVES, [0, 1, 2, 3]), worker.think(player, MOVES, [0, 1, 2, 3])
        assert [t.moves for t in there] == [t.moves for t in here] and all(math.isclose(a.value, b.value, abs_tol=1e-4) for a, b in zip(there, here))
        assert work.think(player, MOVES, [0, 1, 2, 3]) is not there and len(work.answers) == 1
        with pytest.raises(FileNotFoundError):
            work.think(player | dict(path='/nowhere.pt'), MOVES, [0])
        assert len(work.answers) == 1
    finally:
        work.close()


def test_a_model_first_seen_in_a_game_gets_its_name_later(lab):
    db = database.writer(lab)
    record = Recorder(db)
    record.model('d' * 64, ['dddddddd'], path='', source='old')
    player = record.player(describe_player('model', model='d' * 64, search='puct', simulations=100))
    record.model('d' * 64, ['w9', 'bignet-w9'], path='/d.pt', experiment_id='e')
    assert db.execute('SELECT name, path, experiment_id FROM models WHERE sha256 = ?', ('d' * 64,)).fetchone()[:] == ('w9', '/d.pt', 'e')
    assert db.execute('SELECT name FROM players WHERE id = ?', (player,)).fetchone()[0] == 'w9 · PUCT 100'
    assert {r[0] for r in db.execute('SELECT name FROM model_names WHERE sha256 = ?', ('d' * 64,))} == {'w9', 'bignet-w9'}
    record.model('d' * 64, ['other'], path='/e.pt')
    assert db.execute('SELECT name, path FROM models WHERE sha256 = ?', ('d' * 64,)).fetchone()[:] == ('w9', '/d.pt')
