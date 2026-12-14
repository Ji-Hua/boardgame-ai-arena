import gzip
import json

from server import legacy

TOP1 = {'type': 'top_k', 'k': 1}


def test_action_ids_match_the_training_action_space():
    assert legacy.action_id({'type': 'pawn', 'target': [4, 8]}) == 44
    assert legacy.action_id({'type': 'horizontal', 'target': [7, 7]}) == 144
    assert legacy.action_id({'type': 'vertical', 'target': [0, 0]}) == 145
    ids = {legacy.action_id({'type': t, 'target': [x, y]}) for t, n in (('pawn', 9), ('horizontal', 8), ('vertical', 8)) for x in range(n) for y in range(n)}
    assert ids == set(range(209))


def spec(type, policy=TOP1, **params):
    return {'id': 'any', 'algo': {'type': type, 'params': params}, 'policy': policy}


def key(s):
    return legacy.player_key(legacy.arena_player(s))


def test_a_player_is_its_behaviour_not_its_name_path_or_device():
    a = key(spec('mcts', checkpoint='/a.pt', sha256='s', simulations=100, device='cuda'))
    assert a == key(spec('mcts', checkpoint='/b.pt', sha256='s', simulations=100, device='cpu', backend='rust', algorithm='puct'))
    others = [spec('mcts', sha256='s', simulations=400), spec('mcts', sha256='s', simulations=100, mirror=True),
              spec('mcts', sha256='s', simulations=100, algorithm='gumbel'), spec('dqn', sha256='s'), spec('minimax', depth=2),
              spec('minimax', depth=2, exact_ties=True), spec('minimax', policy={'type': 'top_ties'}, depth=2)]
    assert len({a, *map(key, others)}) == 8


def test_side_rules():
    weights = {'518e': 'A', 'w6b': 'B', 'cap:res6x64': 'C'}
    side = lambda rule: legacy.side_player(rule, weights)
    assert side('w6b/argmax') == legacy.arena_player(spec('dqn', sha256='B'))
    assert side('puct400') == side('518e/puct400') == side('518e+518e/puct400') == legacy.arena_player(spec('mcts', sha256='A', simulations=400))
    assert side('net:res6x64') == side('cap:res6x64/argmax') and side('res6x64+518e/puct100')['settings'] == {'value_model': 'A'}
    assert side('first6:400') is side('518e+518e/puct100c3') is side('unknown/argmax') is None


def test_block_winners(tmp_path):
    pawn = {'player': 1, 'type': 'pawn', 'target': [4, 1]}
    game = lambda p1, p2, winner, seat: dict(p1=p1, p2=p2, winner=winner, termination='goal', actions=[pawn], final_state={'winner': seat})
    path = tmp_path / 'b.json.gz'
    with gzip.open(path, 'wt') as f:
        json.dump(dict(control=False, opening_id=7, games=[game('a', 'b', 'b', 2), game('a', 'b', None, None), game('a', 'a', 'a', 2)]), f)
    assert [(r[2], r[3], r[5]) for r in legacy.arena_block(path)] == [(7, 2, b'\x25'), (7, 0, b'\x25'), (7, 2, b'\x25')]


def test_side_game_winner_by_seat():
    g = lambda seat, result: legacy.side_game(dict(seat=seat, result=result, op=3, moves=[1, 2]))
    assert [g(1, 1)[2], g(1, -1)[2], g(2, 1)[2], g(2, -1)[2], g(2, 0)[2]] == [1, 2, 2, 1, 0]
    assert g(2, 0)[3] == 'move_limit' and g(1, 1)[0] and not g(2, 1)[0]
