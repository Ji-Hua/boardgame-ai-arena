import gzip
import json

from server.legacy import read as legacy
from server.record import player_key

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
    return player_key(legacy.arena_player(s))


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


def test_curves_skip_constants_and_read_nested_numbers():
    rows = [dict(episode=e, loss=1 / e, policy_loss=0.0, totals=dict(games=32 * e), note='x') for e in (1, 2)]
    assert legacy.curves(rows) == ('episode', {'loss': [(1, 1.0), (2, 0.5)], 'totals.games': [(1, 32.0), (2, 64.0)]})
    assert legacy.curves([]) == legacy.curves([{'loss': 1}]) == (None, {})


def test_run_curves_read_fits_and_skip_unfinished_lines(tmp_path):
    (tmp_path / 'experiment').mkdir()
    (tmp_path / 'experiment/az-metrics.jsonl').write_text('{"episode": 1, "n": 1}\n{"episode": 2, "n": 2}\n{"episode": 3, "n"')
    (tmp_path / 'experiment/distillation.json').write_text(json.dumps([{'student': {'name': 's1'}, 'history': [{'epoch': 0, 'kl': 2.0}, {'epoch': 1, 'kl': 1.0}]}]))
    assert legacy.run_curves(tmp_path) == [('', 'episode', {'n': [(1, 1.0), (2, 2.0)]}), ('s1', 'epoch', {'kl': [(0, 2.0), (1, 1.0)]})]


def test_parent_is_the_first_one_named_anywhere():
    assert legacy.parent_of({'a': {'parent_sha256': None, 'b': [{'parent_sha256': 'x'}]}}, {'parent_sha256': 'y'}) == 'x'
    assert legacy.parent_of({}, None, {'a': 1}) is None


def test_the_reason_of_a_failure_comes_from_the_job_folder(tmp_path):
    failed = dict(status='failed', error='exit code 1')
    assert legacy.failure(failed, tmp_path) == 'exit code 1'
    (tmp_path / 'events.jsonl').write_text(json.dumps(dict(event='failed', error="ValueError: matches 0 models")) + '\n')
    assert legacy.failure(failed, tmp_path) == 'ValueError: matches 0 models'
    (tmp_path / 'events.jsonl').write_text(json.dumps(dict(event='failed', error="CalledProcessError: Command '['/usr/bin/python', '-u', 'scripts/train.py', '--config', 'x']' returned non-zero exit status 1.")) + '\n')
    assert legacy.failure(failed, tmp_path) == 'scripts/train.py exited with status 1'
    assert legacy.failure(dict(status='cancelled', error='cancelled'), tmp_path) is None
    assert legacy.failure(dict(status='cancelled', error='prerequisite x cancelled'), tmp_path) == 'prerequisite x cancelled'
