"""Search perspective, legal targets, calibration and checkpoint integration."""
import gzip
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from quoridor_engine import Player

from agent_system.analysis.state import ENGINE, Move, Position, build_state
from agent_system.runtime.search.puct import SearchConfig, TorchEvaluator, backup, search_batch
from agent_system.training.dqn.action_space import encode_engine_action
from agent_system.training.dqn.alphazero_lite import (
    actor_hash, calibrate, collect, distill, initialize, policy_value_loss, reflect_examples, row_tensors,
    train_alphazero, value_head_hash,
)
from agent_system.training.dqn.checkpoint import load_checkpoint, save_checkpoint
from agent_system.training.dqn.model import CNNQNetwork
from agent_system.training.dqn.policy_research import ComputeMeter, observation
from scripts.train_dqn import TrainConfig


def uniform(nodes):
    return [(n.legal.astype(float) / n.legal.sum(), 0.) for n in nodes]


def prior_to(action_fn, value=0.):
    def evaluate(nodes):
        result = []
        for node in nodes:
            action = action_fn(node.state)
            p = np.zeros(209)
            p[encode_engine_action(action)] = 1.
            result.append((p, value))
        return result
    return evaluate


def test_legality_visits_distribution_and_batch_equivalence():
    states = [ENGINE.initial_state(), build_state(Position(pawns=((2, 3), (6, 5)), turn=2))]
    config = SearchConfig(simulations=17)
    batch = search_batch(states, uniform, config)
    for state, result in zip(states, batch):
        single = search_batch([state], uniform, config)[0]
        legal = {encode_engine_action(a) for a in ENGINE.legal_actions(state)}
        assert result.action_id in legal
        assert result.root.visits.sum() == result.stats['simulations'] == 17
        assert result.distribution.sum() == pytest.approx(1.)
        assert all(result.distribution[i] == 0 for i in range(209) if i not in legal)
        np.testing.assert_array_equal(result.distribution, single.distribution)
        assert result.stats['model_evaluations'] == 18


@pytest.mark.parametrize('seat', [1, 2])
def test_terminal_value_and_winning_edge_both_seats(seat):
    state = build_state(Position(pawns=((3, 7), (4, 3)) if seat == 1 else ((4, 5), (3, 1)), turn=seat))
    win = Move(type='pawn', target=(3, 8 if seat == 1 else 0), player=seat).engine_action()
    terminal = ENGINE.apply_action(state, win)
    result = search_batch([terminal], lambda nodes: pytest.fail('terminal must not call network'))[0]
    expected = 1. if terminal.current_player == ENGINE.winner(terminal) else -1.
    assert result.root.value == expected
    assert result.stats['model_evaluations'] == result.stats['simulations'] == 0
    assert result.distribution.sum() == 0
    result = search_batch([state], prior_to(lambda s: win, value=-.9), SearchConfig(simulations=7))[0]
    assert result.action_id == encode_engine_action(win)
    i = result.ranked_indices[0]
    assert result.root.q()[i] == 1. and result.root.visits[i] == 7
    assert result.stats['terminal_leaves'] == 7 and result.stats['model_evaluations'] == 1


def test_backup_changes_perspective_on_every_edge():
    nodes = [SimpleNamespace(player=p, visits=np.zeros(1), value_sum=np.zeros(1))
             for p in (Player.P1, Player.P2, Player.P1)]
    backup([(n, 0) for n in nodes], Player.P2, -.8)
    np.testing.assert_allclose([n.value_sum[0] for n in nodes], [.8, -.8, .8])
    assert all(n.visits[0] == 1 for n in nodes)


def test_opponent_immediate_win_is_negative_at_root():
    state = build_state(Position(pawns=((4, 0), (2, 1))))
    def choose(s):
        if s.current_player == Player.P1:
            return Move(type='pawn', target=(4, 1), player=1).engine_action()
        return Move(type='pawn', target=(2, 0), player=2).engine_action()
    result = search_batch([state], prior_to(choose), SearchConfig(simulations=2))[0]
    i = np.where(result.root.ids == 37)[0][0]  # e2
    assert result.root.visits[i] == 2 and result.root.q()[i] == -.5
    assert result.stats['terminal_leaves'] == 1
    assert result.root.children[i].q().max() == 1.


def test_search_path_repetition_is_zero_and_bounded():
    def oscillate(s):
        x, y = s.pawn_pos(s.current_player)
        return Move(type='pawn', target=(3 if x == 4 else 4, y),
                    player=1 if s.current_player == Player.P1 else 2).engine_action()
    result = search_batch([ENGINE.initial_state()], prior_to(oscillate), SearchConfig(simulations=12))[0]
    assert result.stats['repetition_leaves'] > 0
    assert result.stats['max_depth'] <= 4
    assert result.root.q().max() == 0.


def test_soft_targets_mask_gradient_and_symmetry():
    logits = torch.zeros(2, 209, requires_grad=True)
    legal = torch.zeros_like(logits, dtype=torch.bool)
    legal[:, [3, 81, 200]] = True
    pi = legal.float() / 3
    value = torch.zeros(2, requires_grad=True)
    target = torch.tensor([1., -1.])
    loss, _, _ = policy_value_loss(logits, value, legal, pi, target)
    loss.backward()
    assert torch.isfinite(logits.grad).all() and bool((logits.grad[~legal] == 0).all())
    assert value.grad[0] < 0 < value.grad[1]
    obs = torch.randn(2, 7, 9, 9)
    obs[:, 2:4, 8, :] = 0
    obs[:, 2:4, :, 8] = 0
    for fx, fy in [(True, False), (False, True), (True, True)]:
        x, lm, p = reflect_examples(obs, legal, pi, fx, fy)
        restored = reflect_examples(x, lm, p, fx, fy)
        for a, b in zip(restored, (obs, legal, pi)):
            assert torch.equal(a, b)
    with pytest.raises(ValueError, match='legal'):
        policy_value_loss(logits, value, legal, torch.ones_like(pi)/209, target)


def test_collect_real_outcomes_each_player_and_no_policy_calibration_update(tmp_path):
    torch.set_num_threads(1)
    parent = CNNQNetwork(cnn_channels=[2], dense_width=8, activation='leaky_relu')
    path = tmp_path/'parent.pt'
    save_checkpoint(path, parent, model_arch='cnn', algorithm='policy_distillation')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    network = initialize(path, digest)
    assert actor_hash(network) == actor_hash(parent)
    x = torch.randn(3, 7, 9, 9)
    assert torch.equal(network(x), parent(x))
    assert bool((network.forward_policy_value(x)[1] == 0).all())
    config = {'phase': 'calibration', 'parent_checkpoint': str(path), 'parent_sha256': digest,
        'batch_seed': 42, 'rollout_seed': 711, 'random_prefix_max': 0, 'max_plies': 6,
        'search': {'simulations': 2}, 'temperature_plies': 2, 'games_per_batch': 5,
        'calibration_epochs': 2, 'calibration_lr': .0001, 'checkpoint_episodes': [10],
        'replay_capacity': 200, 'updates_per_batch': 2}
    rows, totals, traces, keys = collect(network, config, 0, 2, 'cpu', ComputeMeter('cpu'))
    offset = 0
    for game in traces:
        state = build_state(Position(**game['opening']))
        for wire in game['actions']:
            row = rows[offset]
            np.testing.assert_array_equal(row['obs'], observation(state))
            assert row['player'] == state.current_player
            assert row['outcome'] == 0
            state = ENGINE.apply_action(state, Move(**wire).engine_action())
            offset += 1
    assert totals['games'] == 2 and totals['simulations'] == 24
    output = tmp_path/'calibration'
    output.mkdir()
    cfg = TrainConfig(seed=42, episodes=10, model_arch='cnn', device='cpu', batch_size=4, lr=1e-4, grad_clip_norm=1.)
    diagnosed = []
    result = train_alphazero(cfg, config, output, lambda p, r: diagnosed.append(p))
    assert result['actor_sha256'] == result['initial_actor_sha256'] == actor_hash(parent)
    assert len(diagnosed) == 1
    calibrated = load_checkpoint(diagnosed[0])
    assert calibrated.model_config['cnn_value_head'] and calibrated.eval_summary['value_head_status'] == 'calibrated'
    config.update(phase='selfplay', parent_checkpoint=str(diagnosed[0]),
        parent_sha256=hashlib.sha256(diagnosed[0].read_bytes()).hexdigest(), checkpoint_episodes=[10])
    output2 = tmp_path/'selfplay'
    output2.mkdir()
    result2 = train_alphazero(cfg, config, output2, lambda p, r: None)
    assert result2['episodes'] == 10 and result2['gradient_updates'] == 4
    for folder, trained in ((output, False), (output2, True)):
        rows = [json.loads(line) for line in (folder/'az-metrics.jsonl').read_text().splitlines()]
        with gzip.open(folder/'training-games.jsonl.gz', 'rt') as stream:
            games = [json.loads(line) for line in stream]
        for row in rows:
            batch = games[row['episode'] - 5:row['episode']]  # games_per_batch == 5
            assert row['truncation_rate'] == sum(g['termination'] == 'ply_limit' for g in batch) / 5
            assert row['max_episode_length'] == max(len(g['actions']) for g in batch)
            assert 0 <= row['repeat_rate'] <= 1 and row['max_episode_length'] <= 6
            assert 'win_rate' not in row  # self-play has no learner seat
            assert ('loss' in row) == trained
    final = load_checkpoint(result2['checkpoints'][0])
    values = final.network.forward_policy_value(x)[1]
    assert bool((values.abs() <= 1).all())
    evaluator = TorchEvaluator(final.network)
    search_batch([ENGINE.initial_state()], evaluator, SearchConfig(simulations=3))
    assert evaluator.stats['model_evaluations'] == 4


@pytest.mark.parametrize('seat', [1, 2])
def test_random_prefix_near_goal_never_finishes_the_game(seat):
    import random
    from agent_system.training.dqn.alphazero_lite import prefix_action
    state = build_state(Position(pawns=((3, 7), (4, 3)) if seat == 1 else ((4, 5), (3, 1)), turn=seat))
    for seed in range(100):
        action = prefix_action(ENGINE, state, random.Random(seed))
        assert action is not None
        assert not ENGINE.is_game_over(ENGINE.apply_action(state, action))


def test_regression_winning_prefix_at_episode_1043():
    torch.set_num_threads(1)
    network = CNNQNetwork(cnn_channels=[2], dense_width=8, value_head=True)
    config = {'rollout_seed': 2026102702, 'random_prefix_max': 24, 'max_plies': 2,
              'search': {'simulations': 1}, 'temperature_plies': 2}
    rows, totals, traces, _ = collect(network, config, 1042, 1, 'cpu', ComputeMeter('cpu'))
    assert totals['games'] == 1 and rows
    state = ENGINE.initial_state()
    for wire in traces[0]['prefix']:
        state = ENGINE.apply_action(state, Move(**wire).engine_action())
        assert not ENGINE.is_game_over(state)


def test_collection_terminal_targets_follow_each_recorded_player():
    class ForwardPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value_head = torch.nn.Linear(1, 1)
        def forward_policy_value(self, obs):
            goal = obs[:, 6].sum(1).argmax(-1)
            logits = torch.full((len(obs), 209), -100., device=obs.device)
            logits[:, :81] = -(torch.arange(81, device=obs.device)[None, :] % 9 - goal[:, None]).abs().float()
            return logits, torch.zeros(len(obs), device=obs.device)
    config = {'rollout_seed': 11, 'random_prefix_max': 0, 'max_plies': 40,
              'search': {'simulations': 1}, 'temperature_plies': 0}
    rows, totals, traces, _ = collect(ForwardPolicy(), config, 0, 2, 'cpu', ComputeMeter('cpu'))
    assert totals['goal'] == 2
    offset = 0
    for game in traces:
        episode_rows = rows[offset:offset+len(game['actions'])]
        offset += len(episode_rows)
        winner = Player.P1 if game['winner'] == 1 else Player.P2
        assert episode_rows[-1]['outcome'] == 1.
        assert episode_rows[-2]['outcome'] == -1.
        assert all(r['outcome'] == (1. if r['player'] == winner else -1.) for r in episode_rows)


@pytest.mark.parametrize('arch', [{'source': 'hidden', 'width': 4}, {'source': 'conv', 'width': 3}])
def test_value_arch_keeps_actor_and_round_trips(tmp_path, arch):
    torch.manual_seed(0)
    parent = CNNQNetwork(cnn_channels=[2], dense_width=8)
    path = tmp_path/'parent.pt'
    save_checkpoint(path, parent, model_arch='cnn', algorithm='policy_distillation')
    network = initialize(path, hashlib.sha256(path.read_bytes()).hexdigest(), arch)
    assert network.value_arch == arch and actor_hash(network) == actor_hash(parent)
    x = torch.randn(3, 7, 9, 9)
    policy, value = network.forward_policy_value(x)
    assert torch.equal(policy, parent(x)) and bool((value == 0).all())  # zero output layer
    torch.nn.init.normal_(network.value_head[2].weight)
    saved = tmp_path/'valued.pt'
    save_checkpoint(saved, network, model_arch='cnn', algorithm='value_calibration')
    loaded = load_checkpoint(saved)
    assert loaded.model_config['cnn_value_arch'] == arch and loaded.network.value_arch == arch
    assert torch.allclose(loaded.network.forward_policy_value(x)[1], network.forward_policy_value(x)[1])
    with pytest.raises(ValueError, match='value_arch differs'):
        initialize(saved, hashlib.sha256(saved.read_bytes()).hexdigest(), {'source': 'conv', 'width': 9})


def test_value_arch_validation():
    for bad in ({'source': 'policy', 'width': 4}, {'source': 'conv', 'width': 0}, {'width': True}, {'source': 'conv', 'width': 4, 'x': 1}):
        with pytest.raises(ValueError):
            CNNQNetwork(cnn_channels=[2], dense_width=8, value_head=True, value_arch=bad)
    legacy = CNNQNetwork(cnn_channels=[2], dense_width=8, value_head=True)
    assert legacy.value_arch is None and isinstance(legacy.value_head, torch.nn.Linear)


@pytest.mark.parametrize('arch', [None, {'source': 'conv', 'width': 8}])
def test_calibrate_fits_a_learnable_target_without_touching_the_actor(arch):
    torch.manual_seed(1)
    network = CNNQNetwork(cnn_channels=[2], dense_width=8, value_head=True, value_arch=arch)
    n = 800
    # Reflection-symmetric observations, so all four calibration views share the target; the target is a
    # fixed linear function of the value head's own input features, hence learnable by either head.
    obs = torch.randn(n, 7, 9, 9)
    obs = (obs + obs.flip(-1) + obs.flip(-2) + obs.flip(-1, -2)) / 2
    with torch.no_grad():
        features = network.value_features(obs)
        score = features @ torch.randn(features.shape[1])
    outcome = torch.sign(score - score.median())
    data = {'obs': obs, 'legal': torch.ones(n, 209, dtype=torch.bool), 'pi': torch.full((n, 209), 1 / 209),
            'outcome': outcome, 'episode': torch.arange(n) // 4}
    before = actor_hash(network)
    report = calibrate(network, data, {'calibration_lr': .01, 'calibration_epochs': 60}, 'cpu', ComputeMeter('cpu'))
    assert actor_hash(network) == before and report['value_arch'] == arch
    assert report['fallback'] is None and report['heldout']['mse'] < report['history'][0]['zero_mse']
    assert report['value_parameters'] == sum(p.numel() for p in network.value_head.parameters())


# ---- path-aware value heads -------------------------------------------------------------------------

def _mirror(position):
    """Left-right mirror: pawn x -> 8 - x, wall head x -> 7 - x; goal rows are unchanged."""
    return Position(pawns=tuple((8 - x, y) for x, y in position["pawns"]),
                    walls_remaining=tuple(position["walls_remaining"]),
                    walls=[{**w, "x": 7 - w["x"]} for w in position["walls"]], turn=position["turn"])


def _random_states(count, seed=5, plies=30):
    import random
    from agent_system.analysis.state import to_position
    from agent_system.training.dqn.alphazero_lite import prefix_action
    rng, states = random.Random(seed), []
    for _ in range(count):
        state = ENGINE.initial_state()
        for _ in range(rng.randrange(plies)):
            action = prefix_action(ENGINE, state, rng)
            if action is None:
                break
            state = ENGINE.apply_action(state, action)
        states.append((state, to_position(state)))
    return states


def test_path_features_follow_rust_distances_and_survive_the_left_right_reflection():
    from agent_system.analysis.state import distances
    from agent_system.runtime.search.puct import path_features
    np.testing.assert_allclose(path_features(ENGINE.initial_state(), ENGINE.topology), [1, 1, 0, 1, 1, 0])
    for state, position in _random_states(40):
        features = path_features(state, ENGINE.topology)
        d1, d2 = distances(state)
        own, other = (d1, d2) if state.current_player == Player.P1 else (d2, d1)
        np.testing.assert_allclose(features[:3] * 8, [own, other, other - own], atol=1e-5)
        mirrored = build_state(_mirror(position))
        np.testing.assert_allclose(path_features(mirrored, ENGINE.topology), features)
        # The calibration reflection used for path-aware heads is exactly this mirror.
        obs = torch.from_numpy(observation(state))[None]
        legal = torch.ones(1, 209, dtype=torch.bool)
        flipped, _, _ = reflect_examples(obs, legal, torch.full((1, 209), 1 / 209), True, False)
        np.testing.assert_array_equal(flipped[0].numpy(), observation(mirrored))


def test_path_value_arch_validation():
    for arch in ({'source': 'none', 'width': 4, 'path': True}, {'source': 'hidden', 'width': 4, 'path': True},
                 {'source': 'conv', 'width': 4, 'path': True}):
        network = CNNQNetwork(cnn_channels=[2], dense_width=8, value_head=True, value_arch=arch)
        assert network.value_arch == arch and network.value_path
    plain = CNNQNetwork(cnn_channels=[2], dense_width=8, value_head=True, value_arch={'source': 'conv', 'width': 4, 'path': False})
    assert plain.value_arch == {'source': 'conv', 'width': 4} and not plain.value_path
    for bad in ({'source': 'none', 'width': 4}, {'source': 'hidden', 'width': 4, 'path': 1}):
        with pytest.raises(ValueError):
            CNNQNetwork(cnn_channels=[2], dense_width=8, value_head=True, value_arch=bad)


@pytest.mark.parametrize('source', ['none', 'hidden', 'conv'])
def test_path_value_head_needs_path_features_and_round_trips(tmp_path, source):
    torch.manual_seed(0)
    arch = {'source': source, 'width': 4, 'path': True}
    parent = CNNQNetwork(cnn_channels=[2], dense_width=8)
    saved = tmp_path/'parent.pt'
    save_checkpoint(saved, parent, model_arch='cnn', algorithm='policy_distillation')
    network = initialize(saved, hashlib.sha256(saved.read_bytes()).hexdigest(), arch)
    assert actor_hash(network) == actor_hash(parent)
    x, path = torch.randn(3, 7, 9, 9), torch.randn(3, 6)
    with pytest.raises(ValueError, match='path features'):
        network.forward_policy_value(x)
    policy, value = network.forward_policy_value(x, path)
    assert torch.equal(policy, parent(x)) and bool((value == 0).all())
    single_policy, single_value = network.forward_policy_value(x[0], path[0])
    assert torch.allclose(single_policy, policy[0], atol=1e-6) and single_value.shape == ()
    for p in network.value_head.parameters():
        torch.nn.init.normal_(p)
    out = tmp_path/'valued.pt'
    save_checkpoint(out, network, model_arch='cnn', algorithm='value_calibration')
    loaded = load_checkpoint(out)
    assert loaded.network.value_arch == arch
    assert torch.allclose(loaded.network.forward_policy_value(x, path)[1], network.forward_policy_value(x, path)[1])
    # The skip sees exactly the path features: changing them changes the value even with a zero MLP.
    with torch.no_grad():
        for p in network.value_head.mlp.parameters():
            p.zero_()
    assert not torch.allclose(network.forward_policy_value(x, path)[1], network.forward_policy_value(x, path + 1)[1])


def test_calibrate_fits_a_path_target_without_touching_the_actor():
    torch.manual_seed(2)
    network = CNNQNetwork(cnn_channels=[2], dense_width=8, value_head=True,
                          value_arch={'source': 'none', 'width': 8, 'path': True})
    n = 1200
    path = torch.randn(n, 6)
    outcome = torch.sign(path[:, 2] + .3 * path[:, 5])
    data = {'obs': torch.randn(n, 7, 9, 9), 'legal': torch.ones(n, 209, dtype=torch.bool),
            'pi': torch.full((n, 209), 1 / 209), 'path': path, 'outcome': outcome, 'episode': torch.arange(n) // 4}
    before = actor_hash(network)
    report = calibrate(network, data, {'calibration_lr': .01, 'calibration_epochs': 40}, 'cpu', ComputeMeter('cpu'))
    assert actor_hash(network) == before and report['fallback'] is None
    assert report['heldout']['mse'] < .5 * report['history'][0]['zero_mse']
    assert report['heldout']['sign_accuracy_nondraw'] > .9
    del data['path']
    with pytest.raises(ValueError, match='path features'):
        calibrate(network, data, {'calibration_lr': .01, 'calibration_epochs': 1}, 'cpu', ComputeMeter('cpu'))


def test_collected_rows_carry_path_features_and_search_passes_them(tmp_path):
    from agent_system.runtime.search.puct import path_features
    torch.set_num_threads(1)
    parent = CNNQNetwork(cnn_channels=[2], dense_width=8)
    saved = tmp_path/'parent.pt'
    save_checkpoint(saved, parent, model_arch='cnn', algorithm='policy_distillation')
    network = initialize(saved, hashlib.sha256(saved.read_bytes()).hexdigest(), {'source': 'none', 'width': 4, 'path': True})
    config = {'rollout_seed': 9, 'random_prefix_max': 4, 'max_plies': 6, 'search': {'simulations': 2},
              'temperature_plies': 2, 'calibration_temperature': .8}
    rows, _, traces, _ = collect(network, config, 0, 2, 'cpu', ComputeMeter('cpu'), calibration=True)
    offset = 0
    for game in traces:
        state = build_state(Position(**game['opening']))
        for wire in game['actions']:
            np.testing.assert_array_equal(rows[offset]['path'], path_features(state, ENGINE.topology))
            state = ENGINE.apply_action(state, Move(**wire).engine_action())
            offset += 1
    assert offset == len(rows)
    with torch.no_grad():
        network.value_head.skip.weight[0, 2] = 5.  # value = tanh(5 * (opponent - own distance) / 8)
    evaluator = TorchEvaluator(network)
    root = ENGINE.initial_state()
    ahead = ENGINE.apply_action(root, next(a for a in ENGINE.legal_actions(root)
                                           if a.kind == 'MovePawn' and a.target_y == 1))
    nodes = [SimpleNamespace(state=s, obs=observation(s), legal=np.ones(209, dtype=bool)) for s in (root, ahead)]
    (_, v_root), (_, v_ahead) = evaluator(nodes)
    # After P1 steps forward, P2 (to move) is one step behind.
    assert v_root == pytest.approx(0, abs=1e-6) and v_ahead == pytest.approx(np.tanh(-5 / 8), abs=1e-5)
    search_batch([root], evaluator, SearchConfig(simulations=3))


class _NoFlip:
    """A batch RNG that never reflects, so a non-equivariant teacher stays learnable."""
    def random(self):
        return .9


def test_distill_learns_visit_targets_and_keeps_the_value_head():
    torch.manual_seed(3)
    torch.set_num_threads(1)
    teacher = CNNQNetwork(cnn_channels=[2], dense_width=8, value_head=True)  # the collector builds an evaluator
    rows, _, _, _ = collect(teacher, {'rollout_seed': 5, 'random_prefix_max': 8, 'max_plies': 12, 'search': {'simulations': 2},
                                      'temperature_plies': 2, 'calibration_temperature': 1.},
                            0, 20, 'cpu', ComputeMeter('cpu'), calibration=True)
    data = row_tensors([{**r, 'outcome': 0.} for r in rows])
    with torch.no_grad():
        data['pi'] = (3 * teacher(data['obs'])).masked_fill(~data['legal'], -torch.inf).softmax(-1)
    student = CNNQNetwork(cnn_channels=[2], dense_width=8, value_head=True,
                          value_arch={'source': 'none', 'width': 4, 'path': True})
    with torch.no_grad():
        for p in student.value_head.parameters():
            torch.nn.init.normal_(p)
    value_before, actor_before = value_head_hash(student), actor_hash(student)
    report = distill(student, data, {'name': 's', 'lr': .01, 'epochs': 30}, 32, 0., 'cpu', ComputeMeter('cpu'), _NoFlip())
    assert report['selected_epoch'] > 0 and len(report['history']) == 31
    assert report['heldout']['cross_entropy'] < report['parent_heldout']['cross_entropy'] - .1
    assert report['heldout']['kl'] == pytest.approx(report['heldout']['cross_entropy'] - report['heldout']['teacher_entropy'])
    assert 0 <= report['heldout']['top1_agreement'] <= 1 and report['validation_games'] == 4
    assert value_head_hash(student) == value_before != '' and actor_hash(student) != actor_before
    assert all(p.requires_grad for p in student.parameters())


def test_distillation_phase_uses_a_fixed_teacher_and_saves_each_student(tmp_path):
    torch.set_num_threads(1)
    parent = CNNQNetwork(cnn_channels=[2], dense_width=8)
    saved = tmp_path/'parent.pt'
    save_checkpoint(saved, parent, model_arch='cnn', algorithm='policy_distillation')
    network = initialize(saved, hashlib.sha256(saved.read_bytes()).hexdigest(), {'source': 'none', 'width': 4, 'path': True})
    with torch.no_grad():
        network.value_head.skip.weight[0, 2] = 2.
    calibrated = tmp_path/'calibrated.pt'
    save_checkpoint(calibrated, network, model_arch='cnn', algorithm='value_calibration',
                    eval_summary={'value_head_status': 'calibrated'})
    config = {'phase': 'distillation', 'parent_checkpoint': str(calibrated),
        'parent_sha256': hashlib.sha256(calibrated.read_bytes()).hexdigest(),
        'value_arch': {'source': 'none', 'width': 4, 'path': True},
        'batch_seed': 4, 'rollout_seed': 13, 'random_prefix_max': 4, 'max_plies': 6, 'games_per_batch': 5,
        'search': {'simulations': 3, 'noise_fraction': 0.}, 'temperature_plies': 2, 'checkpoint_episodes': [10],
        'students': [{'name': 'lr-a', 'lr': 1e-3, 'epochs': 2}, {'name': 'lr-b', 'lr': 1e-2, 'epochs': 1},
                     {'name': 'dist', 'lr': 1e-3, 'epochs': 2, 'input': 'distance'}]}
    cfg = TrainConfig(seed=42, episodes=10, model_arch='cnn', device='cpu', batch_size=8, lr=1e-4, grad_clip_norm=1.)
    output = tmp_path/'distill'
    output.mkdir()
    diagnosed = []
    result = train_alphazero(cfg, config, output, lambda p, r: diagnosed.append((p, r)))
    assert result['actor_sha256'] == result['initial_actor_sha256'] == actor_hash(network)
    assert [p.name for p, _ in diagnosed] == ['ep00010-lr-a.pt', 'ep00010-lr-b.pt', 'ep00010-dist.pt']
    reports = json.loads((output/'distillation.json').read_text())
    assert [r['student']['name'] for r in reports] == ['lr-a', 'lr-b', 'dist']
    assert [r['input'] for r in reports] == ['board', 'board', 'distance']
    assert [load_checkpoint(p).observation_version for p, _ in diagnosed] == ['dqn_obs_cnn_v1'] * 2 + ['dqn_obs_cnn_v2']
    assert result['totals']['distillation_gradient_updates'] == sum(r['gradient_updates'] for r in reports) > 0
    for (path, summary), report in zip(diagnosed, reports):
        loaded = load_checkpoint(path)
        assert loaded.eval_summary['value_head_status'] == 'calibrated'
        assert loaded.eval_summary['policy_distillation']['selected_epoch'] == report['selected_epoch']
        assert value_head_hash(loaded.network) == value_head_hash(network)
        assert loaded.training_step == report['gradient_updates']
    data = [torch.load(f) for f in sorted((output/'training-data').glob('*.pt'))]
    assert all(d['distance'].shape == (len(d['obs']), 4, 9, 9) for d in data)
    assert sum(len(d['obs']) for d in data) == reports[0]['train_examples'] + reports[0]['validation_examples']
    assert all(bool(torch.allclose(d['pi'].sum(-1), torch.ones(len(d['pi'])))) for d in data)
    for bad in ({'checkpoint_episodes': [5, 10]}, {'students': []},
                {'students': [{'name': 'x', 'lr': 1e-3, 'epochs': 1}] * 2}, {'phase': 'other'},
                {'students': [{'name': 'x', 'lr': 1e-3, 'epochs': 1, 'input': 'paths'}]}):
        with pytest.raises(ValueError):
            train_alphazero(cfg, {**config, **bad}, tmp_path/'unused', lambda p, r: None)


def test_dual_target_teacher_records_both_targets_and_students_pick_one(tmp_path):
    torch.set_num_threads(1)
    parent = CNNQNetwork(cnn_channels=[2], dense_width=8)
    saved = tmp_path/'parent.pt'
    save_checkpoint(saved, parent, model_arch='cnn', algorithm='policy_distillation')
    network = initialize(saved, hashlib.sha256(saved.read_bytes()).hexdigest(), {'source': 'none', 'width': 4, 'path': True})
    calibrated = tmp_path/'calibrated.pt'
    save_checkpoint(calibrated, network, model_arch='cnn', algorithm='value_calibration',
                    eval_summary={'value_head_status': 'calibrated'})
    base = {'phase': 'distillation', 'parent_checkpoint': str(calibrated),
        'parent_sha256': hashlib.sha256(calibrated.read_bytes()).hexdigest(),
        'value_arch': {'source': 'none', 'width': 4, 'path': True},
        'batch_seed': 4, 'rollout_seed': 13, 'random_prefix_max': 4, 'max_plies': 6, 'games_per_batch': 5,
        'search': {'simulations': 4, 'noise_fraction': 0.}, 'temperature_plies': 2, 'checkpoint_episodes': [10],
        'students': [{'name': 'puct', 'lr': 1e-3, 'epochs': 2}]}
    config = {**base, 'targets': {'behavior': 'alternate', 'gumbel': {'max_considered': 4}},
              'students': [{'name': 'puct', 'lr': 1e-3, 'epochs': 2},
                           {'name': 'gumbel', 'lr': 1e-3, 'epochs': 2, 'target': 'gumbel'}]}
    cfg = TrainConfig(seed=42, episodes=10, model_arch='cnn', device='cpu', batch_size=8, lr=1e-4, grad_clip_norm=1.)
    runs = {}
    for name, c in (('single', base), ('dual', config)):
        (tmp_path/name).mkdir()
        runs[name] = train_alphazero(cfg, c, tmp_path/name, lambda p, r: None)
    reports = json.loads((tmp_path/'dual'/'distillation.json').read_text())
    assert [r['target'] for r in reports] == ['puct', 'gumbel']
    assert reports[0]['train_examples'] == reports[1]['train_examples']  # same positions, different targets
    assert reports[0]['history'][0]['cross_entropy'] != reports[1]['history'][0]['cross_entropy']
    totals = runs['dual']['totals']
    assert totals['gumbel_simulations'] == 4 * totals['training_examples']
    assert 0 < totals['gumbel_actor_plies'] < totals['training_examples']  # odd episodes act with Gumbel
    data = [torch.load(f) for f in sorted((tmp_path/'dual'/'training-data').glob('*.pt'))]
    for d in data:
        assert bool(torch.allclose(d['pi_gumbel'].sum(-1), torch.ones(len(d['pi_gumbel']))))
        assert not bool(d['pi_gumbel'].masked_select(~d['legal']).any())
    single = [torch.load(f) for f in sorted((tmp_path/'single'/'training-data').glob('*.pt'))]
    assert all('pi_gumbel' not in d for d in single)
    # Episodes acted by PUCT replay the PUCT-only teacher exactly: Gumbel noise has its own stream.
    games = lambda run: {g['episode']: g['actions'] for g in map(json.loads, gzip.open(tmp_path/run/'training-games.jsonl.gz', 'rt'))}
    a, b = games('single'), games('dual')
    assert all(a[e] == b[e] for e in a if e % 2 == 1)  # episode = index + 1: even index acts with PUCT
    for bad in ({**base, 'students': [{'name': 'g', 'lr': 1e-3, 'epochs': 1, 'target': 'gumbel'}]},
                {**config, 'targets': {'behavior': 'random'}},
                {**config, 'students': [{'name': 'g', 'lr': 1e-3, 'epochs': 1, 'target': 'visits'}]}):
        with pytest.raises(ValueError):
            train_alphazero(cfg, bad, tmp_path/'unused', lambda p, r: None)

# ---- dqn_obs_cnn_v2: engine distance planes --------------------------------------------------------

def _flip_y(position):
    """Top-bottom mirror with the seats swapped: the player to move keeps a goal row on the far side."""
    (x1, y1), (x2, y2) = position["pawns"]
    w1, w2 = position["walls_remaining"]
    return Position(pawns=((x2, 8 - y2), (x1, 8 - y1)), walls_remaining=(w2, w1),
                    walls=[{**w, "y": 7 - w["y"]} for w in position["walls"]], turn=3 - position["turn"])


def test_distance_planes_follow_the_engine_and_reflect_with_the_board():
    from quoridor_engine import calculation
    from agent_system.training.dqn.distillation import reflect_batch
    from agent_system.training.dqn.observation_cnn import (CNN_V2_CHANNELS, DISTANCE_SCALE, distance_planes,
                                                           encode_observation_cnn_v2)
    planes = distance_planes(ENGINE.initial_state())
    # P1 to move from (4, 0): goal row y = 8; the only shortest path is the x = 4 column.
    np.testing.assert_allclose(planes[0], np.tile((8 - np.arange(9)) / DISTANCE_SCALE, (9, 1)))
    np.testing.assert_allclose(planes[1], np.tile(np.arange(9) / DISTANCE_SCALE, (9, 1)))
    assert planes[2].sum() == planes[3].sum() == 9 and planes[2][4].all() and planes[3][4].all()
    walled = 0
    for state, position in _random_states(60, seed=11, plies=60):
        planes = distance_planes(state)
        for k, player in enumerate((state.current_player, state.current_player.opponent())):
            x, y = state.pawn_pos(player)
            best = calculation.shortest_path_len(state, player, ENGINE.topology)
            assert planes[k][x][y] * DISTANCE_SCALE == pytest.approx(best)
            assert planes[2 + k][x][y] == 1 and planes[2 + k].sum() >= best + 1
        walled += len(position["walls"]) > 4
        obs = torch.tensor([encode_observation_cnn_v2(state)])
        assert obs.shape == (1, CNN_V2_CHANNELS, 9, 9)
        legal = torch.zeros(1, 209, dtype=torch.bool)
        for flip_x, flip_y, mirror in ((True, False, _mirror), (False, True, _flip_y)):
            expected = torch.tensor([encode_observation_cnn_v2(build_state(mirror(position)))])
            reflected, _, _ = reflect_batch(obs, legal, torch.zeros(1, dtype=torch.long), flip_x, flip_y)
            torch.testing.assert_close(reflected, expected)
    assert walled >= 10


def test_widened_networks_match_their_parent_and_round_trip_as_v2():
    from agent_system.runtime.inference.dqn import DQNInference
    from agent_system.training.dqn.alphazero_lite import widen_input
    from agent_system.training.dqn.observation_cnn import encode_observation_cnn_v2
    torch.manual_seed(3)
    for variant, channels in (("baseline", [4, 4]), ("deep", [4, 4, 4]), ("resnet", [4, 4, 4])):
        parent = CNNQNetwork(cnn_channels=channels, dense_width=8, variant=variant, value_head=True,
                             value_arch={"source": "none", "width": 4, "path": True})
        wide = widen_input(parent, 11)
        x = torch.randn(5, 7, 9, 9)
        torch.testing.assert_close(wide(torch.cat((x, torch.randn(5, 4, 9, 9)), 1)), parent(x))
        assert value_head_hash(wide) == value_head_hash(parent)
    import tempfile, pathlib
    path = pathlib.Path(tempfile.mkdtemp()) / 'wide.pt'
    save_checkpoint(path, wide, model_arch='cnn', algorithm='alphazero_lite',
                    eval_summary={'value_head_status': 'calibrated'})
    loaded = load_checkpoint(path)
    assert loaded.observation_version == 'dqn_obs_cnn_v2' and loaded.network.in_channels == 11
    inference = DQNInference(path, hashlib.sha256(path.read_bytes()).hexdigest(), 'cpu')
    assert inference.encoder is encode_observation_cnn_v2
    state = ENGINE.initial_state()
    [result] = search_batch([state], TorchEvaluator(wide), SearchConfig(simulations=4), engine=ENGINE)
    assert result.distribution.sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        widen_input(wide, 7)


def test_a_tower_searches_recalibrates_and_diagnoses_like_every_other_policy(tmp_path):
    from agent_system.analysis.neural import Runner
    from agent_system.runtime.search import rust
    torch.set_num_threads(1)
    torch.manual_seed(5)
    arch = {"source": "tower", "width": 4, "path": True}
    net = CNNQNetwork(in_channels=11, cnn_channels=[4] * 3, dense_width=8, variant="tower", value_head=True, value_arch=arch)
    net(torch.randn(16, 11, 9, 9))
    net.eval()
    path = tmp_path/'tower.pt'
    save_checkpoint(path, net, model_arch='cnn', algorithm='alphazero_lite', eval_summary={'value_head_status': 'calibrated'})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    parent = initialize(path, digest)
    state = ENGINE.initial_state()
    [python] = search_batch([state], TorchEvaluator(parent), SearchConfig(simulations=16), engine=ENGINE)
    [fast] = rust.search_batch([state], TorchEvaluator(parent), SearchConfig(simulations=16))
    assert python.action_id == fast.action_id and python.root.visits.tolist() == fast.root.visits.tolist()
    _, logits, _, captured = Runner(str(path), digest).forward(state, layer='head.1')
    assert logits.shape == (209,) and captured['head.1'].shape == (8,)
    config = {'phase': 'calibration', 'parent_checkpoint': str(path), 'parent_sha256': digest, 'value_arch': arch,
        'value_reset': True, 'calibration_greedy': False, 'batch_seed': 42, 'rollout_seed': 711, 'random_prefix_max': 4,
        'max_plies': 8, 'search': {'simulations': 2}, 'temperature_plies': 2, 'games_per_batch': 5,
        'calibration_epochs': 2, 'calibration_lr': .001, 'checkpoint_episodes': [10]}
    output = tmp_path/'value'
    output.mkdir()
    cfg = TrainConfig(seed=42, episodes=10, model_arch='cnn', device='cpu', batch_size=4, lr=1e-4, grad_clip_norm=1.)
    saved = []
    result = train_alphazero(cfg, config, output, lambda p, r: saved.append(p))
    assert result['actor_sha256'] == actor_hash(net)  # weights and BatchNorm statistics of the actor are untouched
    assert load_checkpoint(saved[0]).network.value_arch == arch


def test_value_round_recalibrates_a_distance_plane_student_under_a_fresh_head(tmp_path):
    """Value round of the value/policy alternation: a v2 (11-plane) student with a path-only head gets a new
    hidden + path head fitted on its own self-play games; its actor is unchanged and the old head is scored on
    the same withheld games."""
    from agent_system.training.dqn.alphazero_lite import widen_input
    torch.set_num_threads(1)
    torch.manual_seed(4)
    old = {"source": "none", "width": 4, "path": True}
    student = widen_input(CNNQNetwork(cnn_channels=[2], dense_width=8, value_head=True, value_arch=old), 11)
    path = tmp_path/'student.pt'
    save_checkpoint(path, student, model_arch='cnn', algorithm='alphazero_lite', eval_summary={'value_head_status': 'calibrated'})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    new = {"source": "hidden", "width": 4, "path": True}
    config = {'phase': 'calibration', 'parent_checkpoint': str(path), 'parent_sha256': digest, 'value_arch': new,
        'value_reset': True, 'calibration_greedy': False, 'batch_seed': 42, 'rollout_seed': 711, 'random_prefix_max': 4,
        'max_plies': 8, 'search': {'simulations': 2}, 'temperature_plies': 2, 'games_per_batch': 5,
        'calibration_epochs': 2, 'calibration_lr': .001, 'checkpoint_episodes': [10]}
    with pytest.raises(ValueError):  # without value_reset the parent's head must match value_arch
        initialize(path, digest, new)
    output = tmp_path/'value'
    output.mkdir()
    cfg = TrainConfig(seed=42, episodes=10, model_arch='cnn', device='cpu', batch_size=4, lr=1e-4, grad_clip_norm=1.)
    saved = []
    result = train_alphazero(cfg, config, output, lambda p, r: saved.append(p))
    assert result['actor_sha256'] == actor_hash(student)
    loaded = load_checkpoint(saved[0])
    assert loaded.observation_version == 'dqn_obs_cnn_v2' and loaded.network.value_arch == new
    assert loaded.eval_summary['value_head_status'] == 'calibrated'
    report = json.loads((output/'calibration.json').read_text())
    assert set(report['parent_head_heldout']) >= {'mse', 'zero_mse'} and report['heldout']['mse'] >= 0
    with gzip.open(output/'training-games.jsonl.gz', 'rt') as stream:
        assert len([json.loads(line) for line in stream]) == 10
    x = torch.randn(3, 11, 9, 9)
    torch.testing.assert_close(loaded.network(x), student(x))
    # The same value round on stored games (here the ones just saved) plays no new games.
    files = sorted(str(f) for f in (output/'training-data').glob('games*.pt'))
    stored = tmp_path/'stored'
    stored.mkdir()
    again = []
    result = train_alphazero(cfg, dict(config, calibration_data=files), stored, lambda p, r: again.append(p))
    report2 = json.loads((stored/'calibration.json').read_text())
    assert report2['source'] == {'files': 2, 'games': 10, 'positions': report['train_examples'] + report['validation_examples']}
    assert result['actor_sha256'] == actor_hash(student) and not (stored/'training-games.jsonl.gz').exists()
    assert load_checkpoint(again[0]).network.value_arch == new
    with pytest.raises(ValueError):
        train_alphazero(cfg, dict(config, phase='selfplay'), tmp_path/'nope', lambda p, r: None)


def test_calibration_greedy_flag_controls_the_greedy_games():
    network = CNNQNetwork(cnn_channels=[2], dense_width=8, value_head=True)
    base = {'rollout_seed': 7, 'random_prefix_max': 0, 'max_plies': 2, 'search': {'simulations': 1},
            'temperature_plies': 0, 'calibration_temperature': 1.}
    from agent_system.training.dqn import alphazero_lite
    seats = {}
    real = alphazero_lite.GreedyOpponent.select_action_id
    for flag in (True, False):
        calls = []
        alphazero_lite.GreedyOpponent.select_action_id = lambda self, *a, calls=calls: calls.append(1) or real(self, *a)
        try:
            collect(network, dict(base, calibration_greedy=flag), 0, 4, 'cpu', ComputeMeter('cpu'), calibration=True)
        finally:
            alphazero_lite.GreedyOpponent.select_action_id = real
        seats[flag] = len(calls)
    assert seats[True] > 0 and seats[False] == 0


def _evaluate(evaluator, states):
    from agent_system.runtime.search.puct import path_features
    from agent_system.training.dqn.alphazero_lite import mask
    inputs = lambda: (np.stack([observation(x) for x in states]), np.stack([mask(ENGINE, x) for x in states]),
                      np.stack([path_features(x, ENGINE.topology) for x in states]))
    return evaluator.evaluate(inputs, len(states))


def test_mirror_averaging_is_the_mean_over_the_mirror_pair_and_mirror_equivariant():
    from agent_system.training.dqn.distillation import reflection_permutation
    torch.manual_seed(11)
    network = CNNQNetwork(cnn_channels=[4], dense_width=8, value_head=True,
                          value_arch={"source": "hidden", "width": 4, "path": True}).eval()
    plain, mirrored = TorchEvaluator(network), TorchEvaluator(network, mirror=True)
    perm = reflection_permutation(True, False).numpy()
    pairs = _random_states(12, seed=9)
    states = [state for state, _ in pairs]
    images = [build_state(_mirror(position)) for _, position in pairs]
    p, v = _evaluate(plain, states)
    pm, vm = _evaluate(plain, images)
    q, w = _evaluate(mirrored, states)
    qm, wm = _evaluate(mirrored, images)
    np.testing.assert_allclose(q, (p + pm[:, perm]) / 2, atol=1e-5)
    np.testing.assert_allclose(w, (v + vm) / 2, atol=1e-5)
    # Averaged outputs are exactly mirror-equivariant, and legal moves keep all the probability.
    np.testing.assert_allclose(qm, q[:, perm], atol=1e-5)
    np.testing.assert_allclose(wm, w, atol=1e-5)
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-5)
    assert mirrored.stats['model_evaluations'] == 24 and q.shape == (12, 209) and w.shape == (12,)
