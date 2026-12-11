"""The Rust search (``agent_system.runtime.search.rust``) against the Python reference search.

PUCT must match bit for bit: visits, value sums, priors, counters and the chosen action. Gumbel uses
``exp``/``log``, which numpy (SIMD) and the system math library may round differently in the last bit, so
its trees are compared with a tolerance and the chosen actions must agree.
"""
import random

import numpy as np
import pytest
import torch
import quoridor_engine as qe

from agent_system.analysis.state import ENGINE
from agent_system.runtime.search import gumbel as py_gumbel
from agent_system.runtime.search import puct as py_puct
from agent_system.runtime.search import rust
from agent_system.runtime.search.gumbel import GumbelConfig, considered_visits
from agent_system.runtime.search.puct import (
    PathValueEvaluator, SearchConfig, TorchEvaluator, path_raw,
)
from agent_system.training.dqn.action_space import encode_engine_action
from agent_system.training.dqn.alphazero_lite import prefix_action
from agent_system.training.dqn.model import CNNQNetwork
from agent_system.training.dqn.observation_cnn import distance_planes, encode_observation_cnn


def random_states(count, seed=11, plies=60):
    rng, states = random.Random(seed), []
    while len(states) < count:
        state = ENGINE.initial_state()
        for _ in range(rng.randrange(plies)):
            action = prefix_action(ENGINE, state, rng)
            if action is None:
                break
            state = ENGINE.apply_action(state, action)
        states.append(state)
    return states


def network(channels, path=True, seed=0):
    torch.manual_seed(seed)
    net = CNNQNetwork(in_channels=channels, cnn_channels=[4], dense_width=16, value_head=True,
                      value_arch={"source": "none" if path else "conv", "width": 8, "path": path})
    net.eval()
    return net


def assert_same_root(a, b, exact=True):
    assert a.terminal == b.terminal
    np.testing.assert_array_equal(a.ids, b.ids)
    np.testing.assert_array_equal(a.visits, b.visits)
    if a.terminal:
        return
    if exact:
        np.testing.assert_array_equal(a.prior, b.prior)
        np.testing.assert_array_equal(a.value_sum, b.value_sum)
        assert a.value == b.value
    else:
        np.testing.assert_allclose(a.prior, b.prior, rtol=0, atol=1e-15)
        np.testing.assert_allclose(a.value_sum, b.value_sum, rtol=0, atol=1e-9)


def test_inputs_match_the_python_encoders():
    topology = ENGINE.topology
    for state in random_states(40, seed=3, plies=80):
        data = qe.search_inputs(state)
        obs = np.frombuffer(data["observation"], dtype="<f4").reshape(7, 9, 9)
        np.testing.assert_array_equal(obs, np.asarray(encode_observation_cnn(state), dtype=np.float32))
        dist = np.frombuffer(data["distance"], dtype="<f4").reshape(4, 9, 9)
        np.testing.assert_array_equal(dist, distance_planes(state, topology))
        assert tuple(data["path_raw"]) == tuple(path_raw(state, topology))
        assert data["ids"] == sorted(encode_engine_action(a) for a in ENGINE.legal_actions(state))


def test_pairwise_sum_and_schedule_match_numpy_and_python():
    rng = np.random.default_rng(0)
    for n in list(range(1, 300)) + [511, 1000]:
        values = rng.random(n) * rng.choice([1e-6, 1., 1e6], size=n)
        assert qe.pairwise_sum(values.tolist()) == float(values.sum())
    for m in range(1, 20):
        for n in (1, 2, 7, 50, 100, 200, 400):
            assert tuple(qe.considered_visits(m, n)) == considered_visits(m, n)


@pytest.mark.parametrize("channels,path", [(7, False), (11, True)])
def test_puct_matches_python_bit_for_bit(channels, path):
    net = network(channels, path)
    states = random_states(12)
    for sims in (1, 37, 100):
        config = SearchConfig(simulations=sims)
        py_eval, rs_eval = TorchEvaluator(net), TorchEvaluator(net)
        expected = py_puct.search_batch(states, py_eval, config)
        got = rust.search_batch(states, rs_eval, config)
        for e, g in zip(expected, got):
            assert_same_root(e.root, g.root)
            assert e.stats == g.stats
            assert e.action_id == g.action_id and e.ranked_indices == g.ranked_indices
            np.testing.assert_array_equal(e.distribution, g.distribution)
            assert e.details() == g.details()
        assert py_eval.stats["model_evaluations"] == rs_eval.stats["model_evaluations"]
        assert py_eval.stats["forward_batches"] == rs_eval.stats["forward_batches"]


def test_puct_root_noise_and_terminal_roots_match():
    net = network(11)
    terminal = ENGINE.apply_action(qe.RawState(4, 7, 4, 4, 10, 10, 0, 0, 0, 0, qe.Player.P1), qe.Action.move_pawn(qe.Player.P1, 4, 8))
    states = random_states(5) + [terminal]
    config = SearchConfig(simulations=60, noise_fraction=.25, dirichlet_alpha=.3)
    expected = py_puct.search_batch(states, TorchEvaluator(net), config, rngs=[np.random.default_rng(i) for i in range(6)])
    got = rust.search_batch(states, TorchEvaluator(net), config, rngs=[np.random.default_rng(i) for i in range(6)])
    for e, g in zip(expected, got):
        assert_same_root(e.root, g.root)
        assert e.stats == g.stats
    with pytest.raises(ValueError):
        rust.search_batch(states, TorchEvaluator(net), config)


def test_path_value_evaluator_matches():
    net = network(11)
    states = random_states(6, seed=5)
    config = SearchConfig(simulations=50)
    expected = py_puct.search_batch(states, PathValueEvaluator(net), config)
    got = rust.search_batch(states, PathValueEvaluator(net), config)
    for e, g in zip(expected, got):
        assert_same_root(e.root, g.root)


def test_repetition_and_depth_limit_counters_match():
    net = network(7, path=False)
    states = random_states(6, seed=9)
    config = SearchConfig(simulations=80, max_depth=2, c_puct=.05)
    limited = 0
    for e, g in zip(py_puct.search_batch(states, TorchEvaluator(net), config),
                    rust.search_batch(states, TorchEvaluator(net), config)):
        assert_same_root(e.root, g.root)
        assert e.stats == g.stats
        limited += g.stats["depth_limit_leaves"]
    assert limited > 0


@pytest.mark.parametrize("sims", [16, 50, 100])
def test_gumbel_matches_python(sims):
    net = network(11)
    states = random_states(12, seed=21)
    config = GumbelConfig(simulations=sims)
    expected = py_gumbel.gumbel_search_batch(states, TorchEvaluator(net), config, rngs=[np.random.default_rng(i) for i in range(12)])
    got = rust.gumbel_search_batch(states, TorchEvaluator(net), config, rngs=[np.random.default_rng(i) for i in range(12)])
    for e, g in zip(expected, got):
        assert_same_root(e.root, g.root, exact=False)
        np.testing.assert_array_equal(e.gumbel, g.gumbel)
        assert e.stats == g.stats
        assert e.action_id == g.action_id
        np.testing.assert_allclose(e.policy, g.policy, rtol=0, atol=1e-6)


def test_actions_decode_like_the_engine():
    net = network(7, path=False)
    [state] = random_states(1, seed=2)
    [e] = py_puct.search_batch([state], TorchEvaluator(net), SearchConfig(simulations=5))
    [g] = rust.search_batch([state], TorchEvaluator(net), SearchConfig(simulations=5))
    assert [encode_engine_action(a) for a in g.root.actions] == [encode_engine_action(a) for a in e.root.actions]
    assert [repr(a) for a in g.root.actions] == [repr(a) for a in e.root.actions]
