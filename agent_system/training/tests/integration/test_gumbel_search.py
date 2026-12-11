"""Gumbel AlphaZero search: Sequential Halving schedule, completed Q, legality and low-prior discovery."""
import gzip
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from agent_system.analysis.state import ENGINE, Move, Position, build_state
from agent_system.runtime.search.gumbel import (
    GumbelConfig, completed_q, considered_visits, gumbel_search_batch, improved_policy, mixed_value,
)
from agent_system.runtime.search.puct import SearchConfig, search_batch
from agent_system.training.dqn.action_space import encode_engine_action


def uniform(nodes):
    return [(n.legal.astype(float) / n.legal.sum(), 0.) for n in nodes]


def rngs(count, seed=0):
    return [np.random.default_rng(seed + i) for i in range(count)]


def test_sequential_halving_schedule_matches_the_reference_implementation():
    # m = 4, n = 8: one visit each to 4 actions, then 2 phases of 2 visits... to the best 2.
    assert considered_visits(4, 8) == (0, 0, 0, 0, 1, 1, 2, 2)
    # m = 16, n = 50: phases of 16x1, 8x1, 4x3 visits, then the last 2 actions share the rest.
    assert considered_visits(16, 50) == tuple([0] * 16 + [1] * 8 + [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]
                                              + [5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11])
    assert considered_visits(1, 5) == (0, 1, 2, 3, 4)
    for m, n in ((16, 200), (16, 400), (8, 100), (2, 7), (16, 10)):
        sequence = considered_visits(m, n)
        assert len(sequence) == n and sequence[0] == 0
        # Every entry is a visit count some still-considered action holds: never skips ahead.
        assert all(b <= a + 1 for a, b in zip(sequence, sequence[1:]) if b > a)


def test_mixed_value_and_completed_q_follow_the_paper():
    node = SimpleNamespace(prior=np.array([.5, .3, .2]), visits=np.array([2, 0, 1]),
                           value=.2, q=lambda: np.array([.5, 0., -.5]))
    v_mix = (.2 + 3 * (.5 * .5 + .2 * -.5) / .7) / 4
    assert mixed_value(node) == pytest.approx(v_mix)
    config = GumbelConfig()
    completed = np.array([.5, v_mix, -.5])
    expected = (50 + 2) * .1 * (completed + .5)
    np.testing.assert_allclose(completed_q(node, config), expected)
    policy = improved_policy(node, config)
    np.testing.assert_allclose(policy, np.exp(np.log(node.prior) + expected) / np.exp(np.log(node.prior) + expected).sum())
    fresh = SimpleNamespace(prior=np.array([.7, .3]), visits=np.zeros(2, dtype=int), value=-.4, q=lambda: np.zeros(2))
    assert mixed_value(fresh) == -.4
    np.testing.assert_allclose(improved_policy(fresh, config), fresh.prior)  # unvisited: pi' = prior


def test_budget_coverage_legality_and_batch_equivalence():
    states = [ENGINE.initial_state(), build_state(Position(pawns=((2, 3), (6, 5)), turn=2))]
    config = GumbelConfig(simulations=40, max_considered=8)
    batch = gumbel_search_batch(states, uniform, config, rngs=rngs(2))
    for k, (state, result) in enumerate(zip(states, batch)):
        single = gumbel_search_batch([state], uniform, config, rngs=[np.random.default_rng(k)])[0]
        legal = {encode_engine_action(a) for a in ENGINE.legal_actions(state)}
        assert result.action_id in legal
        assert result.root.visits.sum() == result.stats['simulations'] == 40
        assert (result.root.visits > 0).sum() == 8  # Gumbel-Top-k: exactly m root actions
        assert result.root.visits[result.action_index] == result.root.visits.max()
        assert result.policy.sum() == pytest.approx(1.) and result.distribution.sum() == pytest.approx(1.)
        assert all(result.policy[i] == 0 for i in range(209) if i not in legal)
        np.testing.assert_array_equal(result.root.visits, single.root.visits)
        assert result.action_id == single.action_id and result.ranked_indices[0] == result.action_index
    with pytest.raises(ValueError, match='one RNG per root'):
        gumbel_search_batch(states, uniform, config, rngs=rngs(1))


def test_gumbel_noise_is_the_only_randomness():
    state = ENGINE.initial_state()
    config = GumbelConfig(simulations=30)
    a, b = (gumbel_search_batch([state], uniform, config, rngs=[np.random.default_rng(7)])[0] for _ in range(2))
    np.testing.assert_array_equal(a.root.visits, b.root.visits)
    deterministic = GumbelConfig(simulations=30, gumbel_scale=0.)
    c = gumbel_search_batch([state], uniform, deterministic, rngs=[np.random.default_rng(1)])[0]
    d = gumbel_search_batch([state], uniform, deterministic, rngs=[np.random.default_rng(2)])[0]
    np.testing.assert_array_equal(c.root.visits, d.root.visits)


@pytest.mark.parametrize('seat', [1, 2])
def test_winning_move_and_terminal_root(seat):
    state = build_state(Position(pawns=((3, 7), (4, 3)) if seat == 1 else ((4, 5), (3, 1)), turn=seat))
    win = encode_engine_action(Move(type='pawn', target=(3, 8 if seat == 1 else 0), player=seat).engine_action())
    def only_win(nodes):
        out = []
        for n in nodes:
            p = np.zeros(209)
            p[win if win in n.ids else n.ids[0]] = 1.
            out.append((p, -.9))
        return out
    result = gumbel_search_batch([state], only_win, GumbelConfig(simulations=20), rngs=rngs(1))[0]
    assert result.action_id == win and result.root.q()[result.action_index] == 1.
    terminal = ENGINE.apply_action(state, result.root.actions[result.action_index])
    done = gumbel_search_batch([terminal], lambda nodes: pytest.fail('terminal must not call network'),
                               rngs=rngs(1))[0]
    assert done.stats['simulations'] == 0 and done.policy.sum() == 0


def test_low_prior_winning_move_found_where_puct_misses_it():
    # The policy puts 90% on a sideways step and 2% on the winning step: with 16 simulations PUCT never tries
    # the win, Gumbel (no noise, m = 16) visits every top-16 action once and its completed Q picks the win.
    state = build_state(Position(pawns=((3, 7), (4, 3)), turn=1))
    win = encode_engine_action(Move(type='pawn', target=(3, 8), player=1).engine_action())
    side = encode_engine_action(Move(type='pawn', target=(2, 7), player=1).engine_action())
    def skewed(nodes):
        out = []
        for n in nodes:
            if win in n.ids and side in n.ids:
                p = np.where(n.legal, .08 / (n.legal.sum() - 2), 0.)
                p[side], p[win] = .9, .02
            else:
                p = n.legal.astype(float) / n.legal.sum()
            out.append((p, 0.))
        return out
    puct = search_batch([state], skewed, SearchConfig(simulations=16))[0]
    win_index = int(np.nonzero(puct.root.ids == win)[0][0])
    assert puct.action_id != win and puct.root.visits[win_index] == 0
    gumbel = gumbel_search_batch([state], skewed, GumbelConfig(simulations=16, gumbel_scale=0.), rngs=rngs(1))[0]
    assert gumbel.action_id == win
    assert gumbel.policy[win] > gumbel.policy[side]  # the improved policy moves mass to the win
