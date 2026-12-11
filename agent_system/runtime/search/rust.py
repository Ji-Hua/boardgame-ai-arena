"""PUCT and Gumbel AlphaZero search with the tree in the Rust engine (``quoridor_engine.SearchBatch``).

Drop-in replacements for ``puct.search_batch`` and ``gumbel.gumbel_search_batch``: same arguments, same
``SearchResult`` / ``GumbelResult``. Rust owns the trees, legal actions, selection, backups, leaf
adjudication and the network inputs (v1 planes, v2 distance planes, shortest-path inputs); Python keeps
the network and the random streams (Dirichlet and Gumbel noise are drawn here with the caller's RNGs,
exactly as the Python search draws them).

PUCT results equal the Python search bit for bit. Gumbel results equal it up to the rounding of
``exp``/``log``, which numpy and the system math library may round differently in the last bit.
Evaluators must offer ``evaluate(inputs, count)`` (``TorchEvaluator``, ``PathValueEvaluator``).
"""
from __future__ import annotations

import numpy as np
from quoridor_engine import SearchBatch

from agent_system.runtime.search.gumbel import GumbelConfig, GumbelResult
from agent_system.runtime.search.puct import Node, SearchConfig, SearchResult, path_features_from_raw
from agent_system.training.dqn.action_space import ACTION_COUNT, decode_action_id
from agent_system.training.dqn.observation_cnn import (
    CNN_BOARD_SIZE, CNN_CHANNELS, CNN_V2_CHANNELS, DISTANCE_PLANES,
)


class RootStats:
    """A finished Rust search root, with the attributes ``SearchResult`` and ``GumbelResult`` read from a
    ``Node``: state, player, terminal, ids, prior, visits, value_sum, value, q() and actions."""

    q = Node.q

    def __init__(self, state, data):
        self.state, self.player, self.terminal = state, state.current_player, bool(data["terminal"])
        self.ids = np.asarray(data["ids"], dtype=np.int64)
        self.prior = np.frombuffer(data["prior"], dtype="<f8").copy() if data["prior"] else None
        self.visits = np.asarray(data["visits"], dtype=np.int64)
        self.value_sum = np.frombuffer(data["value_sum"], dtype="<f8").copy()
        self.value = data["value"]
        self.node_count = data["node_count"]
        self._actions = None

    @property
    def actions(self):
        if self._actions is None:
            self._actions = [decode_action_id(int(i), self.player) for i in self.ids]
        return self._actions


def _leaf_inputs(leaves, distance, evaluator):
    count = leaves["count"]
    shape = (count, CNN_CHANNELS, CNN_BOARD_SIZE, CNN_BOARD_SIZE)
    obs = np.frombuffer(leaves["observation"], dtype="<f4").reshape(shape)
    if distance:
        planes = np.frombuffer(leaves["distance"], dtype="<f4").reshape(count, DISTANCE_PLANES, CNN_BOARD_SIZE, CNN_BOARD_SIZE)
        obs = np.concatenate((obs, planes), axis=1)
    else:
        obs = obs.copy()
    legal = np.frombuffer(leaves["legal"], dtype=np.uint8).reshape(count, ACTION_COUNT).astype(np.bool_)
    raws = leaves.get("path_raw")
    if raws is None:
        return obs, legal, None
    if getattr(evaluator, "path_input", "features") == "raw":  # PathValueEvaluator: values from the raw inputs
        return obs, legal, raws
    return obs, legal, np.stack([path_features_from_raw(r) for r in raws])


def _run(batch, states, evaluator, distance):
    while (leaves := batch.request()) is not None:
        count = leaves["count"]
        probs, values = evaluator.evaluate(lambda: _leaf_inputs(leaves, distance, evaluator), count)
        # float64 on the wire: float32 network outputs widen exactly, path values stay float64.
        probs = np.ascontiguousarray(probs, dtype="<f8")
        values = np.ascontiguousarray(np.asarray(values, dtype=np.float64).reshape(count), dtype="<f8")
        if probs.shape != (count, ACTION_COUNT):
            raise ValueError("Evaluator batch size mismatch")
        batch.respond(probs.tobytes(), values.tobytes())
    roots = [batch.root(i) for i in range(len(states))]
    return [(RootStats(s, r), r) for s, r in zip(states, roots)]


def _batch(states, evaluator, algorithm, config, **kwargs):
    distance = getattr(evaluator.network, "in_channels", None) == CNN_V2_CHANNELS
    path = bool(getattr(evaluator, "needs_path", False))
    batch = SearchBatch(list(states), algorithm, config.simulations, max_depth=config.max_depth,
                        distance=distance, path=path, **kwargs)
    return batch, distance


def search_batch(states, evaluator, config=None, *, rngs=None, engine=None):
    """``puct.search_batch`` with the tree in Rust. ``engine`` is accepted for compatibility; the Rust search
    always uses the standard rule engine."""
    config = config or SearchConfig()
    states = list(states)
    batch, distance = _batch(states, evaluator, "puct", config, c_puct=config.c_puct)
    if config.noise_fraction:
        if rngs is None:
            raise ValueError("Self-play noise requires explicit per-game RNGs")
        for i, n in enumerate(batch.root_action_counts()):
            if n:
                batch.set_root_noise(i, config.noise_fraction, rngs[i].dirichlet(np.full(n, config.dirichlet_alpha)).tolist())
    return [SearchResult(root, dict(data["stats"])) for root, data in _run(batch, states, evaluator, distance)]


def gumbel_search_batch(states, evaluator, config=None, *, rngs, engine=None):
    """``gumbel.gumbel_search_batch`` with the tree in Rust; one ``numpy.random.Generator`` per state."""
    config = config or GumbelConfig()
    states = list(states)
    if len(rngs) != len(states):
        raise ValueError("Gumbel search needs one RNG per root")
    batch, distance = _batch(states, evaluator, "gumbel", config, max_considered=config.max_considered,
                             c_visit=config.c_visit, c_scale=config.c_scale)
    gumbels = []
    for i, n in enumerate(batch.root_action_counts()):
        g = config.gumbel_scale * rngs[i].gumbel(size=n) if n else np.zeros(0)
        if n:
            batch.set_gumbel(i, g.tolist())
        gumbels.append(g)
    return [GumbelResult(root, dict(data["stats"]), g, config)
            for (root, data), g in zip(_run(batch, states, evaluator, distance), gumbels)]
