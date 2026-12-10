"""Gumbel AlphaZero search (Danihelka, Guez, Schrittwieser and Silver, "Policy improvement by planning with
Gumbel", ICLR 2022), an alternative to the PUCT search in ``puct.py``.

The tree (``Node``), backups, leaf adjudication (terminal, repeated state, depth limit) and evaluators are
shared with PUCT; only the action selection differs. Formulas follow the paper and DeepMind's reference
implementation (mctx ``gumbel_muzero_policy`` and ``qtransform_completed_by_mix_value``):

* Root, Gumbel-Top-k: draw g(a) ~ Gumbel(0, 1) once per search; only the m = min(max_considered, legal)
  actions with the largest g(a) + logits(a) are ever visited.
* Root, Sequential Halving: the simulation budget is split over ceil(log2 m) phases; each phase visits every
  remaining action equally often, then keeps the better half by g(a) + logits(a) + sigma(completed Q(a)).
  The chosen action is the best remaining one by that score.
* Completed Q: unvisited actions get the mixed value v_mix (the network value interpolated with the
  prior-weighted Q of visited actions); Q is min-max normalised over the node's actions and
  sigma(q) = (c_visit + max visits) * c_scale * q.
* Improved policy: pi' = softmax(logits + sigma(completed Q)), the distillation target. Interior nodes pick
  argmax(pi'(a) - N(a) / (1 + sum N)), which makes visit counts track pi' deterministically.

Gumbel noise is the only randomness: each root takes a ``numpy.random.Generator``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import numpy as np
from quoridor_engine import RuleEngine

from agent_system.runtime.search.puct import Node, backup
from agent_system.training.dqn.action_space import ACTION_COUNT

LOW_LOGIT = -1e9


@dataclass(frozen=True)
class GumbelConfig:
    simulations: int = 50
    max_considered: int = 16
    gumbel_scale: float = 1.
    c_visit: float = 50.
    c_scale: float = .1
    max_depth: int = 128

    def __post_init__(self):
        if self.simulations < 1 or self.max_depth < 1 or self.max_considered < 1:
            raise ValueError("Positive search budget, depth and number of considered actions required")
        if not all(math.isfinite(x) and x >= 0 for x in (self.gumbel_scale, self.c_visit, self.c_scale)) or self.c_scale == 0:
            raise ValueError("gumbel_scale and c_visit must be finite and non-negative, c_scale positive")


def considered_visits(max_considered, simulations):
    """Sequential Halving schedule: the visit count a root action must have to be visited at each simulation.

    Phase budget is max(1, floor(n / (ceil(log2 m) * remaining))) visits per remaining action; after each
    phase half the actions remain (at least two). Identical to mctx ``get_sequence_of_considered_visits``.
    """
    if max_considered <= 1:
        return tuple(range(simulations))
    log2max = int(math.ceil(math.log2(max_considered)))
    sequence, visits, considered = [], [0] * max_considered, max_considered
    while len(sequence) < simulations:
        extra = max(1, int(simulations / (log2max * considered)))
        for _ in range(extra):
            sequence.extend(visits[:considered])
            for i in range(considered):
                visits[i] += 1
        considered = max(2, considered // 2)
    return tuple(sequence[:simulations])


def logits(node):
    return np.log(np.maximum(node.prior, np.finfo(np.float64).tiny))


def mixed_value(node):
    """v_mix: (v + sum N * sum_{visited} pi(a) Q(a) / sum_{visited} pi(a)) / (1 + sum N), paper eq. (33)."""
    visits, total = node.visits, int(node.visits.sum())
    if total == 0:
        return float(node.value)
    visited = visits > 0
    prior = np.maximum(node.prior, np.finfo(np.float64).tiny)
    weighted = float((prior[visited] * node.q()[visited]).sum() / prior[visited].sum())
    return (float(node.value) + total * weighted) / (total + 1)


def completed_q(node, config):
    """sigma(completed Q) over the node's legal actions, from the node player's perspective."""
    visits = node.visits
    q = np.where(visits > 0, node.q(), mixed_value(node))
    low, high = q.min(), q.max()
    q = (q - low) / max(high - low, 1e-8)
    return (config.c_visit + int(visits.max())) * config.c_scale * q


def improved_policy(node, config):
    z = logits(node) + completed_q(node, config)
    z = np.exp(z - z.max())
    return z / z.sum()


def interior_index(node, config):
    policy = improved_policy(node, config)
    return int(np.argmax(policy - node.visits / (1 + int(node.visits.sum()))))


def root_scores(root, gumbel, config, considered_visit):
    """g + logits + sigma(completed Q) for root actions holding exactly ``considered_visit`` visits, else -inf."""
    score = np.maximum(LOW_LOGIT, gumbel + logits(root) - logits(root).max() + completed_q(root, config))
    return np.where(root.visits == considered_visit, score, -np.inf)


@dataclass
class GumbelResult:
    root: Node
    stats: dict
    gumbel: np.ndarray
    config: GumbelConfig

    @property
    def considered(self):
        return min(self.config.max_considered, len(self.root.ids))

    @property
    def scores(self):
        """Final Sequential Halving scores: finite only for the actions still in contention."""
        return root_scores(self.root, self.gumbel, self.config, int(self.root.visits.max()))

    @property
    def action_index(self):
        if self.root.terminal:
            raise ValueError("Terminal root has no action")
        return int(np.argmax(self.scores))

    @property
    def action_id(self):
        return int(self.root.ids[self.action_index])

    @property
    def ranked_indices(self):
        """The chosen action first, then by improved policy, then prior, then action index."""
        root, chosen = self.root, self.action_index
        policy = improved_policy(root, self.config)
        rest = sorted((i for i in range(len(root.ids)) if i != chosen),
                      key=lambda i: (-policy[i], -root.prior[i], int(root.ids[i])))
        return [chosen] + rest

    @property
    def policy(self):
        """Improved policy pi' = softmax(logits + sigma(completed Q)) over all ACTION_COUNT ids."""
        result = np.zeros(ACTION_COUNT, dtype=np.float32)
        if not self.root.terminal:
            result[self.root.ids] = improved_policy(self.root, self.config)
        return result

    @property
    def distribution(self):
        """Root visit distribution (for comparison with PUCT; the distillation target is ``policy``)."""
        result = np.zeros(ACTION_COUNT, dtype=np.float32)
        if self.root.visits.sum():
            result[self.root.ids] = self.root.visits / self.root.visits.sum()
        return result

    def details(self):
        r = self.root
        if r.terminal:
            return {"root_value": r.value, "stats": self.stats, "selected_action_index": None, "actions": []}
        policy, q = improved_policy(r, self.config), r.q()
        return {"root_value": r.value, "stats": self.stats, "selected_action_index": self.action_id,
                "actions": [{"action_index": int(r.ids[i]), "prior": float(r.prior[i]), "visits": int(r.visits[i]),
                             "improved_policy": float(policy[i]), "gumbel": float(self.gumbel[i]), "q": float(q[i])}
                            for i in self.ranked_indices]}


def gumbel_search_batch(states, evaluator, config=None, *, rngs, engine=None):
    """One Gumbel search per state; ``rngs`` holds one ``numpy.random.Generator`` per state (Gumbel noise)."""
    config = config or GumbelConfig()
    engine = engine or RuleEngine.standard()
    if len(rngs) != len(states):
        raise ValueError("Gumbel search needs one RNG per root")
    roots = [Node(s, engine) for s in states]
    counts = [Counter(simulations=0, model_evaluations=0, terminal_leaves=0,
                      repetition_leaves=0, depth_limit_leaves=0, depth_sum=0, max_depth=0) for _ in roots]
    gumbels = [np.zeros(len(n.ids)) for n in roots]
    active = [(i, n) for i, n in enumerate(roots) if not n.terminal]
    predictions = evaluator([n for _, n in active]) if active else []
    if len(predictions) != len(active):
        raise ValueError("Evaluator batch size mismatch")
    schedules = {}
    for (i, node), (prior, value) in zip(active, predictions):
        node.expand(prior, value)
        counts[i]["model_evaluations"] += 1
        gumbels[i] = config.gumbel_scale * rngs[i].gumbel(size=len(node.ids))
        m = min(config.max_considered, len(node.ids))
        schedules[i] = considered_visits(m, config.simulations)
    for k in range(config.simulations):
        pending = []
        for i, root in active:
            node, path, seen = root, [], {root.key}
            while True:
                if node is root:
                    index = int(np.argmax(root_scores(root, gumbels[i], config, schedules[i][k])))
                else:
                    index = interior_index(node, config)
                path.append((node, index))
                if node.children[index] is None:
                    node.children[index] = Node(engine.apply_action(node.state, node.actions[index]), engine)
                node = node.children[index]
                reason = "terminal_leaves" if node.terminal else "repetition_leaves" if node.key in seen else "depth_limit_leaves" if len(path) >= config.max_depth else None
                if reason:
                    counts[i][reason] += 1
                    backup(path, node.player, node.terminal_value if node.terminal else 0.)
                    break
                seen.add(node.key)
                if node.prior is None:
                    pending.append((i, node, path))
                    break
            counts[i]["simulations"] += 1
            counts[i]["depth_sum"] += len(path)
            counts[i]["max_depth"] = max(counts[i]["max_depth"], len(path))
        predictions = evaluator([n for _, n, _ in pending]) if pending else []
        if len(predictions) != len(pending):
            raise ValueError("Evaluator batch size mismatch")
        for (i, node, path), (prior, value) in zip(pending, predictions):
            node.expand(prior, value)
            counts[i]["model_evaluations"] += 1
            backup(path, node.player, value)
    return [GumbelResult(n, dict(c), g, config) for n, c, g in zip(roots, counts, gumbels)]
