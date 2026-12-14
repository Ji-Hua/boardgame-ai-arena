"""What a player thinks of a position: its scores for the moves, exactly as it computes them when it plays."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from quoridor_engine import SearchBatch, minimax_values, search_inputs
import torch

from . import rules
from .nets import Network

PATH_V1 = (0.0999, 0.0435, 0.0352)  # a fitted formula that stood in for a value network: path lead, wall lead, constant
MIRROR = np.array([(8 - m // 9) * 9 + m % 9 if m < 81 else 81 + (m - 81) // 64 * 64 + (7 - (m - 81) % 64 // 8) * 8 + (m - 81) % 8 for m in range(rules.MOVES)])


@dataclass
class Thought:
    """moves: the legal moves in the order this player prefers them; the first is played. The lists run along with them.

    share: visits, improved policy or policy, adding up to 1. win: the chance to win after the move, from a search.
    score: Q values (units of the old reward) or, for Minimax and Greedy, steps ahead on the shortest paths.
    """
    moves: list[int]
    value: float | None = None  # the chance to win, 0..1
    share: list[float] | None = None
    win: list[float | None] | None = None
    score: list[float] | None = None


def chance(value):
    """An outcome between -1 and 1 as a chance to win."""
    return (float(value) + 1) / 2


def features(raw):
    """(own path, other path, own walls, other walls) -> the six numbers the value heads were trained with"""
    own, other, mine, theirs = raw
    return [own / 8, other / 8, (other - own) / 8, mine / 10, theirs / 10, (mine - theirs) / 10]


def _inputs(net, planes, distance, raw):
    """planes [n, 7, 9, 9], distance [n, 4, 9, 9] and the path numbers, as this network wants them"""
    if net.planes == 0:  # the flat input: both pawns, both kinds of walls, both stocks
        flat = [planes[:, 0], planes[:, 1], planes[:, 2, :8, :8], planes[:, 3, :8, :8], planes[:, 4, :1, :1], planes[:, 5, :1, :1]]
        x = np.concatenate([p.reshape(len(planes), -1) for p in flat], 1)
    else:
        x = np.concatenate((planes, distance), 1) if net.planes == 11 else planes
    return torch.from_numpy(np.array(x, dtype=np.float32)), torch.tensor([features(r) for r in raw], dtype=torch.float32) if net.path else None


def _reflect(planes):
    """The same position in a mirror, left and right swapped. Walls (planes 2 and 3) lie on 8 x 8 squares."""
    out = planes[:, :, ::-1].copy()
    if planes.shape[1] == 7:
        out[:, 2:4] = 0
        out[:, 2:4, :8, :8] = planes[:, 2:4, :8, :8][:, :, ::-1]
    return out


class Mind:
    """A network as a player uses it: the value may come from another network or a formula, and it may average over the mirror image."""

    def __init__(self, net, value=None, mirror=False):
        self.net, self.valuer, self.mirror = net, value or net, mirror
        used = [n for n in (self.net, self.valuer) if isinstance(n, Network)]
        self.distance, self.path = any(n.planes == 11 for n in used), self.valuer == 'path-v1' or any(n.path for n in used)
        self.valued = not isinstance(self.valuer, Network) or self.valuer.valued

    def _once(self, planes, distance, raw, legal):
        scores, value, kind = self.net(*_inputs(self.net, planes, distance, raw))
        if self.valuer == 'path-v1':
            a, b, c = PATH_V1
            value = torch.tensor([math.tanh(a * (other - own) + b * (mine - theirs) + c) for own, other, mine, theirs in raw], dtype=torch.float64)
        elif self.valuer is not self.net:
            value = self.valuer(*_inputs(self.valuer, planes, distance, raw))[1]
        return scores, scores.masked_fill(~legal, -math.inf).softmax(-1), value, kind

    def __call__(self, planes, distance, raw, legal):
        """-> (scores, priors, values or None, walk-or-build scores or None)"""
        legal = torch.from_numpy(np.array(legal, dtype=bool))
        scores, prior, value, kind = self._once(planes, distance, raw, legal)
        if self.mirror:
            _, other, seen, _ = self._once(_reflect(planes), None if distance is None else _reflect(distance), raw, legal[:, MIRROR])
            prior = (prior + other[:, MIRROR]) / 2
            scores, value = prior.log(), None if value is None else (value + seen) / 2
        return scores, prior, value, kind


def direct(mind, states, q_values=False):
    """Without search: the highest score is played, the lowest number among equals.

    A two-stage network first chooses between walking and building; only moves of that kind are considered then.
    """
    found = [search_inputs(s) for s in states]
    planes = lambda key, n: np.stack([np.frombuffer(f[key], dtype='<f4') for f in found]).reshape(len(found), n, 9, 9)
    legal = np.zeros((len(found), rules.MOVES), dtype=bool)
    for row, f in zip(legal, found):
        row[f['ids']] = True
    with torch.inference_mode():
        scores, prior, value, kind = mind(planes('observation', 7), planes('distance', 4), [f['path_raw'] for f in found], legal)
    out = []
    for i, f in enumerate(found):
        ids = np.asarray(f['ids'], dtype=int)
        if kind is not None and len(ids):
            walls = ids >= 81
            ids = ids[walls == max((k for k in (0, 1) if (walls == k).any()), key=lambda k: float(kind[i, k]))]
        s, p = scores[i].numpy()[ids], prior[i].numpy()[ids]
        order = np.argsort(-s, kind='stable')
        out.append(Thought(ids[order].tolist(), None if value is None or not len(ids) else chance(value[i]), None if q_values else p[order].tolist(), None, s[order].tolist() if q_values else None))
    return out


def search(mind, states, algorithm, simulations):
    """PUCT or Gumbel for several positions at once, without any noise, as in every evaluation."""
    batch = SearchBatch(list(states), algorithm, simulations, distance=mind.distance, path=mind.path)
    if algorithm == 'gumbel':
        for i, n in enumerate(batch.root_action_counts()):
            if n:
                batch.set_gumbel(i, [0.0] * n)
    with torch.inference_mode():
        while (leaves := batch.request()) is not None:
            n = leaves['count']
            planes = np.frombuffer(leaves['observation'], dtype='<f4').reshape(n, 7, 9, 9)
            distance = np.frombuffer(leaves['distance'], dtype='<f4').reshape(n, 4, 9, 9) if mind.distance else None
            _, prior, value, _ = mind(planes, distance, leaves.get('path_raw'), np.frombuffer(leaves['legal'], dtype=np.uint8).reshape(n, rules.MOVES))
            batch.respond(prior.double().numpy().tobytes(), value.double().numpy().tobytes())
    out = []
    for i in range(len(states)):
        r = batch.root(i)
        order, visits, total, weight = r['order'], r['visits'], np.frombuffer(r['value_sum'], dtype='<f8'), np.frombuffer(r['weight'], dtype='<f8')
        win = [chance(total[k] / visits[k]) if visits[k] else None for k in order]
        out.append(Thought([r['ids'][k] for k in order], win[0] if win else None, [float(weight[k]) for k in order], win))
    return out


def ranked(values):
    """(move, value) in the engine's order; the first highest one is played."""
    best = sorted(values, key=lambda v: -v[1])
    return Thought([m for m, _ in best], score=[v for _, v in best])


def minimax(state, depth):
    return ranked(minimax_values(state, depth))


def greedy(state):
    """Steps gained on the opponent by the move, nothing else: a winning move is only a step like any other."""
    i, before, out = rules.side(state) - 1, rules.paths(state), []
    for a in rules.ENGINE.legal_actions(state):
        gain = [x - y for x, y in zip(rules.paths(rules.ENGINE.apply_action(state, a)), before)]
        out.append((rules.number('pawn' if a.kind == 'MovePawn' else a.coordinate_kind.lower(), a.target_x, a.target_y), float(gain[1 - i] - gain[i])))
    return ranked(out)
