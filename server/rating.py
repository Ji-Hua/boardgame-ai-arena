"""Results and ratings computed from recorded games.

Two choices differ from the old ladder. An identical game between the same players counts once: deterministic players
repeat the same game every time an opening is reused, which is no new evidence. And a win rate carries an error
computed over openings, because the two games of one opening (sides swapped) are not independent.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

ANCHOR_ELO = 1500.0  # Minimax depth 1
SCALE = 400 / math.log(10)
PRIOR = 1 / math.log(10) ** 2  # a prior standard deviation of 400 Elo, as in the old ladder


def summarize(scores):
    """scores: {opening: [1, 0.5 or 0 for each game]} -> (rate, half-width of the 95 % interval or None)."""
    means = [sum(v) / len(v) for v in scores.values()]
    n = len(means)
    rate = sum(means) / n
    if n < 2:
        return rate, None
    spread = math.sqrt(sum((m - rate) ** 2 for m in means) / (n - 1))
    # With no variation at all (for example 100 of 100) the spread says nothing; fall back to the rule of three.
    return rate, 1.96 * spread / math.sqrt(n) if spread else 3 / n


def fit(pairs, anchor):
    """Regularised Bradley-Terry. pairs: {(a, b): (score of a, games)}, a < b -> {player: (elo, 95 % half-width)}.

    Only players connected to the anchor by games share its scale; others are left out."""
    links = defaultdict(set)
    for a, b in pairs:
        links[a].add(b)
        links[b].add(a)
    connected, todo = set(), [anchor]
    while todo:
        k = todo.pop()
        if k not in connected:
            connected.add(k)
            todo.extend(links[k] - connected)
    keys = sorted(connected)
    at = {k: i for i, k in enumerate(keys)}
    rows = [(at[a], at[b], s, n) for (a, b), (s, n) in pairs.items() if a in connected]
    x = np.zeros(len(keys))
    for _ in range(200):
        grad, hessian = PRIOR * x, np.eye(len(keys)) * PRIOR
        for i, j, s, n in rows:
            p = 1 / (1 + math.exp(float(np.clip(x[j] - x[i], -40, 40))))
            grad[i] += n * p - s
            grad[j] -= n * p - s
            v = n * p * (1 - p)
            hessian[i, i] += v
            hessian[j, j] += v
            hessian[i, j] -= v
            hessian[j, i] -= v
        step = np.linalg.solve(hessian, grad)
        x -= step
        if np.max(np.abs(step)) < 1e-9:
            break
    cov, a = np.linalg.inv(hessian), at[anchor]
    return {k: (ANCHOR_ELO + (x[i] - x[a]) * SCALE,
                1.96 * math.sqrt(max(cov[i, i] + cov[a, a] - 2 * cov[i, a], 0.0)) * SCALE) for k, i in at.items()}


def compute(db):
    """Fill games.repeat_of, results and ratings."""
    db.execute('UPDATE games SET repeat_of = NULL')
    db.execute('''UPDATE games SET repeat_of = d.first FROM (
        SELECT g.id, min(g.id) OVER (PARTITION BY g.p1, g.p2, coalesce(o.position, ''), g.moves) AS first
        FROM games g LEFT JOIN openings o ON o.id = g.opening_id) d WHERE d.id = games.id AND d.first < games.id''')
    db.execute('DELETE FROM results')
    db.execute('DELETE FROM ratings')
    scopes = defaultdict(lambda: defaultdict(list))  # (player, opponent, scope) -> opening -> scores
    query = '''SELECT g.p1, g.p2, g.winner, g.evaluation_id, g.repeat_of, o.position FROM games g
               JOIN openings o ON o.id = g.opening_id WHERE g.p1 != g.p2'''
    for p1, p2, winner, evaluation, repeat, position in db.execute(query):
        score = {0: 0.5, 1: 1.0, 2: 0.0}[winner]
        for scope in (evaluation,) if repeat else (evaluation, 'all'):
            scopes[p1, p2, scope][position].append(score)
            scopes[p2, p1, scope][position].append(1 - score)
    rows, pairs, totals = [], {}, defaultdict(int)
    for (a, b, scope), openings in scopes.items():
        flat = [s for v in openings.values() for s in v]
        rate, error = summarize(openings)
        rows.append((a, b, scope, len(flat), len(openings), flat.count(1.0), flat.count(0.5), flat.count(0.0), rate, error))
        if scope == 'all':
            totals[a] += len(flat)
            if a < b:
                pairs[a, b] = (sum(flat), len(flat))
    db.executemany('INSERT INTO results VALUES (?,?,?,?,?,?,?,?,?,?)', rows)
    anchor = db.execute("SELECT id FROM players WHERE kind = 'minimax' AND depth = 1 AND settings = '{}'").fetchone()
    if anchor:
        db.executemany('INSERT INTO ratings VALUES (?,?,?,?)',
                       [(k, elo, error, totals[k]) for k, (elo, error) in fit(pairs, anchor[0]).items()])
