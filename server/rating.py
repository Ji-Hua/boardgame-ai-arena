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


def spread(means):
    """Independent values -> (their mean, half-width of its 95 % interval or None)."""
    values = np.fromiter(means, float)
    n, mean = len(values), float(values.mean())
    if n < 2:
        return mean, None
    deviation = float(values.std(ddof=1))
    # With no variation at all (for example 100 of 100) it says nothing; fall back to the rule of three.
    return mean, 1.96 * deviation / math.sqrt(n) if deviation else 3 / n


def summarize(scores):
    """scores: {opening: [1, 0.5 or 0 for each game]} -> (rate, half-width of the 95 % interval or None)."""
    return spread([sum(v) / len(v) for v in scores.values()])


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


def fixed_opponents(db):
    """{'D2': player id, 'D3': player id}, the two measuring sticks."""
    return {f'D{depth}': id for id, depth in
            db.execute("SELECT id, depth FROM players WHERE kind = 'minimax' AND depth IN (2, 3) AND settings = '{}'")}


def compute(db):
    """Fill everything that is derived from games: games.repeat_of, results, ratings and opening_scores."""
    db.execute('UPDATE games SET repeat_of = NULL')
    db.execute('''UPDATE games SET repeat_of = d.first FROM (
        SELECT g.id, min(g.id) OVER (PARTITION BY g.p1, g.p2, coalesce(o.position, ''), g.moves) AS first
        FROM games g LEFT JOIN openings o ON o.id = g.opening_id) d WHERE d.id = games.id AND d.first < games.id''')
    for table in ('results', 'ratings', 'opening_scores'):
        db.execute(f'DELETE FROM {table}')
    # A scope is one evaluation, one kind of openings ('set:daily', 'set:acceptance', 'set:retired'), or everything. An
    # identical game counts once in each of them; how often the games were played is only remembered.
    scopes = defaultdict(lambda: defaultdict(list))  # (player, opponent, scope) -> opening -> scores
    played, seen = defaultdict(lambda: [0, 0, 0]), defaultdict(set)  # (player, opponent, scope) -> wins, draws, losses
    query = '''SELECT g.id, g.p1, g.p2, g.winner, g.evaluation_id, g.repeat_of, o.position, b.purpose FROM games g
               JOIN openings o ON o.id = g.opening_id JOIN books b ON b.id = o.book_id WHERE g.p1 != g.p2'''
    for id, p1, p2, winner, evaluation, repeat, position, purpose in db.execute(query):
        score = {0: 0.5, 1: 1.0, 2: 0.0}[winner]
        for scope in (evaluation, f'set:{purpose}', 'all'):
            played[p1, p2, scope][round(2 - 2 * score)] += 1
            played[p2, p1, scope][round(2 * score)] += 1
            if (repeat or id) not in seen[scope]:
                seen[scope].add(repeat or id)
                scopes[p1, p2, scope][position].append(score)
                scopes[p2, p1, scope][position].append(1 - score)
    first = {position: id for position, id in db.execute('SELECT position, min(id) FROM openings GROUP BY position')}
    fixed = set(fixed_opponents(db).values())
    rows, pairs, totals = [], {}, defaultdict(int)
    for (a, b, scope), openings in scopes.items():
        flat = [s for v in openings.values() for s in v]
        rate, error = summarize(openings)
        rows.append((a, b, scope, len(flat), len(openings), *played[a, b, scope], rate, error, sum(played[a, b, scope])))
        if scope == 'all':
            if b in fixed:
                db.executemany('INSERT INTO opening_scores VALUES (?, ?, ?, ?)', [(a, b, first[k], sum(v) / len(v)) for k, v in openings.items()])
            totals[a] += len(flat)
            if a < b:
                pairs[a, b] = (sum(flat), len(flat))
    db.executemany('INSERT INTO results (player, opponent, scope, games, openings, wins, draws, losses, rate, error, played) VALUES (?,?,?,?,?,?,?,?,?,?,?)', rows)
    anchor = db.execute("SELECT id FROM players WHERE kind = 'minimax' AND depth = 1 AND settings = '{}'").fetchone()
    if anchor:
        db.executemany('INSERT INTO ratings VALUES (?,?,?,?)',
                       [(k, elo, error, totals[k]) for k, (elo, error) in fit(pairs, anchor[0]).items()])
