"""Is one player better than another? One rule for the whole website.

Both are measured against the same fixed opponent. There are two ways to compare: opening by opening on those both have
played, which removes the luck of the draw, or all games of each with the two errors combined. The one with the smaller
error is used; that choice looks only at the errors, never at which player it favours.
"""
from __future__ import annotations

from collections import defaultdict
import math

from .rating import summarize

ENOUGH = 0.06          # a rate with a wider interval than +-6 points says too little to rank by
SHARED = 50            # openings two players must share to be compared opening by opening


def fixed_opponents(db):
    """{'D2': player id, 'D3': player id}, the two measuring sticks."""
    return {f"D{r['depth']}": r['id'] for r in
            db.execute("SELECT id, depth FROM players WHERE kind = 'minimax' AND depth IN (2, 3) AND settings = '{}'")}


def opening_scores(db, players, opponent):
    """{player: {opening position: mean score against the opponent}}, every distinct game once."""
    marks = ','.join('?' * len(players))
    games = defaultdict(lambda: defaultdict(list))
    for first, position, winner in db.execute(f'''SELECT g.p1 player, o.position, g.winner FROM games g JOIN openings o ON o.id = g.opening_id
            WHERE g.p2 = ? AND g.repeat_of IS NULL AND g.p1 IN ({marks})''', [opponent, *players]):
        games[first][position].append((0.5, 1.0, 0.0)[winner])
    for second, position, winner in db.execute(f'''SELECT g.p2 player, o.position, g.winner FROM games g JOIN openings o ON o.id = g.opening_id
            WHERE g.p1 = ? AND g.repeat_of IS NULL AND g.p2 IN ({marks})''', [opponent, *players]):
        games[second][position].append((0.5, 0.0, 1.0)[winner])
    return {p: {k: sum(v) / len(v) for k, v in by.items()} for p, by in games.items()}


def difference(a, b):
    """a, b: {position: mean score} -> dict(difference, error, openings, paired, verdict), or None if one is empty."""
    if not a or not b:
        return None
    (ra, ea), (rb, eb) = summarize({k: [v] for k, v in a.items()}), summarize({k: [v] for k, v in b.items()})
    value, error, paired = ra - rb, math.hypot(1 if ea is None else ea, 1 if eb is None else eb), False
    shared = a.keys() & b.keys()
    if len(shared) >= SHARED:  # a few shared openings among many can say less than all games together
        together = summarize({k: [a[k] - b[k]] for k in shared})
        if together[1] <= error:
            (value, error), paired = together, True
    return dict(difference=value, error=error, openings=len(shared) if paired else min(len(a), len(b)), paired=paired,
                verdict='unclear' if abs(value) <= error else 'better' if value > 0 else 'worse')
