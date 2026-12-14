"""Is one player better than another? One rule for the whole website.

Both are measured against the same fixed opponent. There are two ways to compare: opening by opening on those both have
played, which removes the luck of the draw, or all games of each with the two errors combined. The one with the smaller
error is used; that choice looks only at the errors, never at which player it favours.
"""
from __future__ import annotations

from collections import defaultdict
import math

from .rating import fixed_opponents, spread

ENOUGH = 0.06          # a rate with a wider interval than +-6 points says too little to rank by
SHARED = 50            # openings two players must share to be compared opening by opening


def opening_scores(db, players, opponent):
    """{player: {opening position: mean score against the fixed opponent}}"""
    out = defaultdict(dict)
    players = list(players)
    for player, position, score in db.execute(f"SELECT player, position, score FROM opening_scores WHERE opponent = ? AND player IN ({','.join('?' * len(players))})", [opponent, *players]):
        out[player][position] = score
    return out


def difference(a, b):
    """a, b: {position: mean score} -> dict(difference, error, openings, paired, verdict), or None if one is empty."""
    if not a or not b:
        return None
    (ra, ea), (rb, eb) = spread(a.values()), spread(b.values())
    value, error, paired = ra - rb, math.hypot(1 if ea is None else ea, 1 if eb is None else eb), False
    shared = a.keys() & b.keys()
    if len(shared) >= SHARED:  # a few shared openings among many can say less than all games together
        together = spread([a[k] - b[k] for k in shared])
        if together[1] <= error:
            (value, error), paired = together, True
    return dict(difference=value, error=error, openings=len(shared) if paired else min(len(a), len(b)), paired=paired,
                verdict='unclear' if abs(value) <= error else 'better' if value > 0 else 'worse')
