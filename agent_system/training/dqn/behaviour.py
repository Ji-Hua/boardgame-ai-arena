"""Behaviour rates over a window of training games, in the field names of the Job metric contract.

``scripts/train_dqn.py`` writes the same fields (``truncation_rate``, ``repeat_rate`` ...), and
``apps/jobs/health.py`` raises its truncation and repetition alerts from them. A rate whose
denominator is zero, or whose count the caller cannot measure (``None``), is left out, so the
corresponding chart and alert stay off instead of showing a fabricated zero.
"""
from __future__ import annotations


def _rate(count, total):
    return None if count is None or not total else round(count / total, 6)


def window_rates(*, games, truncated, decisions, repeated, wall_decisions=None, wins=None, losses=None,
                 lengths=()) -> dict:
    """Rates over the window's ``games`` and the learner ``decisions`` made in them.

    ``repeated``: decisions taken in a position already seen earlier in the same game.
    ``wins`` / ``losses``: leave ``None`` for self-play, where both seats are the learner.
    ``lengths``: plies of each finished game in the window.
    """
    values = dict(win_rate=_rate(wins, games), loss_rate=_rate(losses, games),
                  truncation_rate=_rate(truncated, games), repeat_rate=_rate(repeated, decisions),
                  wall_ratio=_rate(wall_decisions, decisions),
                  avg_episode_length=round(sum(lengths) / len(lengths), 3) if lengths else None,
                  max_episode_length=max(lengths) if lengths else None)
    return {key: value for key, value in values.items() if value is not None}
