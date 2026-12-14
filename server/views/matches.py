"""Games against a person: a recorded player answers every move, exactly as it plays in the evaluations.

The game is stored after every move, so a person can close the page and come back. Only one move of one game is worked on
at a time; a move on a position that is no longer the newest is refused, not guessed at.
"""
from __future__ import annotations

import logging
import os
import threading
import time
import uuid

from .. import db as database
from ..lang import say
from ..play import rules
from ..shapes import GamePlayer, Match, Opponent, Position
from . import games

log = logging.getLogger('lab')
LIMIT = 400        # plies; a game this long has stopped being one
_busy, _guard = {}, threading.Lock()


class Conflict(Exception):
    """The game is not in the state the request expects: over, someone else's turn, or already moved on."""


def _lock(id):
    with _guard:
        return _busy.setdefault(id, threading.Lock())


def _playable(row):
    return row['kind'] != 'model' or bool(row['path'] and os.path.exists(row['path']))


def opponents(db):
    """Every recorded player whose choices can be repeated and whose files are here, the strongest first."""
    out = []
    for row in db.execute('''SELECT p.*, r.elo, m.path FROM players p LEFT JOIN ratings r ON r.player = p.id LEFT JOIN models m ON m.sha256 = p.model
                             WHERE p.deterministic = 1 AND p.kind IN ('model', 'minimax', 'greedy') ORDER BY r.elo IS NULL, r.elo DESC, p.name'''):
        try:
            games.asked(db, row)
        except LookupError:
            continue
        if _playable(row):
            out.append(Opponent(id=row['id'], name=row['name'], kind=row['kind'], model=row['model'], search=row['search'], simulations=row['simulations'], elo=row['elo']))
    return out


def players(db, row):
    """[player 1, player 2] of a match as the game pages show them."""
    other = db.execute('SELECT id, name, model FROM players WHERE id = ?', (row['opponent'],)).fetchone()
    who = [GamePlayer(id=None, name=say('玩家', 'Player'), model=None), GamePlayer(**dict(other))]
    return who if row['seat'] == 1 else who[::-1]


def _row(db, id):
    row = db.execute('SELECT * FROM matches WHERE id = ?', (id,)).fetchone()
    if row is None:
        raise LookupError('no such game')
    return row


def show(db, id):
    row = _row(db, id)
    moves = list(row['moves'])
    states = rules.states(moves)
    state = states[-1]
    turn = row['ending'] is None and rules.side(state) == row['seat']
    return Match(id=row['id'], opponent=players(db, row)[2 - row['seat']], seat=row['seat'], moves=moves, position=Position(**rules.describe(state)),
                 before=Position(**rules.describe(states[-2])) if moves else None, legal=rules.legal(state) if turn else [], winner=row['winner'],
                 ending=row['ending'], takebacks=row['takebacks'], value=row['value'], created=row['created'])


def _store(db, row, moves, **changes):
    """Writes the new moves with what follows from them, unless someone else changed the game in the meantime."""
    state = rules.states(moves)[-1]
    winner = rules.winner(state)
    ending = 'goal' if winner else 'ply_limit' if len(moves) >= LIMIT else None
    values = dict(moves=bytes(moves), winner=winner or 0, ending=ending, updated=time.time()) | changes
    with database.transaction(db):
        done = db.execute(f"UPDATE matches SET {', '.join(f'{k} = ?' for k in values)} WHERE id = ? AND moves = ?",
                          [*values.values(), row['id'], row['moves']]).rowcount
    if not done:
        raise Conflict('the game changed in the meantime')
    return _row(db, row['id'])


def _answer(db, work, row):
    """The opponent's move, if it is its turn."""
    moves = list(row['moves'])
    if row['ending'] is not None or rules.side(rules.states(moves)[-1]) == row['seat']:
        return row
    player = db.execute('SELECT * FROM players WHERE id = ?', (row['opponent'],)).fetchone()
    thought, = work.think(games.asked(db, player), moves, [len(moves)])
    return _store(db, row, [*moves, thought.moves[0]], value=thought.value)


def start(path, work, opponent, seat):
    """-> the id of a new game; when the person plays second, the opponent has moved already."""
    db = database.writer(path)
    try:
        row = db.execute('SELECT p.*, m.path FROM players p LEFT JOIN models m ON m.sha256 = p.model WHERE p.id = ?', (opponent,)).fetchone()
        if row is None or row['id'] not in {o.id for o in opponents(db)}:
            raise LookupError('this player cannot be played against')
        id, now = uuid.uuid4().hex, time.time()
        with database.transaction(db):
            db.execute('INSERT INTO matches (id, opponent, seat, created, updated) VALUES (?, ?, ?, ?, ?)', (id, opponent, seat, now, now))
        with _lock(id):
            try:
                _answer(db, work, _row(db, id))
            except Exception:  # the game exists all the same; the page asks for the answer again
                log.exception('the opponent did not make the first move')
        return id
    finally:
        db.close()


def _change(path, id, how):
    db = database.writer(path)
    try:
        with _lock(id):
            how(db, _row(db, id))
        return show(db, id)
    finally:
        db.close()


def move(path, work, id, ply, played):
    """The person's move, then the opponent's answer. ValueError: the rules do not allow it."""
    def how(db, row):
        moves = list(row['moves'])
        if row['ending'] is not None:
            raise Conflict('the game is over')
        if ply != len(moves):
            raise Conflict('the position has changed')
        state = rules.states(moves)[-1]
        if rules.side(state) != row['seat']:
            raise Conflict('it is not your turn')
        if played not in rules.legal(state):
            raise ValueError('the rules do not allow this move')
        _answer(db, work, _store(db, row, [*moves, played]))
    return _change(path, id, how)


def answer(path, work, id):
    """The opponent's move again, after its first try failed."""
    return _change(path, id, lambda db, row: _answer(db, work, row))


def take_back(path, id):
    """Back to before the person's last move. A resigned game cannot be taken back."""
    def how(db, row):
        moves = list(row['moves'])
        if row['ending'] == 'resigned':
            raise Conflict('the game was resigned')
        mover = lambda k: 1 + k % 2  # who made move k; every match starts from the standard position
        while moves and mover(len(moves) - 1) != row['seat']:
            moves.pop()
        if not moves:
            raise Conflict('there is no move of yours to take back')
        moves.pop()
        _store(db, row, moves, takebacks=row['takebacks'] + 1, value=None)
    return _change(path, id, how)


def resign(path, id):
    def how(db, row):
        if row['ending'] is not None:
            raise Conflict('the game is over')
        with database.transaction(db):
            db.execute("UPDATE matches SET ending = 'resigned', winner = ?, updated = ? WHERE id = ?", (3 - row['seat'], time.time(), row['id']))
    return _change(path, id, how)
