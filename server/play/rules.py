"""Positions and moves, by the Rust engine.

A move is one number (dqn_action_v1): 0-80 the pawn to square x * 9 + y, 81-144 a horizontal and 145-208 a vertical wall
at x * 8 + y. Games are stored as one byte per move. Player 1 starts on e1 and walks up, player 2 on e9 and walks down.
"""
from __future__ import annotations

from quoridor_engine import Action, Orientation, Player, RuleEngine, calculation

ENGINE = RuleEngine.standard()
MOVES = 209
SIDES = (Player.P1, Player.P2)


def action(move, player):
    if move < 81:
        return Action.move_pawn(player, move // 9, move % 9)
    wall, direction = (move - 81, Orientation.Horizontal) if move < 145 else (move - 145, Orientation.Vertical)
    return Action.place_wall(player, wall // 8, wall % 8, direction)


def name(move):
    """e4 the pawn, e4h and e4v a wall whose lower left square is e4."""
    x, y = divmod(move, 9) if move < 81 else divmod((move - 81) % 64, 8)
    return f"{chr(97 + x)}{y + 1}{'' if move < 81 else 'h' if move < 145 else 'v'}"


def number(kind, x, y):
    """The move the old records write as {type, target}."""
    return x * 9 + y if kind == 'pawn' else {'horizontal': 81, 'vertical': 145}[kind] + x * 8 + y


def of(a):
    """The number of an engine action."""
    return number('pawn' if a.kind == 'MovePawn' else a.coordinate_kind.lower(), a.target_x, a.target_y)


def legal(state):
    """The moves the rules allow here, in increasing order."""
    return sorted(of(a) for a in ENGINE.legal_actions(state))


def side(state):
    """1 or 2: whose turn it is."""
    return 1 if state.current_player == Player.P1 else 2


def winner(state):
    w = ENGINE.winner(state)
    return None if w is None else 1 if w == Player.P1 else 2


def states(moves, state=None):
    """The position before the first move and after every move. A move the rules forbid is a ValueError."""
    out = [state or ENGINE.initial_state()]
    for move in moves:
        out.append(ENGINE.apply_action(out[-1], action(move, out[-1].current_player)))
    return out


def paths(state):
    """Steps to the goal row for both players, ignoring pawns."""
    return [calculation.shortest_path_len(state, p, ENGINE.topology) for p in SIDES]


def describe(state):
    walls = lambda bits, first: [first + i for i in range(64) if bits >> i & 1]
    return dict(turn=side(state), pawns=[x * 9 + y for x, y in map(state.pawn_pos, SIDES)], walls=walls(state.horizontal_heads, 81) + walls(state.vertical_heads, 145),
                stock=[state.walls_remaining(p) for p in SIDES], paths=paths(state))
