"""Versioned probe suites: fixed positions with an engine-checked expectation, kept as data.

A suite is published once to ``<data root>/probes/<name>/<version>.json`` together with the SHA-256
of its canonical JSON, and is never rewritten. Diagnoses record the name, version and SHA of every
suite they ran. The generators below exist to publish a suite and to give diagnoses run without a
data root the same positions; ``load`` checks that a published file still hashes to its recorded SHA.

Expectations of the action suites are decided by the Rust engine only:
  immediate_win  the chosen action ends the game
  block          after the chosen action the opponent has no winning pawn move
The value suites (expectation ``value``) carry a per-position label instead: ``value`` is the sign of the
position for the player to move and ``avoid`` lists moves the agent should not play. Those labels come from a
recorded game and a deep search, not from the engine; they are evaluated by ``value_probe``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from agent_system.analysis.state import ENGINE, Move, Position, build_state, to_position, wire_action

GOAL = {1: 8, 2: 0}


def _winning_moves(state, player):
    return [a for a in ENGINE.legal_actions(state)
            if a.kind == 'MovePawn' and a.target_y == GOAL[player]]


def _opponent_wins_next(after, seat):
    return not ENGINE.is_game_over(after) and bool(_winning_moves(after, 3 - seat))


def _immediate_win_v1():
    """The 18 positions the CNN diagnosis has used since 2026-10-20: the mover one step from its goal row."""
    for seat in (1, 2):
        for x in range(9):
            yield f'seat{seat}-x{x}', Position(pawns=((x, 7), (4, 3)) if seat == 1 else ((4, 5), (x, 1)), turn=seat)


def _must_block_v1():
    """The opponent stands one step from its goal on an open board; only a wall can stop it. Kept only when the
    engine confirms the threat, that the mover cannot win first, and that at least one legal block exists."""
    for seat in (1, 2):
        for x in range(9):
            position = Position(pawns=((4, 4), (x, 1)) if seat == 1 else ((x, 7), (4, 4)), turn=seat)
            state = build_state(position)
            legal = ENGINE.legal_actions(state)
            if _winning_moves(state, seat) or not any(_opponent_wins_next(ENGINE.apply_action(state, a), seat) for a in legal):
                continue
            if any(not _opponent_wins_next(ENGINE.apply_action(state, a), seat) for a in legal):
                yield f'seat{seat}-x{x}', position


# Play bb6b87109b6ac6a2dde8ab7919eb6cfc (2026-12-12): a human (P1) beat PUCT400 over checkpoint 8bae4110 by
# walling the AI's goal line (d1h f1h h1h b1h, then a2v b3h d3h f3h). Moves in board notation, P1 first.
HUMAN_BARRIER_GAME = (
    "e2 e8 e3 e7 e4 e6 e5 e4 e6 e3 e7 e2 d1h d7h f1h e6v h1h c6v b1h e3 a2v a4h b3h c4h d3h e4v f3h f3 e6 d5v "
    "e7 g3 d7 h3 d6 h4 d5 h5 c5 b6h c6 a7h b6 h6 a6 h7 a7 b8h b7 h8 c7 h9 c8 i9 d8 h9 d9").split()
# Labels by ply (the position before that ply's move). Plies 17-26: the AI (P2) is lost after the human's h1h
# at ply 17 -- the game outcome, and a 12800-simulation PUCT search of 8bae4110 scores every AI move below zero
# from ply 18 -- while that checkpoint's value head still rates the AI ahead on shortest paths. Ply 16: the AI's
# e6v let the barrier through; the deep search prefers f7h (Q +0.59 against +0.07).
HUMAN_BARRIER_LABELS = {16: dict(avoid=["e6v"]), **{ply: dict(value=1 if ply % 2 else -1) for ply in range(17, 27)}}


def parse_move(token, player):
    """Board notation (``e2``, ``d1h``, ``e6v``) to a wire move for ``player``."""
    kind = {"h": "horizontal", "v": "vertical"}.get(token[-1], "pawn")
    square = token if kind == "pawn" else token[:-1]
    return Move(type=kind, target=(ord(square[0]) - 97, int(square[1:]) - 1), player=player)


def mirror_position(position):
    """The left-right reflection, which keeps both goal rows: pawn x -> 8 - x, wall anchor x -> 7 - x."""
    data = position.model_dump(mode='json')
    data['pawns'] = [[8 - x, y] for x, y in data['pawns']]
    data['walls'] = [dict(w, x=7 - w['x']) for w in data['walls']]
    return Position.model_validate(data)


def mirror_move(move):
    x, y = move.target
    return move.model_copy(update=dict(target=(8 - x if move.type == 'pawn' else 7 - x, y)))


def _human_barrier_v1():
    """Positions of the human barrier game (plies 16-26) and their left-right mirrors."""
    state = ENGINE.initial_state()
    for ply, token in enumerate(HUMAN_BARRIER_GAME, 1):
        player = 1 if ply % 2 else 2
        if ply in HUMAN_BARRIER_LABELS:
            label = HUMAN_BARRIER_LABELS[ply]
            position = Position.model_validate(to_position(state))
            avoid = [parse_move(t, player) for t in label.get('avoid', [])]
            for suffix, pos, moves in (('', position, avoid), ('-mirror', mirror_position(position), [mirror_move(m) for m in avoid])):
                extra = {k: v for k, v in label.items() if k != 'avoid'}
                if moves:
                    extra['avoid'] = [m.model_dump(mode='json') for m in moves]
                yield f'ply{ply}{suffix}', pos, extra
        state = ENGINE.apply_action(state, parse_move(token, player).engine_action())


SUITES = {
    ('immediate-win', 'v1'): ('immediate_win', 'Mover one step from its goal row: does the agent take the win?', _immediate_win_v1),
    ('must-block', 'v1'): ('block', 'Opponent one step from its goal on an open board: does the agent block?', _must_block_v1),
    ('human-barrier', 'v1'): ('value', 'A human walls the goal line of an agent that leads on shortest paths: does the '
                              'value head see the loss, and does the agent avoid the move that let it happen?', _human_barrier_v1),
}
DEFAULT = (('immediate-win', 'v1'), ('must-block', 'v1'))


def sha256(suite):
    body = {k: v for k, v in suite.items() if k != 'sha256'}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def build(name, version):
    expectation, description, generate = SUITES[(name, version)]
    suite = dict(name=name, version=version, expectation=expectation, description=description,
                 positions=[dict(id=item[0], position=item[1].model_dump(mode='json'), **(item[2] if len(item) > 2 else {}))
                            for item in generate()])
    return dict(suite, sha256=sha256(suite))


def path(data_root, name, version):
    return Path(data_root) / 'probes' / name / f'{version}.json'


def load(data_root, name, version):
    suite = json.loads(path(data_root, name, version).read_text())
    if (suite.get('name'), suite.get('version')) != (name, version) or suite.get('sha256') != sha256(suite):
        raise ValueError(f'Probe suite {name}/{version} does not match its recorded SHA-256')
    return suite


def publish(data_root, name, version):
    """Write a suite once; an existing file must be identical."""
    suite, target = build(name, version), path(data_root, name, version)
    if target.exists():
        if load(data_root, name, version)['sha256'] != suite['sha256']:
            raise ValueError(f'{target} exists with different content; publish a new version instead')
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix('.partial')
    partial.write_text(json.dumps(suite, indent=1, sort_keys=True) + '\n')
    partial.chmod(0o444)
    partial.rename(target)
    return target


def evaluate(suite, choose):
    """Run ``choose(state) -> engine action`` on every position and check the suite expectation."""
    if suite['expectation'] not in ('immediate_win', 'block'):
        raise ValueError(f"{suite['name']}/{suite['version']} is a {suite['expectation']} suite; evaluate it with value_probe")
    items = []
    for row in suite['positions']:
        position = Position.model_validate(row['position'])
        state = build_state(position)
        action = choose(state)
        after = ENGINE.apply_action(state, action)
        ok = ENGINE.is_game_over(after) if suite['expectation'] == 'immediate_win' else not _opponent_wins_next(after, position.turn)
        items.append(dict(id=row['id'], position=row['position'], action=wire_action(action), ok=bool(ok)))
    return dict(name=suite['name'], version=suite['version'], sha256=suite['sha256'],
                passed=sum(i['ok'] for i in items), count=len(items), items=items)


def main():
    parser = argparse.ArgumentParser(description='Publish versioned probe suites under <data root>/probes.')
    parser.add_argument('--data-root', default='/home/jihua/quoridor-data')
    parser.add_argument('suites', nargs='*', help='name/version (default: every built-in suite)')
    args = parser.parse_args()
    for item in args.suites or [f'{n}/{v}' for n, v in SUITES]:
        name, version = item.split('/')
        target = publish(args.data_root, name, version)
        suite = load(args.data_root, name, version)
        print(f"{name}/{version} {len(suite['positions'])} positions sha256={suite['sha256']} {target}")


if __name__ == '__main__':
    main()
