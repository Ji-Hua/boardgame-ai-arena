"""Where was a game won and lost? One strong player, the judge, looks at every position of it.

It looks at everything with SCAN simulations, then with DEEP ones wherever the chance to win jumps from one position to the
next, so that a trap it overlooks itself at first is found as well. What a move lost is the chance after the best other move minus
the chance after the move that was played; the latter comes from the search of the next position, one move deeper. Two
searches never agree exactly, so small losses mean nothing: from MISTAKE on they count.
"""
from __future__ import annotations

from . import rules

JUDGE = '518e6df39e98158120b48f6f373f3c21ef67ab491cb0a69d8d70fdcaf8dc422c'
SCAN, DEEP, ROUNDS = 400, 1600, 4
KEY = f'{JUDGE[:12]} puct {SCAN} {DEEP} 2'  # names the stored answers; raise the last number when the answer changes
MISTAKE, BLUNDER = 0.1, 0.2
TRUSTED = 0.02  # the share of the visits a move needs before its chance to win is believed
SHOWN = 6       # candidate moves kept for a position


def candidates(thought, played=None, shown=SHOWN):
    """The first moves of a thought, and the one that was played wherever it stands. -> ([candidate], place of the played move from 1)"""
    place = thought.moves.index(played) if played in thought.moves else None
    keep = list(range(min(shown, len(thought.moves)))) + ([place] if place is not None and place >= shown else [])
    at = lambda values, i: None if values is None or values[i] is None else round(min(999.0, max(-999.0, values[i])), 4)  # Minimax: infinite is a win
    return [dict(move=thought.moves[i], rank=i + 1, share=at(thought.share, i), win=at(thought.win, i), score=at(thought.score, i)) for i in keep], place if place is None else place + 1


class Game:
    """The chances of one game, from the judge's thoughts of its positions."""

    def __init__(self, moves, first):
        self.moves, self.plies, self.states = moves, range(first, len(moves) + 1), rules.states(moves)
        self.turns, self.thoughts, self.depth = [rules.side(s) for s in self.states], {}, {}

    def add(self, plies, thoughts, simulations):
        for ply, thought in zip(plies, thoughts):
            self.thoughts[ply], self.depth[ply] = thought, simulations

    def chance(self, player, ply):
        end = rules.winner(self.states[ply])
        if end:
            return float(end == player)
        value = self.thoughts[ply].value
        return value if self.turns[ply] == player else 1 - value

    def doubtful(self):
        """Positions not searched deeply yet at a jump: one of its two sides is wrong, or a mistake was made there."""
        jumps = [ply for ply in self.plies[:-1] if abs(self.chance(1, ply) - self.chance(1, ply + 1)) >= MISTAKE or self.loss(ply) >= MISTAKE]
        return [p for p in sorted({p for ply in jumps for p in (ply, ply + 1)}) if self.depth[p] < DEEP and not rules.winner(self.states[p])]

    def loss(self, ply):
        thought, me = self.thoughts[ply], self.turns[ply]
        others = [win for move, share, win in zip(thought.moves, thought.share, thought.win) if move != self.moves[ply] and share >= TRUSTED and win is not None]
        return max(0.0, max(others) - self.chance(me, ply + 1)) if others else 0.0

    def defeat(self, winner):
        """Where the loser lost it. worst: its move that gave away most, if any is a mistake; behind: the number of moves after
        which its chance never came back to one half, None if it was below that all the time."""
        if not winner:
            return None
        loser, first = 3 - winner, self.plies[0]
        own = [ply for ply in self.plies[:-1] if self.turns[ply] == loser]
        worst = max(own, key=self.loss, default=None)
        good = [ply for ply in self.plies if self.chance(loser, ply) >= 0.5]
        return dict(player=loser, worst=worst if worst is not None and self.loss(worst) >= MISTAKE else None, behind=good[-1] + 1 if good else None, start=round(self.chance(loser, first), 4))


def review(think, moves, first, winner, deep=True):
    """think(plies, simulations): the judge's thoughts before these plies; first: where the opening book ends. -> what is stored"""
    game = Game(moves, first)
    game.add(game.plies, think(list(game.plies), SCAN), SCAN)
    for _ in range(ROUNDS if deep else 0):
        again = game.doubtful()
        if not again:
            break
        game.add(again, think(again, DEEP), DEEP)
    positions, sides = [], {1: [], 2: []}
    for ply in game.plies:
        played = moves[ply] if ply < len(moves) else None
        options, rank = candidates(game.thoughts[ply], played)
        loss = None if played is None else round(game.loss(ply), 4)
        if played is not None:
            sides[game.turns[ply]].append((loss, rank == 1))
        positions.append(dict(ply=ply, chance=round(game.chance(1, ply), 4), simulations=game.depth[ply], moves=options, rank=rank, loss=loss))
    return dict(complete=deep, positions=positions, sides=[_side(sides[p]) for p in (1, 2)], defeat=game.defeat(winner))


def _side(rows):
    n = len(rows) or 1
    return dict(moves=len(rows), loss=round(sum(x for x, _ in rows) / n, 4), agreement=round(sum(same for _, same in rows) / n, 4),
                mistakes=sum(MISTAKE <= x < BLUNDER for x, _ in rows), blunders=sum(x >= BLUNDER for x, _ in rows))
