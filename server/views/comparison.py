"""Several models next to each other: what is different about them, and what it did to their strength."""
from __future__ import annotations

from .. import compare
from ..shapes import Cell, Comparison, Difference, Protocol
from . import models, origins

MOST = 5


def compared(db, shas, base=None):
    """shas: 1 to MOST models, as models.detail takes them. base: the one the others are measured against, else the first. None if one is unknown."""
    found = [models.detail(db, s) for s in dict.fromkeys(shas)]
    if None in found or not found:
        return None
    found = list({m.sha256: m for m in found}.values())
    base = next((m.sha256 for m in found if base and m.sha256.startswith(base)), found[0].sha256)
    plain = {m.sha256: {(s.search, s.simulations): s for s in m.strengths if not s.settings} for m in found}
    players = {s.player for by in plain.values() for s in by.values()}
    scores = {d: compare.opening_scores(db, players, stick) for d, stick in compare.fixed_opponents(db).items()}
    protocols = []
    for way in sorted({w for by in plain.values() for w in by}, key=lambda w: (w[0] is not None, w[0] != 'puct', w[1] or 0)):
        for opponent in scores:
            cells = []
            for m in found:
                s, b = plain[m.sha256].get(way), plain[base].get(way)
                rate = s and getattr(s, opponent.lower())
                d = compare.difference(scores[opponent].get(s.player), scores[opponent].get(b.player), len(found) - 1) if rate and b and m.sha256 != base else None
                cells.append(Cell(model=m.sha256, rate=rate, sets=[x for x in s.sets if x.opponent == opponent] if s else [],
                                  difference=Difference(opponent=opponent, search=way[0], simulations=way[1], **d) if d else None))
            if any(c.rate for c in cells):
                protocols.append(Protocol(opponent=opponent, search=way[0], simulations=way[1], cells=cells))
    return Comparison(models=found, base=base, protocols=protocols, seeds=origins.seeds(db))
