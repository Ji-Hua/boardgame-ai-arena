"""The goals of the project: lines of strength, and the node of the tree that first crossed each."""
from __future__ import annotations

import math

from .. import compare, networks
from ..lang import say
from ..shapes import Goal, GoalHit, Link
from . import models

BOOK = 'gate-v4-d2d3'
# id, opponent, with search, rule ('rate': the win rate reaches the line; 'time': not slower than the opponent and the
# lower end of the 95 % interval above the line), line, Chinese and English title and condition
GOALS = (
    ('direct-d2', 'D2', False, 'rate', 0.70, '无搜索胜 Minimax D2', '只用网络直接走子（不搜索），在 gate-v4 验收开局集上对 Minimax D2 胜率 ≥ 70%',
     'Beat Minimax D2 without search', 'Playing the network\'s move directly (no search), a win rate of at least 70 % against Minimax D2 on the gate-v4 acceptance book'),
    ('time-d3', 'D3', True, 'time', 0.50, '等时击败 Minimax D3', '每步耗时不超过 Minimax D3，在 gate-v4 验收开局集上对 D3 胜率的 95% 下界 > 50%',
     'Beat Minimax D3 in equal time', 'Taking no more time per move than Minimax D3, the lower end of the 95 % interval of the win rate against D3 on the gate-v4 acceptance book above 50 %'),
)


def wilson(wins, games, z=1.96):
    if not games:
        return 0.0
    p = wins / games
    return (p + z * z / (2 * games) - z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games))) / (1 + z * z / games)


def goals(db):
    out = []
    for (id, opponent, search, rule, line, title, about, title_en, about_en), hits in measured(db):
        reached = [h for ok, h in hits if ok]
        out.append(Goal(id=id, title=say(title, title_en), about=say(about, about_en), opponent=opponent, book=BOOK, line=line, limit=hits.limit if rule == 'time' else None,
                        first=min(reached, key=lambda h: (h.when, -h.rate)) if reached else None,
                        best=max((h for ok, h in hits if ok or rule == 'rate'), key=lambda h: h.rate, default=None),
                        reached=len({h.card for h in reached})))
    return out


class _Hits(list):
    limit = None


def measured(db):
    """[(goal, [(crossed, GoalHit)])]: every way of playing a model measured on a goal's openings."""
    sticks = compare.fixed_opponents(db)
    from .tree import boxes
    box, _ = boxes(db)
    files = {r['sha256']: r for r in db.execute(models.MODEL)}
    times = {(r['network'], r['search'], r['simulations']): r['ms'] for r in db.execute('SELECT * FROM timings')}
    minimax = {r['network']: r['ms'] for r in db.execute("SELECT * FROM timings WHERE network LIKE 'Minimax D%'")}
    # Identical games count once, but only within the book: its short openings also come up in other books.
    rows = db.execute('''WITH g AS (SELECT DISTINCT g.p1, g.p2, op.position, g.moves, g.winner FROM games g JOIN openings op ON op.id = g.opening_id WHERE op.book_id = ?)
        SELECT p.id, p.name, p.model, p.search, p.simulations, p.settings, o.id opponent,
        sum(CASE WHEN (g.p1 = p.id AND g.winner = 1) OR (g.p2 = p.id AND g.winner = 2) THEN 1.0 WHEN g.winner = 0 THEN 0.5 ELSE 0 END) wins, count(*) games
        FROM g JOIN players p ON p.id IN (g.p1, g.p2) AND p.kind = 'model' JOIN players o ON o.id = CASE WHEN g.p1 = p.id THEN g.p2 ELSE g.p1 END
        GROUP BY p.id, o.id''', (BOOK,)).fetchall()
    out = []
    for goal in GOALS:
        id, opponent, search, rule, line = goal[:5]
        hits, limit = _Hits(), minimax.get(f'Minimax {opponent}')
        hits.limit = limit
        for r in rows:
            if r['opponent'] != sticks.get(opponent) or bool(r['search']) != search or r['settings'] != '{}' or r['model'] not in files:
                continue
            m = files[r['model']]
            net = networks.describe(m)
            ms = net and times.get((net['key'], r['search'] or '', r['simulations'] or 0))
            rate, low = r['wins'] / r['games'], wilson(r['wins'], r['games'])
            ok = rate >= line if rule == 'rate' else (ms is not None and limit is not None and ms <= limit and low > line)
            hits.append((ok, GoalHit(card=box.get(r['model'], r['model']), model=Link(id=m['sha256'], name=m['name']), player=r['name'], search=r['search'],
                                     simulations=r['simulations'], wins=r['wins'], games=r['games'], rate=rate, low=low, ms=ms, when=m['trained'] or 0)))
        out.append((goal, hits))
    return out
