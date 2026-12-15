"""The family tree of the models, and the numbers that can be drawn against their strength."""
from __future__ import annotations

from collections import defaultdict
import re

from .. import compare, networks
from ..lang import originals, say
from ..shapes import Branch, Evidence, FixedPoint, Link, ModelLine, Point, Points, Reason, Route, Source, Tree, TreeCard, TreeResult
from . import goals, models, origins

ROUTES = (  # id, Chinese title and description, English title and description
    ('mlp', 'MLP 强化学习', '随机初始化，DQN 训练', 'MLP reinforcement learning', 'Random initialization, DQN training'),
    ('cnn', 'CNN 强化学习', '随机初始化，DQN 训练，后期引入示范数据', 'CNN reinforcement learning', 'Random initialization, DQN training, demonstration data added later'),
    ('imitation', 'Minimax 行为克隆', '监督学习 Minimax 的动作标签', 'Minimax behavior cloning', 'Supervised learning of Minimax action labels'),
    ('finetune', '克隆后强化微调', '以 D2 克隆模型为起点的 DAgger、PPO、DQN 与小规模 AlphaZero', 'RL fine-tuning after cloning', 'DAgger, PPO, DQN and small-scale AlphaZero starting from the D2 clone'),
    ('value', '价值头校准', '为搜索提供可靠的局面价值估计', 'Value head calibration', 'Reliable position values for the search'),
    ('distill', '搜索策略蒸馏', '将 PUCT / Gumbel 搜索策略蒸馏至无搜索网络', 'Search policy distillation', 'Distilling PUCT / Gumbel search policies into a network that plays without search'),
    ('big', '大规模残差网络', '扩大网络容量，迭代生成并标注新数据', 'Large residual networks', 'Larger networks, with new data generated and labelled in rounds'),
    ('other', '其他', '尚未归类', 'Other', 'Not yet classified'))


def routes():
    return [Route(id=i, title=say(t, te), about=say(a, ae)) for i, t, a, te, ae in ROUTES]


SETTLED = 7 * 86400  # a branch without games that is older than this compared with the latest one was left behind
CHECKPOINT = re.compile(r'_(?:ep|update|step)\d+|-best$')


def boxes(db):
    """Which box each model is in: {model: box id}, {box id: row of the table cards}. Checkpoints of one training share a
    box, which is named after the one that was rated, or else after the last."""
    cards = {r['id']: r for r in db.execute('SELECT * FROM cards')}
    rated = {r[0] for r in db.execute("SELECT p.model FROM players p JOIN ratings t ON t.player = p.id WHERE p.kind = 'model'")}
    rows, families, box = db.execute('SELECT sha256, name, run_id, card, trained FROM models').fetchall(), defaultdict(list), {}
    for r in rows:
        if r['card']:
            box[r['sha256']] = r['card']
        else:
            families[r['run_id'] or r['sha256'], CHECKPOINT.sub('', r['name'])].append(r)
    for family in families.values():
        chosen = max(family, key=lambda r: (r['sha256'] in cards, not r['name'].endswith('-best'), r['sha256'] in rated, r['trained'] or 0))['sha256']
        box.update({r['sha256']: chosen for r in family})
    return {sha: box.get(b, b) for sha, b in box.items()}, cards


def _measures(found, value_only):
    """The ways of playing two models can be compared by, the most telling first. A new value head changes only the play with a search."""
    plain = {(s.search, s.simulations): s.player for s in found if not s.settings}
    return {how: player for how, player in plain.items() if how[0] or not value_only}


class _Judge:
    def __init__(self, db, players):
        self.scores = {d: compare.opening_scores(db, players, stick) for d, stick in compare.fixed_opponents(db).items()}
        self.sets = defaultdict(set)
        for player, rates in models.by_set(db).items():
            for r in rates:
                self.sets[player, r.opponent].add(r.purpose)

    def __call__(self, a, b):
        """a, b: _measures -> the difference in the first way of playing both were tested in, or None. sets: the kinds of openings it was measured on."""
        for how in sorted(a.keys() & b.keys(), key=lambda h: (h[0] is not None, h[0] == 'gumbel', -(h[1] or 0))):
            for d in (('D2', 'D3') if how[0] is None else ('D3', 'D2')):
                result = compare.difference(self.scores.get(d, {}).get(a[how]), self.scores.get(d, {}).get(b[how]))
                if result:
                    mine, other = self.sets[a[how], d], self.sets[b[how], d]
                    return dict(result, opponent=d, search=how[0], simulations=how[1], sets=sorted(mine & other or mine | other))
        return None


def _cards(db):
    """-> (the boxes in the order of time, {model: box id}, rows of the table cards, {model: [Strength]}, {run: Training}, {model: its network})"""
    box, cards = boxes(db)
    stored, empty = originals(db, 'cards', ('title', 'note', 'mark')), dict.fromkeys(('title', 'title_en', 'note', 'note_en', 'mark', 'mark_en'))
    named = lambda said: said and said['comparison'] and say(said['comparison'], said['comparison_en'] or said['comparison'])
    rows = {r['sha256']: r for r in db.execute(models.MODEL)}
    inside = defaultdict(list)
    for sha, b in box.items():
        inside[b].append(sha)
    shown = [b for b in inside if b in rows and not (b in cards and cards[b]['hidden'])]
    found = models.strengths(db, shown)
    trained = origins.trainings(db, {rows[b]['run_id'] for b in shown if rows[b]['run_id']} | {c for c in cards if c not in rows})
    errors = {r['player']: r['error'] for r in db.execute('SELECT player, error FROM ratings')}
    greedy = {t.model.id: t for t in origins.tests(db, shown) if t.metric == 'greedy'}
    run_names = {r['id']: r for r in db.execute('SELECT id, name, created, finished FROM runs')}
    files, times = {r['sha256']: r for r in db.execute('SELECT * FROM models')}, {(r['network'], r['search'], r['simulations']): r['ms'] for r in db.execute('SELECT * FROM timings')}
    nets = {b: networks.describe(files[b]) for b in shown}
    visible, out = set(shown), {}

    for b in shown:
        m, said, t = rows[b], cards.get(b), trained.get(rows[b]['run_id'])
        sources = []

        def source(link, relation):
            card = link and box.get(link.id)
            if card in visible and card != b and all(s.card != card for s in sources):
                sources.append(Source(card=card, name=rows[card]['name'], relation=relation))

        source(m['parent'] and Link(id=m['parent'], name=''), 'weights')
        for d in t.data if t else ():  # the newest data first
            for who in d.recipe.teachers:
                source(who.model, 'teacher')
                source(who.value, 'teacher')
        for d in t.data if t else ():
            for who in d.recipe.players:
                source(who.model, 'player')
        first = next((s for s in sources if s.relation != 'player'), None)
        out[b] = TreeCard(
            id=b, title=(said and said['title']) or m['name'], model=ModelLine(**models.line(m)), run=Link(id=m['run_id'], name=run_names[m['run_id']]['name']) if m['run_id'] else None,
            route=(said and said['route']) or '', when=m['trained'] or 0, parent=first.card if first else None, relation=first.relation if first else None, sources=sources,
            comparison=said and said['comparison'], comparison_title=named(said), trains=t.recipe.trains if t else None, greedy=greedy.get(b),
            results=[TreeResult(search=s.search, simulations=s.simulations, elo=s.elo, error=errors.get(s.player), d2=s.d2, d3=s.d3, sets=s.sets, ms=nets[b] and times.get((nets[b]['key'], s.search or '', s.simulations or 0)))
                     for s in found.get(b, []) if not s.settings],
            fate='untested', reason=None, marks=[], mark=said and said['mark'], note=said and said['note'], texts=stored.get(b) or empty,
            also=[Link(id=s, name=rows[s]['name']) for s in sorted(inside[b], key=lambda s: rows[s]['trained'] or 0) if s != b])
    for id, said in cards.items():  # runs whose model was not kept
        if id in run_names and id not in rows and not said['hidden']:
            run, t = run_names[id], trained.get(id)
            out[id] = TreeCard(id=id, title=said['title'] or run['name'], model=None, run=Link(id=id, name=run['name']), route=said['route'] or '', when=run['created'] or run['finished'] or 0,
                               parent=None, relation=None, sources=[], comparison=said['comparison'], comparison_title=named(said), trains=t.recipe.trains if t else None, results=[], greedy=None,
                               fate='untested', reason=None, marks=[], mark=said['mark'], note=said['note'], texts=stored.get(id) or empty, also=[])

    order = sorted(out.values(), key=lambda c: c.when)
    for c in order:  # a model nobody has sorted yet belongs to the line it came from
        c.route = c.route or (out[c.parent].route if c.parent else 'other')
    return order, box, cards, found, trained, nets


def tree(db):
    order, box, cards, found, trained, nets = _cards(db)
    judge = _Judge(db, {s.player for c in order for s in found.get(c.id, []) if not s.settings})
    _fates(order, cards, found, judge)
    best, out = _marks(db, order, box), {c.id: c for c in order}
    main = [best] if best else []
    while main and out[main[-1]].parent and out[main[-1]].parent not in main:
        main.append(out[main[-1]].parent)
    aims = goals.goals(db)
    for g in aims:  # the card that first crossed a goal says so
        if g.first and g.first.card in out:
            out[g.first.card].marks.append(f'goal:{g.id}')
    return Tree(routes=[r for r in routes() if any(c.route == r.id for c in order)], cards=order, branches=_branches(db, order, box, found, judge, trained, nets), opponents=_fixed(db), main=main, seeds=origins.seeds(db), goals=aims)


def _fates(order, cards, found, judge):
    """What came of each model: something was built on it, it lost a comparison, or neither."""
    ways = {c.id: _measures(found.get(c.id, []), c.trains == 'value') for c in order}
    used = {s.card for c in order for s in c.sources}
    groups = defaultdict(list)
    for c in order:
        groups[c.comparison or c.run and c.run.id].append(c)
    for c in order:
        said = cards.get(c.id)
        if said and said['fate']:
            c.fate = said['fate']
        elif c.id in used:
            c.fate = 'kept'
        elif not c.results and c.greedy is None:
            c.fate = 'untested'
        else:
            c.fate = 'open'
            rivals = [(judge(ways[c.id], ways[r.id]), r.id) for r in groups[c.comparison or c.run and c.run.id] if r.id != c.id]
            lost = min(((d['difference'], id) for d, id in rivals if d and d['verdict'] == 'worse'), default=None)
            against = judge(ways[c.id], ways[c.parent]) if c.parent else None
            if lost:
                c.fate, c.reason = 'dropped', Reason(kind='sibling', against=lost[1], difference=lost[0])
            elif against and against['verdict'] != 'better':
                c.fate, c.reason = 'dropped', Reason(kind='parent', against=c.parent, difference=against['difference'])


def _branches(db, order, box, found, judge, trained, nets):
    """Every comparison, and every card that stands alone, with the experiments it belongs to, what the games say about it
    and what became of it. It is an improvement if at least one of its models is clearly better than the baseline, with the
    number of its models taken into account."""
    said, by, groups = {r['id']: r for r in db.execute('SELECT * FROM branches')}, {c.id: c for c in order}, defaultdict(list)
    stored = originals(db, 'branches', ('conclusion',))
    for c in order:
        groups[c.comparison or c.id].append(c)
    experiments = defaultdict(dict)  # {card: {experiment: title}}
    for r in db.execute('''SELECT m.sha256, e.id, e.title FROM models m LEFT JOIN runs r ON r.id = m.run_id JOIN experiments e ON e.id IN (m.experiment_id, r.experiment_id)'''):
        experiments[box.get(r['sha256'])][r['id']] = r['title']
    for r in db.execute('SELECT r.id run, e.id, e.title FROM runs r JOIN experiments e ON e.id = r.experiment_id'):
        if r['run'] in by:
            experiments[r['run']][r['id']] = r['title']
    out = []
    for id, cards in groups.items():
        row, measured = said.get(id), []
        baseline = row and box.get(row['baseline'])
        for c in cards:
            against = baseline if baseline in by else c.parent
            if against and against != c.id:
                d = judge(*(_measures(found.get(x.id, []), x.trains == 'value') for x in (c, by[against])))
                if d:
                    measured.append(Evidence(card=c.id, against=against, changes=origins.changed(*(trained.get(x.run and x.run.id) for x in (c, by[against])), (nets.get(c.id), nets.get(against))), **d))
        for e in measured:
            e.verdict = compare.judge(e.difference, e.error, len(measured))
        measured.sort(key=lambda e: -e.difference)
        verdicts = {e.verdict for e in measured}
        computed = 'untested' if not verdicts else 'improved' if 'better' in verdicts else {'worse': 'degraded', 'equivalent': 'equivalent'}.get(next(iter(verdicts)), 'unclear') if len(verdicts) == 1 else 'unclear'
        own = {c.id for c in cards} - {baseline}
        used = any(s.card in own for c in order if c.id not in own for s in c.sources) or any(c.id in own and any(m.startswith('best') for m in c.marks) for c in cards)
        since, waiting = order[-1].when - max(c.when for c in cards), any(c.id in own and c.fate == 'untested' for c in cards)
        decision = 'adopted' if used else 'stopped' if since > (SETTLED if waiting else 0) else 'open'  # the work went on without it, or it is the latest
        named = {k: title for c in cards for k, title in experiments[c.id].items()}
        out.append(Branch(id=id, title=cards[0].comparison_title or cards[0].title, texts=stored.get(id) or dict(conclusion=None, conclusion_en=None), route=cards[0].route, cards=[c.id for c in cards], when=max(c.when for c in cards), experiments=[Link(id=k, name=v) for k, v in named.items()],
                          verdict=(row and row['verdict']) or computed, stated=bool(row and row['verdict']), decision=(row and row['decision']) or decision, decided=bool(row and row['decision']),
                          evidence=measured, conclusion=(row and row['conclusion']) or (cards[0].note if len(cards) == 1 else None)))
    return out


def _marks(db, order, box):
    """Set the marks that follow from the results -> the box of the strongest model without search."""
    ranking, by = models.ranking(db), {c.id: c for c in order}
    best = None
    for group, mark in (('direct', 'best-direct'), ('search', 'best-search')):
        leading = [c for p in getattr(ranking, group) if p.leading and not p.settings and (c := by.get(box.get(p.model.sha256)))]
        for c in leading:
            if mark not in c.marks:
                c.marks.append(mark)
            if c.fate == 'open' or c.reason:  # nothing can be told to be better than it
                c.fate, c.reason = 'kept', None
        if group == 'direct' and leading:
            best = leading[0].id
    first = next((c for c in order if any(r.d3 and r.d3.error is not None and r.d3.rate - r.d3.error > .5 for r in c.results)), None)
    if first:
        first.marks.append('first-d3')
    elo = {c.id: next((r.elo for r in c.results if r.search is None), None) for c in order}
    steps = [(elo[c.id] - elo[c.parent], c.id) for c in order if c.parent and c.trains != 'value' and elo[c.id] is not None and elo[c.parent] is not None]
    if steps:
        by[max(steps)[1]].marks.append('biggest-step')
    return best


def _fixed(db, times={}):
    """The opponents that never change."""
    return [FixedPoint(name=r['name'], elo=r['elo'], ms=times.get((r['name'], '', 0)))
            for r in db.execute("SELECT p.name, t.elo FROM players p JOIN ratings t ON t.player = p.id WHERE p.kind != 'model' AND p.settings = '{}' ORDER BY t.elo")]


def points(db):
    order, box, *_ = _cards(db)
    route = {c.id: c.route for c in order}
    rows, nets = {r['sha256']: r for r in db.execute('SELECT * FROM models')}, {}
    trained = origins.trainings(db, {r['run_id'] for r in rows.values() if r['run_id']})
    times, setups = {}, set()
    for r in db.execute('SELECT * FROM timings'):
        times[r['network'], r['search'], r['simulations']] = r['ms']
        setups.add(r['setup'])
    out = []
    for r in db.execute('''SELECT p.model, p.search, p.simulations, t.elo, t.error FROM players p JOIN ratings t ON t.player = p.id
                           WHERE p.kind = 'model' AND p.settings = '{}' AND t.elo IS NOT NULL ORDER BY t.elo'''):
        m = rows[r['model']]
        if box[m['sha256']] not in route:
            continue
        net = nets.setdefault(m['sha256'], networks.describe(m))
        t = trained.get(m['run_id'])
        counts = [d.positions for d in t.data] if t else []
        out.append(Point(
            model=Link(id=m['sha256'], name=m['name']), card=box[m['sha256']], route=route[box[m['sha256']]], network=net and net['title'], search=r['search'], simulations=r['simulations'],
            elo=r['elo'], error=r['error'], parameters=net['parameters'] if net else m['parameters'], positions=sum(counts) if counts and None not in counts else None,
            seconds=t.cost.seconds / (t.cost.students or 1) if t and t.cost.seconds else None, ms=net and times.get((net['key'], r['search'] or '', r['simulations'] or 0))))
    return Points(points=out, opponents=_fixed(db, times), setup=next(iter(setups)) if len(setups) == 1 else None)
