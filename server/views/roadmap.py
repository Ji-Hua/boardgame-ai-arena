"""The roadmap and the two templates behind it: one for every model, one for every direction of experiment."""
from __future__ import annotations

import json
import os

from .. import networks, roadmap
from ..lang import english, say
from ..shapes import Bar, CardFact, Chart, DirectionDetail, Fact, Line, Link, MapDirection, MapModel, ModelSheet, Roadmap, RunFact
from . import games, models, tree
from .goals import wilson

RANDOM = 'random_legal'
FIXED = {'Random': 0, 'Greedy': 1, 'Minimax D1': 2, 'Minimax D2': 3, 'Minimax D3': 4}
METHOD = {'dqn': 'DQN', 'ppo': 'PPO', 'imitation': ('模仿学习', 'imitation'), 'dagger': 'DAgger', 'value': ('价值头训练', 'value-head training'),
          'distillation': ('搜索蒸馏', 'search distillation'), 'self-play': ('自博弈', 'self-play')}
START = {'random': ('从零开始', 'from scratch'), 'model': ('继承权重', 'from its weights'), 'convolutions': ('继承卷积层', 'from its convolutions')}


def _say(v):
    return say(*v) if isinstance(v, tuple) else v


def _rate(wins, games):
    return dict(value=wins / games, low=wilson(wins, games), high=1 - wilson(games - wins, games), wins=wins, games=games)


def _network(arch, layers):
    layers = json.loads(layers) if layers else []
    return ('MLP ' + '×'.join(map(str, layers))) if arch == 'mlp' else (f"CNN {'-'.join(map(str, layers))}" if arch == 'cnn' else arch)


def _count(n):
    return say(f'{n / 1e4:,.0f} 万', f'{n / 1e3:,.0f}k') if n < 1e6 else say(f'{n / 1e4:,.0f} 万', f'{n / 1e6:.2f}M')


def _search(r):
    return f"{r.search.upper() if r.search == 'puct' else r.search.capitalize()} {r.simulations}" if r.search else say('无搜索', 'no search')


_kept = {}


def _records(db):
    """The records, read again only when the database changed; one copy for each language."""
    path = db.execute('PRAGMA database_list').fetchone()[2]
    if not path:
        return _Records(db)
    key, stamp = (path, english()), tuple(os.stat(f).st_mtime_ns if os.path.exists(f) else 0 for f in (path, path + '-wal'))
    found = _kept.get(key)
    if not found or found[0] != stamp:
        found = _kept[key] = (stamp, _Records(db))
    found[1].db = db
    return found[1]


class _Records:
    def __init__(self, db):
        self.db = db
        self.tree = tree.tree(db)
        self.cards = {c.id: c for c in self.tree.cards}
        self.card_of = {c.model.sha256: c for c in self.tree.cards if c.model}
        rows = db.execute('SELECT * FROM models ORDER BY trained').fetchall()
        self.by_sha = {r['sha256']: r for r in rows}
        # a name some models share stands for the one with a card in the tree, else the newest
        self.models = {r['name']: r for r in sorted(rows, key=lambda r: r['sha256'] in self.card_of)}
        self.runs = {r['name']: r for r in db.execute('SELECT r.*, n.arch, n.layers, n.parameters FROM runs r LEFT JOIN run_networks n ON n.run_id = r.id')}
        self.branches = {b.id: b for b in self.tree.branches}
        self.elos = dict(db.execute("SELECT p.model, t.elo FROM ratings t JOIN players p ON p.id = t.player WHERE p.model IS NOT NULL AND p.search IS NULL AND p.settings = '{}'"))
        self.elos |= {sha: _direct(c) for sha, c in self.card_of.items() if _direct(c) is not None}

    def title(self, name):
        m = self.models[name]
        return self.card_of[m['sha256']].title if m['sha256'] in self.card_of else name

    def checks(self, run_id):
        return self.db.execute('SELECT * FROM checks WHERE run_id = ? AND opponent = ? ORDER BY episode', (run_id, RANDOM)).fetchall()

    def all_mlp(self):
        """Every MLP training of at least 1,000 games; trainings that wrote the same checks count once."""
        own = {m['run_id'] for m in self.models.values()}
        seen, out = set(), []
        for r in sorted(self.runs.values(), key=lambda r: (r['id'] in own, r['name'])):
            if r['arch'] != 'mlp':
                continue
            checks = tuple(tuple(c) for c in self.db.execute('SELECT episode, opponent, games, wins FROM checks WHERE run_id = ? ORDER BY episode, opponent', (r['id'],)))
            if checks and checks[-1][0] >= 1000 and checks not in seen:
                seen.add(checks)
                out.append(r['name'])
        return out

    def ladder(self, sha):
        """{opponent: result} of the model played directly against the fixed opponents."""
        return {r['name']: r for r in self.db.execute('''SELECT o.name, r.* FROM results r JOIN players p ON p.id = r.player JOIN players o ON o.id = r.opponent
            WHERE p.model = ? AND p.search IS NULL AND p.settings = '{}' AND o.kind != 'model' AND o.settings = '{}' AND r.scope = 'all' ''', (sha,)) if r['name'] in FIXED}

    # charts, the same wherever they are used

    def last_rates(self, runs):
        bars, labels = [], [_network(r['arch'], r['layers']) for r in runs]
        for r, label in zip(runs, labels):
            label = label if labels.count(label) == 1 else r['name']
            c = self.checks(r['id'])
            if c:
                c = c[-1]
                bars.append(Bar(label=label, note=r['name'], **_rate(c['wins'], c['games']),
                                detail=say(f"{c['episode']:,} 局训练后，{c['wins']} 胜 / {c['games']} 局", f"after {c['episode']:,} training games, {c['wins']} won / {c['games']} games"), link=Link(id=r['id'], name=r['name'])))
        if bars:
            return Chart(title=say('训练结束时对随机策略的胜率', 'Win rate against Random at the end of training'), unit='rate', bars=bars, lines=[], reference=0.5,
                         source=say(f'来源：{len(bars)} 次训练的定期评测', f'Source: the periodic evaluations of {len(bars)} trainings'))

    def curves(self, runs):
        lines = [Line(label=_network(r['arch'], r['layers']) if len(runs) > 1 else say('对随机策略', 'against Random'), points=[[c['episode'], c['wins'] / c['games']] for c in self.checks(r['id'])],
                      link=Link(id=r['id'], name=r['name'])) for r in runs]
        lines = [l for l in lines if len(l.points) > 1]
        if lines:
            return Chart(title=say('训练过程中对随机策略的胜率', 'Win rate against Random during training'), unit='rate', bars=[], lines=lines, reference=0.5,
                         axis=say('训练局数', 'training games'), source=say('来源：训练日志中的定期评测', 'Source: the periodic evaluations in the training log'))

    def ladder_chart(self, models):
        bars, found = [], {m['sha256']: self.ladder(m['sha256']) for m in models}
        for name in FIXED:
            for m in models:
                r = found[m['sha256']].get(name)
                if r is None:
                    continue
                bars.append(Bar(label=name, group=self.title(m['name']) if len(models) > 1 else None, value=r['rate'], low=max(0, r['rate'] - (r['error'] or 0)), high=min(1, r['rate'] + (r['error'] or 0)),
                                wins=r['wins'], games=r['games'], detail=say(f"{r['wins']} 胜 {r['draws']} 和 {r['losses']} 负", f"{r['wins']} won, {r['draws']} drawn, {r['losses']} lost"),
                                link=Link(id=m['sha256'], name=m['name'])))
        if bars:
            return Chart(title=say('无搜索时对固定对手的胜率', 'Win rate against the fixed opponents, without search'), unit='rate', bars=bars, lines=[], reference=0.5,
                         source=say('来源：统一天梯对局，和棋计半胜', 'Source: the games of the unified ladder; a draw counts half'))

    def elo_chart(self, title, items, start):
        """items: (label, elo, detail, model link); start: the Elo of the model the direction started from, drawn as a line."""
        seen, bars = set(), []
        for label, elo, detail, link in items:
            while label in seen:
                label += ' '
            seen.add(label)
            bars.append(Bar(label=label, value=elo, detail=detail, link=link))
        if bars:
            return Chart(title=title, unit='elo', bars=bars, lines=[], marks=[Bar(label=say('起点', 'start'), value=start)] if start is not None else [],
                         source=say('来源：统一天梯，Minimax D1 = 1500', 'Source: the unified ladder, Minimax D1 = 1500'))


def _best_search(card):
    found = [r for r in card.results if r.search and r.elo is not None]
    return max(found, key=lambda r: r.elo) if found else None


def _direct(card):
    return next((r.elo for r in card.results if r.search is None and r.elo is not None), None)


def _direction(d, rec):
    first = rec.branches.get(d['branches'][0]) if d['branches'] else None
    summary = say(*d['summary']) if d['summary'] else (first.conclusion if first and first.conclusion else '')
    return MapDirection(id=d['id'], source=d['source'], target=d['target'], title=say(*d['title']), verdict=d['verdict'], summary=summary)


def _known(rec):
    names = {m['name'] for m in roadmap.MODELS if m['name'] in rec.models}
    return names, [d for d in roadmap.DIRECTIONS if (d['source'] is None or d['source'] in names) and (d['target'] is None or d['target'] in names)]


def roadmap_view(db):
    rec = _records(db)
    names, directions = _known(rec)
    replaced = {d['source'] for d in directions if d['verdict'] == 'works' and d['target']}
    out = []
    for m in roadmap.MODELS:
        if m['name'] in names:
            row = rec.models[m['name']]
            card = rec.card_of.get(row['sha256'])
            best = _best_search(card) if card else None
            out.append(MapModel(sha256=row['sha256'], name=m['name'], title=rec.title(m['name']), family=(networks.describe(row) or {}).get('family'), elo=rec.elos.get(row['sha256']),
                                search=_search(best) if best else None, search_elo=best.elo if best else None, stage=m['stage'], replaced=m['name'] in replaced))
    return Roadmap(stages=[say(*s) for s in roadmap.STAGES], models=out,
                   directions=[_direction(d, rec) for d in directions])


def direction_view(db, id):
    """One direction: what it tried, how strong each try became against the model it started from, and the trainings."""
    d = next((d for d in roadmap.DIRECTIONS if d['id'] == id), None)
    if d is None:
        raise LookupError(f'unknown direction {id}')
    rec = _records(db)
    cards = list(dict.fromkeys(c for b in d['branches'] if b in rec.branches for c in rec.branches[b].cards))
    cards = [rec.cards[c] for c in cards]
    runs = [rec.runs[n] for n in (rec.all_mlp() if d['runs'] == roadmap.ALL_MLP else d['runs']) if n in rec.runs]
    source = rec.models.get(d['source']) if d['source'] else None
    target = rec.models.get(d['target']) if d['target'] else None
    start = rec.card_of.get(source['sha256']) if source else None
    direct = [(c.title, _direct(c), None, Link(id=c.model.sha256, name=c.model.name)) for c in cards if c.model and _direct(c) is not None]
    searched = [(c.title, s.elo, _search(s), Link(id=c.model.sha256, name=c.model.name)) for c in cards if c.model for s in [_best_search(c)] if s]
    charts = [rec.elo_chart(say('无搜索的 Elo', 'Elo without search'), direct, _direct(start) if start else None) if direct else None,
              rec.elo_chart(say('最好的搜索设置下的 Elo', 'Elo with the best search setting'), searched, (_best_search(start).elo if start and _best_search(start) else None)) if searched else None,
              rec.last_rates(runs), rec.curves(runs) if 1 < len(runs) <= 4 else None,
              rec.ladder_chart([source, target]) if source and target else None]
    facts = []
    relations = {c.relation for c in cards}
    if source and cards:
        facts.append(Fact(label=say('与起点的关系', 'Relation to the start'), value=say('、', ', ').join(
            say(*{'weights': ('继承其权重', 'its weights'), 'teacher': ('以其为教师', 'taught by it'), None: ('重新训练', 'trained anew')}[r]) for r in sorted(relations, key=str))))
    if cards:
        facts.append(Fact(label=say('尝试', 'Tries'), value=str(len(cards))))
    if runs:
        facts.append(Fact(label=say('训练', 'Trainings'), value=str(len(runs))))
    tried = [CardFact(title=c.title, model=Link(id=c.model.sha256, name=c.model.name) if c.model else None, run=c.run, fate=c.fate, elo=_direct(c),
                      search=_search(_best_search(c)) if _best_search(c) else None, search_elo=_best_search(c).elo if _best_search(c) else None) for c in cards]
    out = []
    for r in runs:
        c = rec.checks(r['id'])
        out.append(RunFact(run=Link(id=r['id'], name=r['name']), network=r['arch'] and _network(r['arch'], r['layers']), parameters=r['parameters'],
                           games=c[-1]['episode'] if c else None, wins=c[-1]['wins'] if c else None, checked=c[-1]['games'] if c else None))
    link = lambda m: Link(id=m['sha256'], name=rec.title(m['name'])) if m else None
    return DirectionDetail(direction=_direction(d, rec), source=link(source), target=link(target), facts=facts, charts=[c for c in charts if c], tried=tried, runs=out)


def model_view(db, sha):
    """One model: its strength, its games, its network and how it was trained."""
    rec = _records(db)
    m = rec.models.get(sha) or rec.by_sha.get(sha) or next((x for s, x in rec.by_sha.items() if len(sha) >= 8 and s.startswith(sha)), None)
    if m is None:
        raise LookupError(f'unknown model {sha[:8]}')
    detail = models.detail(db, m['sha256'])
    ladder, elo = rec.ladder(m['sha256']), rec.elos.get(m['sha256'])
    ranked = sorted((e for e in rec.elos.values() if e is not None), reverse=True)
    beaten = [n for n in sorted(ladder, key=FIXED.get) if ladder[n]['rate'] > 0.5]
    unbeaten = [n for n in sorted(ladder, key=FIXED.get) if ladder[n]['rate'] <= 0.5]
    card = rec.card_of.get(m['sha256'])
    best = _best_search(card) if card else None
    parts = []
    if elo is not None:
        parts.append(say(f'无搜索 Elo {elo:.0f}，模型中排第 {ranked.index(elo) + 1} / {len(ranked)}', f'Elo {elo:.0f} without search, number {ranked.index(elo) + 1} of {len(ranked)} models'))
    if best:
        parts.append(say(f'{_search(best)} 时 Elo {best.elo:.0f}', f'Elo {best.elo:.0f} with {_search(best)}'))
    if ladder:
        if beaten:
            parts.append(say(f"无搜索时胜过 {'、'.join(beaten)}" + (f"，胜不过 {unbeaten[0]}" if unbeaten else ''), f"without search it beats {', '.join(beaten)}" + (f", not {unbeaten[0]}" if unbeaten else '')))
        else:
            parts.append(say(f'无搜索时胜不过 {unbeaten[0]}', f'without search it does not beat {unbeaten[0]}'))
    facts = []
    net = networks.describe(m)
    times = {r['network']: r['ms'] for r in db.execute("SELECT * FROM timings WHERE search = ''")}
    if net:
        facts += [Fact(label=say('网络', 'Network'), value=net['title']), Fact(label=say('参数量', 'Parameters'), value=_count(net['parameters']))]
        if net['key'] in times:
            facts.append(Fact(label=say('每步耗时（无搜索）', 'Time per move, no search'), value=f"{times[net['key']]:.2f} ms"))
    recipe = detail.training.recipe if detail and detail.training else None
    if recipe:
        facts.append(Fact(label=say('训练方法', 'Method'), value=_say(METHOD.get(recipe.method, recipe.method))))
        start = _say(START.get(recipe.start, recipe.start))
        if recipe.parent:
            parent = rec.by_sha.get(recipe.parent.id)
            start += f" · {rec.title(parent['name']) if parent else recipe.parent.name}"
        facts.append(Fact(label=say('起点', 'Start'), value=start))
        if recipe.teacher:
            t = recipe.teacher
            who = t.name or (rec.title(rec.by_sha[t.model.id]['name']) if t.model and t.model.id in rec.by_sha else t.model.name if t.model else '')
            searches = ' / '.join(f"{s.algorithm.upper() if s.algorithm == 'puct' else s.algorithm.capitalize()} {s.simulations}" for s in t.searches)
            facts.append(Fact(label=say('教师', 'Teacher'), value=who + (f' · {searches}' if searches else '')))
        if recipe.updates:
            facts.append(Fact(label=say('更新步数', 'Updates'), value=f'{recipe.updates:,}'))
    details = json.loads(m['details'] or '{}')
    if details.get('episode_count'):
        facts.append(Fact(label=say('训练局数', 'Training games'), value=f"{details['episode_count']:,}"))
    if detail and detail.run:
        facts.append(Fact(label=say('训练记录', 'Training record'), value=detail.run.name, link=f'/runs/{detail.run.id}'))
    run = next((r for r in rec.runs.values() if r['id'] == m['run_id']), None)
    agent = details.get('agent_id') or ''
    run = rec.runs.get(agent.removeprefix('dqn_')) or rec.runs.get(agent) or run
    searches = [(f"{_search(r)}", r.elo, None, None) for r in (card.results if card else []) if r.elo is not None]
    charts = [rec.ladder_chart([m]),
              rec.elo_chart(say('各种搜索设置下的 Elo', 'Elo with each search setting'), searches, None) if len(searches) > 1 else None,
              rec.curves([run]) if run else None]
    listing = games.listing(db, model=m['sha256'])
    came = next((_direction(d, rec) for d in roadmap.DIRECTIONS if d['target'] == m['name']), None)
    return ModelSheet(model=Link(id=m['sha256'], name=rec.title(m['name'])), summary=say('；'.join(parts) + '。', '; '.join(parts) + '.') if parts else '', came=came,
                      facts=facts, charts=[x for x in charts if x], games=listing.games[:6], total=listing.total)
