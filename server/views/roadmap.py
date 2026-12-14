"""The roadmap and the two templates behind it: one for every model, one for every direction of experiment."""
from __future__ import annotations

import json

from .. import networks, roadmap
from ..lang import say
from ..shapes import Bar, Chart, DirectionDetail, Fact, Line, Link, MapDirection, MapModel, ModelSheet, Roadmap, RunFact
from . import games
from .goals import wilson

RANDOM = 'random_legal'
FIXED = {'Random': 0, 'Greedy': 1, 'Minimax D1': 2, 'Minimax D2': 3, 'Minimax D3': 4}


def _rate(wins, games):
    return dict(value=wins / games, low=wilson(wins, games), high=1 - wilson(games - wins, games), wins=wins, games=games)


def _network(arch, layers):
    layers = json.loads(layers) if layers else []
    return ('MLP ' + '×'.join(map(str, layers))) if arch == 'mlp' else (f"CNN {'-'.join(map(str, layers))}" if arch == 'cnn' else arch)


def _count(n):
    return say(f'{n / 1e4:,.0f} 万', f'{n / 1e3:,.0f}k') if n < 1e6 else say(f'{n / 1e4:,.0f} 万', f'{n / 1e6:.2f}M')


class _Records:
    def __init__(self, db):
        self.db = db
        self.models = {r['name']: r for r in db.execute('SELECT * FROM models')}
        self.by_sha = {r['sha256']: r for r in self.models.values()}
        self.runs = {r['name']: r for r in db.execute('SELECT r.*, n.arch, n.layers, n.parameters FROM runs r LEFT JOIN run_networks n ON n.run_id = r.id')}
        self.elos = dict(db.execute("SELECT p.model, t.elo FROM ratings t JOIN players p ON p.id = t.player WHERE p.model IS NOT NULL AND p.search IS NULL AND p.settings = '{}'"))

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

    def family(self, m):
        net = networks.describe(m)
        return net['family'] if net else None

    def ladder(self, sha):
        """{opponent: result} of the model played directly against the fixed opponents."""
        return {r['name']: r for r in self.db.execute('''SELECT o.name, r.* FROM results r JOIN players p ON p.id = r.player JOIN players o ON o.id = r.opponent
            WHERE p.model = ? AND p.search IS NULL AND p.settings = '{}' AND o.kind != 'model' AND o.settings = '{}' AND r.scope = 'all' ''', (sha,)) if r['name'] in FIXED}

    def run_of(self, m):
        """The training that made a model, where it was recorded."""
        details = json.loads(m['details'] or '{}')
        agent = details.get('agent_id') or ''
        return self.runs.get(agent.removeprefix('dqn_')) or self.runs.get(agent) or next((r for r in self.runs.values() if r['id'] == m['run_id']), None)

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
        bars = []
        for m in models:
            for name, r in sorted(self.ladder(m['sha256']).items(), key=lambda x: FIXED[x[0]]):
                bars.append(Bar(label=name, group=m['name'] if len(models) > 1 else None, value=r['rate'], low=max(0, r['rate'] - (r['error'] or 0)), high=min(1, r['rate'] + (r['error'] or 0)),
                                wins=r['wins'], games=r['games'], detail=say(f"{r['wins']} 胜 {r['draws']} 和 {r['losses']} 负", f"{r['wins']} won, {r['draws']} drawn, {r['losses']} lost"),
                                link=Link(id=m['sha256'], name=m['name'])))
        if bars:
            return Chart(title=say('对固定对手的胜率', 'Win rate against the fixed opponents'), unit='rate', bars=bars, lines=[], reference=0.5,
                         source=say('来源：统一天梯对局，和棋计半胜', 'Source: the games of the unified ladder; a draw counts half'))

    def elo_chart(self, models):
        bars = [Bar(label=m['name'], value=self.elos[m['sha256']], link=Link(id=m['sha256'], name=m['name'])) for m in models if self.elos.get(m['sha256']) is not None]
        fixed = self.db.execute("SELECT p.name, t.elo FROM players p JOIN ratings t ON t.player = p.id WHERE p.kind IN ('random', 'greedy') AND p.settings = '{}'").fetchall()
        if bars:
            return Chart(title=say('统一天梯 Elo', 'Elo on the unified ladder'), unit='elo', bars=bars, lines=[], marks=[Bar(label=r['name'], value=r['elo']) for r in fixed],
                         source=say('来源：统一天梯，Minimax D1 = 1500', 'Source: the unified ladder, Minimax D1 = 1500'))


def _direction(d):
    return MapDirection(id=d['id'], source=d['source'], target=d['target'], title=say(*d['title']), verdict=d['verdict'], summary=say(*d['summary']))


def roadmap_view(db):
    rec = _Records(db)
    known = [m for m in roadmap.MODELS if m['name'] in rec.models]
    names = {m['name'] for m in known}
    replaced = {d['source'] for d in roadmap.DIRECTIONS if d['verdict'] == 'works' and d['target'] in names}
    return Roadmap(stages=[say(*s) for s in roadmap.STAGES],
                   models=[MapModel(sha256=rec.models[m['name']]['sha256'], name=m['name'], family=rec.family(rec.models[m['name']]), elo=rec.elos.get(rec.models[m['name']]['sha256']),
                                    stage=m['stage'], replaced=m['name'] in replaced) for m in known],
                   directions=[_direction(d) for d in roadmap.DIRECTIONS if (d['source'] is None or d['source'] in names) and (d['target'] is None or d['target'] in names)])


def direction_view(db, id):
    """One direction: the trainings it consists of, how they went and the model it started from against the one it led to."""
    d = next((d for d in roadmap.DIRECTIONS if d['id'] == id), None)
    if d is None:
        raise LookupError(f'unknown direction {id}')
    rec = _Records(db)
    runs = [rec.runs[n] for n in (rec.all_mlp() if d['runs'] == roadmap.ALL_MLP else d['runs']) if n in rec.runs]
    ends = [rec.models[n] for n in (d['source'], d['target']) if n in rec.models]
    charts = [rec.last_rates(runs), rec.curves(runs) if len(runs) <= 4 else None, rec.ladder_chart(ends) if d['target'] else None, rec.elo_chart(ends) if d['target'] else None]
    facts = [Fact(label=say('训练', 'Trainings'), value=str(len(runs)))] if runs else []
    nets = sorted({_network(r['arch'], r['layers']) for r in runs if r['arch']})
    if nets:
        facts.append(Fact(label=say('网络', 'Networks'), value=say('、', ', ').join(nets)))
    out = []
    for r in runs:
        c = rec.checks(r['id'])
        out.append(RunFact(run=Link(id=r['id'], name=r['name']), network=r['arch'] and _network(r['arch'], r['layers']), parameters=r['parameters'],
                           games=c[-1]['episode'] if c else None, wins=c[-1]['wins'] if c else None, checked=c[-1]['games'] if c else None))
    link = lambda n: Link(id=rec.models[n]['sha256'], name=n) if n in rec.models else None
    return DirectionDetail(direction=_direction(d), source=link(d['source']) if d['source'] else None, target=link(d['target']) if d['target'] else None,
                           facts=facts, charts=[c for c in charts if c], runs=out)


def model_view(db, sha):
    """One model: its strength, its games, its network and how it was trained."""
    rec = _Records(db)
    m = rec.models.get(sha) or rec.by_sha.get(sha) or next((x for s, x in rec.by_sha.items() if len(sha) >= 8 and s.startswith(sha)), None)
    if m is None:
        raise LookupError(f'unknown model {sha[:8]}')
    ladder, elo = rec.ladder(m['sha256']), rec.elos.get(m['sha256'])
    ranked = sorted((e for e in rec.elos.values() if e is not None), reverse=True)
    beaten = [n for n in sorted(ladder, key=FIXED.get) if ladder[n]['rate'] > 0.5]
    unbeaten = [n for n in sorted(ladder, key=FIXED.get) if ladder[n]['rate'] <= 0.5]
    parts = []
    if elo is not None:
        parts.append(say(f'Elo {elo:.0f}，模型中排第 {ranked.index(elo) + 1} / {len(ranked)}', f'Elo {elo:.0f}, number {ranked.index(elo) + 1} of {len(ranked)} models'))
    if ladder:
        if beaten:
            parts.append(say(f"胜过 {'、'.join(beaten)}" + (f"，胜不过 {unbeaten[0]}" if unbeaten else ''), f"beats {', '.join(beaten)}" + (f", not {unbeaten[0]}" if unbeaten else '')))
        else:
            parts.append(say(f'胜不过 {unbeaten[0]}', f'does not beat {unbeaten[0]}'))
    net, details = networks.describe(m), json.loads(m['details'] or '{}')
    c = {k.removeprefix('model_config.'): v for k, v in details.items() if k.startswith('model_config.')}
    times = {r['network']: r['ms'] for r in db.execute("SELECT * FROM timings WHERE search = ''")}
    facts = []
    if net:
        facts += [Fact(label=say('网络', 'Network'), value=net['title']), Fact(label=say('参数量', 'Parameters'), value=_count(net['parameters']))]
        if net['key'] in times:
            facts.append(Fact(label=say('每步耗时', 'Time per move'), value=f"{times[net['key']]:.2f} ms"))
    if c:
        facts += [Fact(label=say('输入', 'Input'), value=say(f"{c['observation_shape'][0]} 个 9×9 平面", f"{c['observation_shape'][0]} planes of 9×9") if c.get('observation_shape') else say(f"{c.get('obs_size', 292)} 维向量", f"a vector of {c.get('obs_size', 292)}")),
                  Fact(label=say('算法', 'Algorithm'), value='Double DQN' if c.get('algorithm') == 'double_dqn' else 'DQN'),
                  Fact(label=say('训练对手', 'Trained against'), value=say('随机策略', 'Random') if c.get('opponent', RANDOM) == RANDOM else c['opponent'])]
    if details.get('episode_count'):
        facts.append(Fact(label=say('训练局数', 'Training games'), value=f"{details['episode_count']:,}"))
    run = rec.run_of(m)
    if run:
        facts.append(Fact(label=say('训练记录', 'Training record'), value=run['name'], link=f"/runs/{run['id']}"))
    charts = [rec.ladder_chart([m]), rec.curves([run]) if run else None]
    listing = games.listing(db, model=m['sha256'])
    came = next((_direction(d) for d in roadmap.DIRECTIONS if d['target'] == m['name']), None)
    return ModelSheet(model=Link(id=m['sha256'], name=m['name']), summary=say('；'.join(parts) + '。', '; '.join(parts) + '.') if parts else '', came=came,
                      facts=facts, charts=[x for x in charts if x], games=listing.games[:6], total=listing.total)
