"""The roadmap with its evidence: every chart is computed from the records."""
from __future__ import annotations

import json

from .. import networks, roadmap
from ..lang import say
from ..shapes import Bar, Chart, Fact, Line, Link, RoadModel, Roadmap, RoadNode
from .goals import wilson

RANDOM = 'random_legal'


def _rate(wins, games):
    return dict(value=wins / games, low=wilson(wins, games), high=1 - wilson(games - wins, games), wins=wins, games=games)


def _layers(row):
    layers = json.loads(row['layers']) if row['layers'] else []
    return ('MLP ' + '×'.join(map(str, layers))) if row['arch'] == 'mlp' else ('CNN ' + '-'.join(map(str, layers)))


def _params(n):
    return say(f'{n / 1e4:.0f} 万参数', f'{n / 1e3:.0f}k parameters') if n < 1e6 else say(f'{n / 1e4:.0f} 万参数', f'{n / 1e6:.2f}M parameters')


class _Book:
    def __init__(self, db):
        self.db = db
        self.models = {r['name']: r for r in db.execute('SELECT * FROM models')}
        self.runs = {r['name']: r for r in db.execute('SELECT r.*, n.arch, n.layers, n.parameters FROM runs r LEFT JOIN run_networks n ON n.run_id = r.id')}

    def last(self, run):
        """The last check of a training against Random."""
        return self.db.execute('SELECT * FROM checks WHERE run_id = ? AND opponent = ? ORDER BY episode DESC LIMIT 1', (run, RANDOM)).fetchone()

    def all_mlp(self):
        """Every MLP training of at least 1,000 games; trainings that wrote the same checks (a repeat, or a model's copy of a
        training) count once."""
        seen, out = set(), []
        for r in sorted(self.runs.values(), key=lambda r: (r['id'] in {m['run_id'] for m in self.models.values()}, r['name'])):
            if r['arch'] != 'mlp':
                continue
            checks = tuple(tuple(c) for c in self.db.execute('SELECT episode, opponent, games, wins FROM checks WHERE run_id = ? ORDER BY episode, opponent', (r['id'],)))
            if not checks or checks[-1][0] < 1000 or checks in seen:
                continue
            seen.add(checks)
            out.append(r['name'])
        return out

    def runs_chart(self, title, names):
        bars = []
        for name in names:
            r, c = self.runs[name], self.last(self.runs[name]['id'])
            if c is None:
                continue
            bars.append(Bar(label=_layers(r), note=say(f"{c['episode']:,} 局训练", f"{c['episode']:,} training games"), **_rate(c['wins'], c['games']),
                            detail=say(f"{c['wins']} 胜 / {c['games']} 局", f"{c['wins']} won / {c['games']} games"), link=Link(id=r['id'], name=r['name'])))
        return Chart(title=title, unit='rate', bars=bars, lines=[], reference=0.5,
                     source=say(f'来源：{len(bars)} 次训练日志中的定期评测，对手为随机策略', f'Source: the periodic evaluations in {len(bars)} training logs, against Random'))

    def curves_chart(self, title, names):
        lines = []
        for name in names:
            r = self.runs[name]
            points = [[c['episode'], c['wins'] / c['games']] for c in self.db.execute('SELECT * FROM checks WHERE run_id = ? AND opponent = ? ORDER BY episode', (r['id'], RANDOM))]
            lines.append(Line(label=_layers(r), points=points, link=Link(id=r['id'], name=r['name'])))
        return Chart(title=title, unit='rate', bars=[], lines=lines, reference=0.5, axis=say('训练局数', 'training games'),
                     source=say('来源：训练日志中的定期评测', 'Source: the periodic evaluations in the training logs'))

    def ladder(self, sha):
        """{opponent: result} against the fixed opponents, without search."""
        return {r['name']: r for r in self.db.execute('''SELECT o.name, r.* FROM results r JOIN players p ON p.id = r.player JOIN players o ON o.id = r.opponent
            WHERE p.model = ? AND p.search IS NULL AND p.settings = '{}' AND o.kind != 'model' AND o.settings = '{}' AND r.scope = 'all' ''', (sha,))}

    def elo(self, sha):
        return self.db.execute("SELECT t.elo, t.error FROM ratings t JOIN players p ON p.id = t.player WHERE p.model = ? AND p.search IS NULL AND p.settings = '{}'", (sha,)).fetchone()

    def ladder_chart(self, title, names):
        bars = []
        for name in names:
            m = self.models[name]
            for opponent, r in sorted(self.ladder(m['sha256']).items(), key=lambda x: ORDER.get(x[0], 9)):
                if opponent in ORDER:
                    bars.append(Bar(label=opponent, group=name, value=r['rate'], low=max(0, r['rate'] - r['error']), high=min(1, r['rate'] + r['error']), wins=r['wins'], games=r['games'],
                                    detail=say(f"{r['wins']} 胜 {r['draws']} 和 {r['losses']} 负", f"{r['wins']} won, {r['draws']} drawn, {r['losses']} lost"), link=Link(id=m['sha256'], name=name)))
        return Chart(title=title, unit='rate', bars=bars, lines=[], reference=0.5, source=say('来源：统一天梯对局，和棋计半胜', 'Source: the games of the unified ladder; a draw counts half'))

    def elo_chart(self, title, names):
        bars = []
        for name in names:
            m, e = self.models[name], self.elo(self.models[name]['sha256'])
            if e:
                bars.append(Bar(label=name, value=e['elo'], low=e['elo'] - (e['error'] or 0), high=e['elo'] + (e['error'] or 0), link=Link(id=m['sha256'], name=name)))
        fixed = self.db.execute("SELECT p.name, t.elo FROM players p JOIN ratings t ON t.player = p.id WHERE p.kind IN ('random', 'greedy') AND p.settings = '{}'").fetchall()
        return Chart(title=title, unit='elo', bars=bars, lines=[], marks=[Bar(label=r['name'], value=r['elo']) for r in fixed],
                     source=say('来源：统一天梯，Minimax D1 = 1500', 'Source: the unified ladder, Minimax D1 = 1500'))

    def model(self, name, against):
        """One model: how strong, how fast, how big, how it was trained; each against the model it replaced."""
        m, other = self.models[name], against and self.models.get(against)
        both = [x for x in (m, other) if x]
        charts = [self.ladder_chart(say('对固定对手的胜率', 'Win rate against the fixed opponents'), [x['name'] for x in both])]
        times = {r['network']: r['ms'] for r in self.db.execute('SELECT * FROM timings WHERE search = ""')}
        speed = []
        for x in both:
            net = networks.describe(x)
            if net and net['key'] in times:
                speed.append(Bar(label=x['name'], value=times[net['key']], link=Link(id=x['sha256'], name=x['name'])))
        if speed:
            charts.append(Chart(title=say('每步耗时（毫秒）', 'Time per move (ms)'), unit='ms', bars=speed, lines=[], source=say('来源：Dev 单线程 CPU 测量', 'Source: measured on one CPU thread of Dev')))
        charts.append(Chart(title=say('参数量', 'Parameters'), unit='count', bars=[Bar(label=x['name'], value=x['parameters'], link=Link(id=x['sha256'], name=x['name'])) for x in both if x['parameters']], lines=[],
                            source=say('来源：模型文件', 'Source: the model files')))
        details = json.loads(m['details'] or '{}')
        run = self.runs.get((details.get('agent_id') or '').removeprefix('dqn_')) or self.runs.get(details.get('agent_id') or '')
        if run:
            charts.append(self.curves_chart(say('训练过程中对随机策略的胜率', 'Win rate against Random during training'), [run['name']]))
        c = {k.removeprefix('model_config.'): v for k, v in details.items() if k.startswith('model_config.')}
        facts = [Fact(label=say('网络', 'Network'), value=(f"CNN {'-'.join(map(str, c['cnn_channels']))}" if c.get('cnn_channels') else f"MLP {c.get('hidden_size', 256)}×2")),
                 Fact(label=say('输入', 'Input'), value=say(f"{c['observation_shape'][0]} 个 9×9 棋盘平面", f"{c['observation_shape'][0]} board planes of 9×9") if c.get('observation_shape') else say(f"{c.get('obs_size', 292)} 维向量", f"a vector of {c.get('obs_size', 292)}")),
                 Fact(label=say('算法', 'Algorithm'), value='Double DQN' if c.get('algorithm') == 'double_dqn' else 'DQN'),
                 Fact(label=say('训练对手', 'Trained against'), value=say('随机策略', 'Random') if c.get('opponent', 'random_legal') == 'random_legal' else c['opponent']),
                 Fact(label=say('训练局数', 'Training games'), value=f"{details.get('episode_count', 0):,}"),
                 Fact(label=say('更新步数', 'Updates'), value=f"{details.get('training_step', 0):,}")]
        return RoadModel(model=Link(id=m['sha256'], name=name), against=Link(id=other['sha256'], name=other['name']) if other else None, charts=charts, facts=facts)


ORDER = {'Random': 0, 'Greedy': 1, 'Minimax D1': 2, 'Minimax D2': 3, 'Minimax D3': 4}


def roadmap_view(db):
    book, out = _Book(db), []
    for n in roadmap.NODES:
        charts = []
        for kind, title, title_en, what in n['evidence']:
            title = say(title, title_en)
            names = book.all_mlp() if what == roadmap.MLP else what
            charts.append({'runs': book.runs_chart, 'curves': book.curves_chart, 'ladder': book.ladder_chart, 'elo': book.elo_chart}[kind](title, names))
        out.append(RoadNode(id=n['id'], parent=n['parent'], title=say(*n['title']), verdict=n['verdict'], conclusion=say(*n['conclusion']), charts=charts,
                            models=[book.model(name, against) for name, against in n['models'] if name in book.models]))
    return Roadmap(nodes=out)
