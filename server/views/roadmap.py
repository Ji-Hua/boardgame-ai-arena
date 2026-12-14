"""The roadmap and the two templates behind it: one for every model, one for every direction of experiment."""
from __future__ import annotations

import json
import copy
import os

from .. import networks, roadmap
from ..lang import english, say
from ..shapes import Bar, Chart, Entry, Choice, Fact, Line, Link, Level, MapDirection, MapModel, Roadmap, Section, Sheet, Stage, Table
from . import games, goals, models, origins, tree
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
    # requests run side by side: each gets its own copy, bound to its own connection
    mine = copy.copy(found[1])
    mine.db = db
    return mine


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
        self.ratings = {r['player']: r for r in db.execute('SELECT * FROM ratings')}
        self.measured = goals.measured(db)
        self.times = {(r['network'], r['search'], r['simulations']): r['ms'] for r in db.execute('SELECT * FROM timings')}
        self.questions = {r['id']: r for r in db.execute('SELECT * FROM experiments')}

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


VERDICT = {'improved': ('显著提升', 'clearly better'), 'degraded': ('显著退化', 'clearly worse'), 'equivalent': ('基本等效', 'equivalent'),
           'unclear': ('证据不足', 'not enough evidence'), 'untested': ('未评测', 'not tested'), 'better': ('显著提升', 'clearly better'), 'worse': ('显著退化', 'clearly worse')}
DECISION = {'adopted': ('采用', 'adopted'), 'stopped': ('停止', 'stopped'), 'open': ('未定', 'open')}
FATE = {'kept': ('保留', 'kept'), 'dropped': ('放弃', 'dropped'), 'open': ('待定', 'open'), 'untested': ('未评测', 'untested')}
WAY = {'works': ('✓ 走通', '✓ worked'), 'dead': ('✕ 不通', '✕ did not work'), 'open': ('… 未定', '… open')}
PURPOSE = {'daily': ('开发开局集', 'development openings'), 'acceptance': ('验收开局集', 'acceptance openings'), 'retired': ('历史开局集', 'retired openings')}
METRIC = {'top1': ('Top-1 一致率', 'top-1 agreement'), 'reflected': ('Top-1 一致率（镜像集成）', 'top-1 agreement (mirrored)'), 'top5': ('Top-5 命中率', 'top-5 accuracy'),
          'walls': ('Top-1 一致率（放墙）', 'top-1 agreement (walls)'), 'optimal': ('等价最优动作率', 'equally optimal moves'), 'kl': ('KL 散度', 'KL divergence'),
          'mse': ('价值 MSE', 'value MSE'), 'sign': ('胜负预测准确率', 'outcome prediction accuracy'), 'greedy': ('对 Greedy 胜率', 'win rate vs Greedy')}
SHARE = {'top1', 'reflected', 'top5', 'walls', 'optimal', 'sign', 'greedy'}
WHAT = {'network': ('网络', 'network'), 'planes': ('输入平面', 'input planes'), 'value': ('价值头', 'value head'), 'data': ('数据集', 'data sets'), 'method': ('训练范式', 'training method'),
        'start': ('初始化方式', 'initialization'), 'parent': ('初始权重', 'initial weights'), 'teacher': ('教师', 'teacher'), 'trains': ('训练模块', 'trained part'),
        'targets': ('监督目标', 'supervised targets'), 'loss': ('损失函数', 'loss function'), 'optimizer': ('优化器', 'optimizer'), 'lr': ('学习率', 'learning rate'),
        'schedule': ('学习率调度', 'learning-rate schedule'), 'batch': ('批大小', 'batch size'), 'epochs': ('训练轮数', 'epochs'), 'updates': ('更新步数', 'updates'),
        'weight_decay': ('权重衰减', 'weight decay'), 'value_weight': ('价值损失权重', 'value loss weight'), 'discount': ('折扣因子', 'discount factor'), 'reward': ('奖励函数', 'reward function'),
        'reflections': ('数据增强', 'data augmentation'), 'average': ('权重 EMA', 'weight EMA'), 'focus': ('采样策略', 'sampling strategy'), 'kept': ('模型选择', 'model selection'), 'seed': ('随机种子', 'random seed')}
MINOR = {'updates', 'kept', 'seed'}  # these follow from the other changes, or are luck


def _told(c):
    name = say(*WHAT[c.what]) if c.what in WHAT else c.what
    if c.what == 'data':
        return name + (f' +{c.after}' if c.after else '') + (f' −{c.before}' if c.before else '')
    return name + (f" {c.before or say('无', 'none')} → {c.after or say('无', 'none')}" if c.before or c.after else '')


def _changes(found, common=()):
    """The changes that matter and that not every try shares, as one line."""
    if found is None:
        return say('配置未记录', 'not recorded')
    return say('；', '; ').join(t for t in (_told(c) for c in found if c.what not in MINOR) if t not in common) or (say('仅共同改动', 'only the shared changes') if common else say('配置一致', 'the same'))


TONE = {'improved': 'good', 'better': 'good', 'degraded': 'bad', 'worse': 'bad'}


def _best_search(card):
    found = [r for r in card.results if r.search and r.elo is not None]
    return max(found, key=lambda r: r.elo) if found else None


def _direct(card):
    return next((r.elo for r in card.results if r.search is None and r.elo is not None), None)


def _pct(v):
    return f'{v * 100:.0f}%'


def _rate_text(rate):
    return f'{_pct(rate.rate)}' + (f' ±{rate.error * 100:.0f}' if rate.error else '')


def _how(search, simulations, settings=None):
    if not search:
        text = say('无搜索', 'no search')
    else:
        text = f"{'PUCT' if search == 'puct' else search.capitalize()} {simulations}"
    return text + (say(' · 其他设置', ' · other settings') if settings else '')


def _hours(seconds):
    return say(f'{seconds / 3600:.1f} 小时', f'{seconds / 3600:.1f} h') if seconds >= 3600 else say(f'{seconds / 60:.0f} 分钟', f'{seconds / 60:.0f} min')


def _days(a, b):
    days = (b - a) / 86400
    return say(f'{days:.0f} 天', f'{days:.0f} days') if days >= 1.5 else _hours(b - a)


def _direction(d, rec):
    first = rec.branches.get(d['branches'][0]) if d['branches'] else None
    summary = say(*d['summary']) if d['summary'] else (first.conclusion if first and first.conclusion else '')
    return MapDirection(id=d['id'], source=d['source'], target=d['target'], title=say(*d['title']), verdict=d['verdict'], summary=summary)


def _known(rec):
    names = {m['name'] for m in roadmap.MODELS if m['name'] in rec.models}
    return names, [d for d in roadmap.DIRECTIONS if (d['source'] is None or d['source'] in names) and (d['target'] is None or d['target'] in names)]


def _choose_model(rec, name):
    return Entry(text=rec.title(name), choose=Choice(model=name)) if name else Entry(text='✕')


def _next(rec, name):
    """The directions taken from a model, as a table."""
    names, directions = _known(rec)
    rows = [[Entry(text=say(*d['title']), choose=Choice(direction=d['id'])), Entry(text=say(*WAY[d['verdict']]), tone='good' if d['verdict'] == 'works' else 'bad' if d['verdict'] == 'dead' else 'soft'),
             _choose_model(rec, d['target']) if d['target'] else Entry(text='—', tone='soft')] for d in directions if d['source'] == name]
    return Table(columns=[say('方向', 'Direction'), say('结果', 'Outcome'), say('得到', 'Led to')], numeric=[False, False, False], rows=rows) if rows else None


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
    stages = []
    for i, name in enumerate(roadmap.STAGES):
        when = [rec.models[m['name']]['trained'] for m in roadmap.MODELS if m['stage'] == i and m['name'] in names and rec.models[m['name']]['trained']]
        stages.append(Stage(name=say(*name), start=min(when) if when else None, end=max(when) if when else None))
    levels = [Level(name=r['name'], elo=r['elo']) for r in rec.db.execute('''SELECT p.name, t.elo FROM ratings t JOIN players p ON p.id = t.player
        WHERE p.kind != 'model' AND p.settings = '{}' ORDER BY t.elo''') if r['name'] in FIXED]
    return Roadmap(stages=stages, levels=levels, models=out, directions=[_direction(d, rec) for d in directions])


def direction_view(db, id):
    """One direction: when and why it was tried, what was tried, how each try did against the start, and what it cost."""
    d = next((d for d in roadmap.DIRECTIONS if d['id'] == id), None)
    if d is None:
        raise LookupError(f'unknown direction {id}')
    rec = _records(db)
    branches = [rec.branches[b] for b in d['branches'] if b in rec.branches]
    cards = [rec.cards[c] for c in dict.fromkeys(c for b in branches for c in b.cards)]
    runs = [rec.runs[n] for n in (rec.all_mlp() if d['runs'] == roadmap.ALL_MLP else d['runs']) if n in rec.runs]
    source = rec.models.get(d['source']) if d['source'] else None
    target = rec.models.get(d['target']) if d['target'] else None
    start = rec.card_of.get(source['sha256']) if source else None
    sections = []

    # when, from where, and what was decided
    times = [c.when for c in cards if c.when] + [r['created'] or r['started'] for r in runs if r['created'] or r['started']]
    facts = [Fact(label=say('起点', 'Start'), value=rec.title(d['source']) if d['source'] else say('从零开始', 'from scratch'), choose=Choice(model=d['source']) if d['source'] else None),
             Fact(label=say('得到', 'Led to'), value=rec.title(d['target']) if d['target'] else '✕', choose=Choice(model=d['target']) if d['target'] else None)]
    if times:
        facts += [Fact(label=say('开始', 'Began'), value='', when=min(times)), Fact(label=say('结束', 'Ended'), value='', when=max(times)),
                  Fact(label=say('历时', 'Took'), value=_days(min(times), max(times)))]
    relations = {c.relation for c in cards}
    if source and cards:
        facts.append(Fact(label=say('与起点的关系', 'Relation to the start'), value=say('、', ', ').join(
            say(*{'weights': ('继承其权重', 'its weights'), 'teacher': ('以其为教师', 'taught by it'), None: ('重新训练', 'trained anew')}[r]) for r in sorted(relations, key=str))))
    for b in branches:
        facts.append(Fact(label=say('判定', 'Verdict') + (f' · {b.title}' if len(branches) > 1 else ''),
                          value=say(*VERDICT[b.verdict]) + say(*(('（来自报告）', ' (from a report)') if b.stated else ('（由对局判定）', ' (from the games)')))))
        facts.append(Fact(label=say('决定', 'Decision') + (f' · {b.title}' if len(branches) > 1 else ''),
                          value=say(*DECISION[b.decision]) + say(*(('（人工）', ' (by a person)') if b.decided else ('（由之后的训练推断）', ' (from what was trained next)')))))
    experiments = list(dict.fromkeys(e.id for b in branches for e in b.experiments))
    links = [Fact(label=say('实验', 'Experiment'), value=rec.questions[e]['title'] if e in rec.questions else e, link=f'/experiments/{e}') for e in experiments]
    sections.append(Section(title=say('概况', 'Overview'), facts=facts, links=links))

    # the question, as it was written down
    questions = [say(q['question'], q['question_en'] or q['question']) for e in experiments if (q := rec.questions.get(e)) and q['question']]
    questions += [r['question'] for r in runs if r['question']]
    if questions:
        sections.append(Section(title=say('当时的问题', 'The question asked'), note='\n'.join(dict.fromkeys(questions))))

    # strength against the start
    direct = [(c.title, _direct(c), None, Link(id=c.model.sha256, name=c.model.name)) for c in cards if c.model and _direct(c) is not None]
    searched = [(c.title, s.elo, _search(s), Link(id=c.model.sha256, name=c.model.name)) for c in cards if c.model for s in [_best_search(c)] if s]
    charts = [rec.elo_chart(say('无搜索的 Elo', 'Elo without search'), direct, _direct(start) if start else None) if direct else None,
              rec.elo_chart(say('最好的搜索设置下的 Elo', 'Elo with the best search setting'), searched, (_best_search(start).elo if start and _best_search(start) else None)) if searched else None,
              rec.ladder_chart([source, target]) if source and target else None]
    if any(charts):
        sections.append(Section(title=say('强度', 'Strength'), charts=[c for c in charts if c]))

    # the evidence the verdict rests on
    rows = []
    for b in branches:
        for e in b.evidence:
            rows.append([Entry(text=rec.cards[e.card].title if e.card in rec.cards else e.card), Entry(text=rec.cards[e.against].title if e.against in rec.cards else e.against),
                         Entry(text=f'Minimax {e.opponent}'), Entry(text=_how(e.search, e.simulations)),
                         Entry(text=f'{e.difference * 100:+.1f} ±{e.error * 100:.1f}'), Entry(text=say(*VERDICT[e.verdict]), tone=TONE.get(e.verdict))])
    if rows:
        sections.append(Section(title=say('判定依据：与对照的胜率差（百分点）', 'The evidence: win-rate difference from the control (points)'),
                                table=Table(columns=[say('尝试', 'Try'), say('对照', 'Control'), say('对手', 'Opponent'), say('设置', 'Setting'), say('差值', 'Difference'), say('判定', 'Verdict')],
                                            numeric=[False, False, False, False, True, False], rows=rows)))

    # every try
    changes = {e.card: e.changes for b in branches for e in b.evidence}
    told = [{_told(c) for c in x if c.what not in MINOR} for x in changes.values() if x is not None]
    common = set.intersection(*told) if len(told) > 1 else set()
    rows = []
    for c in cards:
        direct_ms = next((r.ms for r in c.results if r.search is None and r.ms), None)
        best = _best_search(c)
        rows.append([Entry(text=c.title, link=f'/models/{c.model.sha256[:16]}' if c.model else f'/runs/{c.run.id}' if c.run else None),
                     Entry(text='', when=c.when) if c.when else Entry(text='—', tone='soft'),
                     Entry(text=say(*FATE[c.fate]), tone='good' if c.fate == 'kept' else 'soft' if c.fate == 'dropped' else None),
                     Entry(text=f'{_direct(c):.0f}' if _direct(c) is not None else '—'), Entry(text=f'{best.elo:.0f}' if best else '—'),
                     Entry(text=f'{direct_ms:.2f}' if direct_ms else '—'),
                     Entry(text=_changes(changes[c.id], common) if c.id in changes else '—', tone=None if changes.get(c.id) else 'soft')])
    if rows:
        sections.append(Section(title=say('尝试', 'Tries'), note=say('每个尝试相对对照都有的改动：', 'Changes every try made from its control: ') + say('；', '; ').join(sorted(common)) if common else None, table=Table(columns=[say('尝试', 'Try'), say('训练于', 'Trained'), say('结果', 'Fate'), 'Elo', say('搜索 Elo', 'Search Elo'),
                                                                               say('毫秒/步', 'ms/move'), say('与对照的差异', 'What differs from the control')],
                                                                      numeric=[False, False, False, True, True, True, False], rows=rows)))

    # luck of the seed
    shas = {c.model.sha256 for c in cards if c.model}
    rows = [[Entry(text=g.network), Entry(text=rec.title(m.model.name) if m.model.name in rec.models else m.model.name, link=f'/models/{m.model.id[:16]}'), Entry(text=str(m.seed)), Entry(text=_rate_text(m.rate))]
            for g in rec.tree.seeds if any(m.model.id in shas for m in g.models) for m in g.models]
    if rows:
        sections.append(Section(title=say('随机种子的影响：无搜索对 Minimax D2 的胜率', 'Luck of the seed: win rate against Minimax D2 without search'),
                                table=Table(columns=[say('网络', 'Network'), say('模型', 'Model'), say('种子', 'Seed'), say('胜率', 'Win rate')], numeric=[False, False, True, True], rows=rows)))

    # trainings measured while they ran
    charts = [rec.last_rates(runs), rec.curves(runs) if 1 < len(runs) <= 4 else None]
    run_rows = []
    for r in runs:
        c = rec.checks(r['id'])
        run_rows.append([Entry(text=r['name'], link=f"/runs/{r['id']}"), Entry(text=_network(r['arch'], r['layers']) if r['arch'] else '—'),
                         Entry(text=f"{c[-1]['episode']:,}" if c else '—'), Entry(text=_pct(c[-1]['wins'] / c[-1]['games']) if c else '—')])
    if any(charts) or run_rows:
        sections.append(Section(title=say('训练中的评测', 'Measured while training'), charts=[c for c in charts if c],
                                table=Table(columns=[say('训练', 'Training'), say('网络', 'Network'), say('局数', 'Games'), say('对随机', 'vs Random')], numeric=[False, False, True, True], rows=run_rows) if run_rows else None))

    # what it cost
    run_ids = [rec.by_sha[c.model.sha256]['run_id'] for c in cards if c.model and c.model.sha256 in rec.by_sha and rec.by_sha[c.model.sha256]['run_id']]
    trained = origins.trainings(db, run_ids) if run_ids else {}
    seconds = sum(t.cost.seconds or 0 for t in trained.values())
    gpu = sum(t.cost.gpu_seconds or 0 for t in trained.values())
    data = {x.id: x for t in trained.values() for x in t.data}
    facts = [Fact(label=say('训练次数', 'Trainings'), value=str(len(set(run_ids)) + len(runs)))]
    if seconds:
        facts.append(Fact(label=say('训练用时合计', 'Training time in all'), value=_hours(seconds)))
    if gpu:
        facts.append(Fact(label=say('GPU 用时合计', 'GPU time in all'), value=_hours(gpu)))
    if data:
        positions = sum(x.positions or 0 for x in data.values())
        facts.append(Fact(label=say('数据集', 'Datasets'), value=str(len(data)) + (say(f'，共 {positions:,} 个局面', f', {positions:,} positions') if positions else '')))
    sections.append(Section(title=say('代价', 'Cost'), facts=facts))

    after = _next(rec, d['target']) if d['target'] else None
    if after:
        sections.append(Section(title=say('之后', 'Next'), table=after))
    out = _direction(d, rec)
    return Sheet(kind='direction', title=out.title, verdict=out.verdict, summary=out.summary, sections=sections)


def model_view(db, sha):
    """One model: when and how it was made, how strong and fast it is, what came after it, and its games."""
    rec = _records(db)
    m = rec.models.get(sha) or rec.by_sha.get(sha) or next((x for s, x in rec.by_sha.items() if len(sha) >= 8 and s.startswith(sha)), None)
    if m is None:
        raise LookupError(f'unknown model {sha[:8]}')
    sha, name = m['sha256'], m['name']
    detail = models.detail(db, sha)
    card = rec.card_of.get(sha)
    ladder, elo = rec.ladder(sha), rec.elos.get(sha)
    ranked = sorted((e for e in rec.elos.values() if e is not None), reverse=True)
    beaten = [n for n in sorted(ladder, key=FIXED.get) if ladder[n]['rate'] > 0.5]
    unbeaten = [n for n in sorted(ladder, key=FIXED.get) if ladder[n]['rate'] <= 0.5]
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
    sections = []
    players = [r['id'] for r in db.execute('SELECT id FROM players WHERE model = ?', (sha,))]
    marks = ','.join('?' * len(players))
    span = db.execute(f'SELECT min(e.finished), max(e.finished) FROM evaluations e WHERE e.id IN (SELECT DISTINCT evaluation_id FROM games WHERE p1 IN ({marks}) OR p2 IN ({marks}))',
                      players * 2).fetchone() if players else (None, None)

    # what it is, and when
    names, directions = _known(rec)
    came = next((d for d in directions if d['target'] == name), None)
    stage = next((say(*roadmap.STAGES[x['stage']]) for x in roadmap.MODELS if x['name'] == name), None)
    replaced = next((d for d in directions if d['source'] == name and d['verdict'] == 'works' and d['target']), None)
    facts = []
    if stage:
        facts.append(Fact(label=say('阶段', 'Stage'), value=stage))
    if came:
        facts.append(Fact(label=say('来自方向', 'From the direction'), value=say(*came['title']), choose=Choice(direction=came['id'])))
    if replaced:
        facts.append(Fact(label=say('后来', 'Later'), value=say(f"被 {rec.title(replaced['target'])} 取代", f"replaced by {rec.title(replaced['target'])}"), choose=Choice(model=replaced['target'])))
    elif elo is not None and ranked and elo == ranked[0]:
        facts.append(Fact(label=say('后来', 'Later'), value=say('当前无搜索最强', 'the strongest without search so far')))
    if m['trained']:
        facts.append(Fact(label=say('训练完成', 'Trained'), value='', when=m['trained']))
    if span and span[0]:
        facts += [Fact(label=say('首次评测', 'First measured'), value='', when=span[0]), Fact(label=say('最近评测', 'Last measured'), value='', when=span[1])]
    facts.append(Fact(label=say('文件', 'File'), value=name + (say(f"（另名 {'、'.join(n for n in detail.names if n != name)}）", f" (also {', '.join(n for n in detail.names if n != name)})") if detail and len(detail.names) > 1 else '')))
    links = []
    if m['experiment_id']:
        links.append(Fact(label=say('实验', 'Experiment'), value=rec.questions[m['experiment_id']]['title'] if m['experiment_id'] in rec.questions else m['experiment_id'], link=f"/experiments/{m['experiment_id']}"))
    if detail and detail.run:
        links.append(Fact(label=say('训练记录', 'Training record'), value=detail.run.name, link=f'/runs/{detail.run.id}'))
    links.append(Fact(label=say('模型页面', 'Model page'), value=say('完整页面', 'the full page'), link=f'/models/{sha[:16]}'))
    sections.append(Section(title=say('概况', 'Overview'), facts=facts, links=links))

    # strength and speed, for every way it was played
    net = networks.describe(m)
    rows = []
    for s in (detail.strengths if detail else []):
        rating = rec.ratings.get(s.player)
        ms = rec.times.get((net['key'], s.search or '', s.simulations or 0)) if net else None
        rows.append([Entry(text=_how(s.search, s.simulations, s.settings)), Entry(text=f"{rating['elo']:.0f}" + (f" ±{rating['error']:.0f}" if rating['error'] else '') if rating and rating['elo'] is not None else '—'),
                     Entry(text=_rate_text(s.d2) if s.d2 else '—'), Entry(text=_rate_text(s.d3) if s.d3 else '—'), Entry(text=f'{ms:.2f}' if ms else '—')])
    if rows:
        sections.append(Section(title=say('各种走法的强度与速度', 'Strength and speed of each way of playing'),
                                table=Table(columns=[say('走法', 'Playing'), 'Elo', say('对 D2', 'vs D2'), say('对 D3', 'vs D3'), say('毫秒/步', 'ms/move')], numeric=[False, True, True, True, True], rows=rows)))
    charts = [rec.ladder_chart([m])]
    sections.append(Section(title=say('对固定对手', 'Against the fixed opponents'), charts=[c for c in charts if c])) if any(charts) else None

    # the goals and the books of openings
    rows = []
    for goal, hits in rec.measured:
        mine = [h for ok, h in hits if h.model.id == sha]
        if mine:
            h = max(mine, key=lambda h: h.rate)
            ok = next(ok for ok, x in hits if x is h)
            rows.append([Entry(text=say(goal[5], goal[7])), Entry(text=_how(h.search, h.simulations)), Entry(text=_pct(h.rate)), Entry(text=_pct(h.low)), Entry(text=f'{h.games}'),
                         Entry(text=f'{h.ms:.1f}' if h.ms else '—'), Entry(text=say('达成', 'reached') if ok else say('未达成', 'not reached'), tone='good' if ok else 'soft')])
    if rows:
        sections.append(Section(title=say('目标（gate-v4 验收开局集）', 'Goals (gate-v4 acceptance openings)'),
                                table=Table(columns=[say('目标', 'Goal'), say('走法', 'Playing'), say('胜率', 'Win rate'), say('95% 下界', '95% low'), say('局数', 'Games'), say('毫秒/步', 'ms/move'), ''],
                                            numeric=[False, False, True, True, True, True, False], rows=rows)))
    rows = [[Entry(text=_how(s.search, s.simulations, s.settings)), Entry(text=f'Minimax {x.opponent}'), Entry(text=say(*PURPOSE[x.purpose])), Entry(text=_rate_text(x.value)), Entry(text=f'{x.value.games:,}')]
            for s in (detail.strengths if detail else []) for x in s.sets]
    if rows:
        sections.append(Section(title=say('各开局集上的胜率', 'Win rate on each book of openings'),
                                table=Table(columns=[say('走法', 'Playing'), say('对手', 'Opponent'), say('开局集', 'Openings'), say('胜率', 'Win rate'), say('局数', 'Games')], numeric=[False, False, False, True, True], rows=rows)))

    # how it was trained
    training = detail.training if detail else None
    facts = []
    if training:
        r = training.recipe
        facts.append(Fact(label=say('方法', 'Method'), value=_say(METHOD.get(r.method, r.method))))
        start = _say(START.get(r.start, r.start))
        choose = None
        if r.parent:
            parent = rec.by_sha.get(r.parent.id)
            start += f" · {rec.title(parent['name']) if parent else r.parent.name}"
            choose = Choice(model=parent['name']) if parent and parent['name'] in names else None
        facts.append(Fact(label=say('起点', 'Start'), value=start, choose=choose))
        if r.teacher:
            t = r.teacher
            who = t.name or (rec.title(rec.by_sha[t.model.id]['name']) if t.model and t.model.id in rec.by_sha else t.model.name if t.model else '')
            searches = ' / '.join(_how(s.algorithm, s.simulations) for s in t.searches)
            facts.append(Fact(label=say('教师', 'Teacher'), value=who + (f' · {searches}' if searches else '')))
        for label, value in ((say('训练的部分', 'Trains'), {'policy': say('策略头', 'policy'), 'value': say('价值头', 'value'), 'both': say('策略与价值', 'policy and value'), 'q': say('动作价值 Q', 'action values Q')}.get(r.trains)),
                             (say('目标', 'Targets'), ', '.join(r.targets)), (say('损失', 'Loss'), r.loss), (say('优化器', 'Optimizer'), r.optimizer),
                             (say('学习率', 'Learning rate'), ' → '.join(f'{x:g}' for x in r.lr)), (say('学习率调度', 'Schedule'), r.schedule), (say('批大小', 'Batch'), r.batch and f'{r.batch:,}'),
                             (say('轮数', 'Epochs'), r.epochs), (say('更新步数', 'Updates'), r.updates and f'{r.updates:,}'), (say('奖励', 'Reward'), r.reward),
                             (say('折扣', 'Discount'), r.discount), (say('价值损失权重', 'Value weight'), r.value_weight), (say('权重衰减', 'Weight decay'), r.weight_decay),
                             (say('随机种子', 'Seed'), r.seed)):
            if value not in (None, '', []):
                facts.append(Fact(label=label, value=str(value)))
        c = training.cost
        if c.seconds:
            facts.append(Fact(label=say('训练用时', 'Training time'), value=_hours(c.seconds)))
        if c.gpu_seconds:
            facts.append(Fact(label=say('GPU 用时', 'GPU time'), value=_hours(c.gpu_seconds)))
    details = json.loads(m['details'] or '{}')
    if details.get('episode_count'):
        facts.append(Fact(label=say('训练局数', 'Training games'), value=f"{details['episode_count']:,}"))
    agent = details.get('agent_id') or ''
    run = rec.runs.get(agent.removeprefix('dqn_')) or rec.runs.get(agent) or next((r for r in rec.runs.values() if r['id'] == m['run_id']), None)
    curve = rec.curves([run]) if run else None
    rows = [[Entry(text=x.name, link=f'/runs/{x.run.id}' if x.run else None), Entry(text=f'{x.games:,}' if x.games else '—'), Entry(text=f'{x.positions:,}' if x.positions else '—'),
             Entry(text=f'{x.weight:g}'), Entry(text='', when=x.created) if x.created else Entry(text='—', tone='soft')] for x in (training.data if training else [])]
    if facts or curve or rows:
        sections.append(Section(title=say('如何训练', 'How it was trained'), facts=facts, charts=[curve] if curve else [],
                                table=Table(columns=[say('数据集', 'Dataset'), say('局数', 'Games'), say('局面数', 'Positions'), say('权重', 'Weight'), say('生成于', 'Made')],
                                            numeric=[False, True, True, True, False], rows=rows) if rows else None))

    # measured on held-out positions
    rows = [[Entry(text=say(*METRIC[x.metric]) if x.metric in METRIC else x.metric), Entry(text=x.dataset),
             Entry(text=_pct(x.value) if x.metric in SHARE else f'{x.value:.4g}'), Entry(text=(_pct(x.before) if x.metric in SHARE else f'{x.before:.4g}') if x.before is not None else '—')]
            for x in (detail.tests if detail else [])]
    if rows:
        sections.append(Section(title=say('验证集指标', 'Held-out measures'), table=Table(columns=[say('指标', 'Measure'), say('数据', 'Data'), say('本模型', 'This model'), say('起点', 'Start')],
                                                                                          numeric=[False, False, True, True], rows=rows)))

    # the network
    times = [(s, sims, ms) for (key, s, sims), ms in rec.times.items() if net and key == net['key']]
    if net:
        facts = [Fact(label=say('结构', 'Architecture'), value=net['title']), Fact(label=say('参数量', 'Parameters'), value=f"{net['parameters']:,}")]
        if net.get('planes'):
            facts.append(Fact(label=say('输入', 'Input'), value=say(f"{net['planes']} 个 9×9 平面", f"{net['planes']} planes of 9×9")))
        elif net.get('inputs'):
            facts.append(Fact(label=say('输入', 'Input'), value=say(f"{net['inputs']} 维向量", f"a vector of {net['inputs']}")))
        for s, sims, ms in sorted(times, key=lambda x: (bool(x[0]), x[1])):
            facts.append(Fact(label=say('每步耗时 · ', 'Time per move · ') + _how(s, sims), value=f'{ms:.2f} ms'))
        rows = [[Entry(text=layer[0]), Entry(text=layer[1]), Entry(text=f'{layer[-1]:,}')] for layer in net['layers']]
        sections.append(Section(title=say('网络', 'Network'), facts=facts,
                                table=Table(columns=[say('层', 'Layer'), say('形状', 'Shape'), say('参数', 'Parameters')], numeric=[False, False, True], rows=rows)))

    # what came after it
    after = _next(rec, name)
    if after:
        sections.append(Section(title=say('之后', 'Next'), table=after))

    # its games
    direct = next((r['id'] for r in db.execute("SELECT id FROM players WHERE model = ? AND search IS NULL AND settings = '{}'", (sha,))), None)
    rows = []
    if direct:
        for r in db.execute('''SELECT o.name, sum(g.winner = CASE WHEN g.p1 = :p THEN 1 ELSE 2 END) w, sum(g.winner = 0) d, sum(g.winner = CASE WHEN g.p1 = :p THEN 2 ELSE 1 END) l, count(*) n
                               FROM games g JOIN players o ON o.id = CASE WHEN g.p1 = :p THEN g.p2 ELSE g.p1 END WHERE (g.p1 = :p OR g.p2 = :p) AND g.repeat_of IS NULL
                               GROUP BY o.id ORDER BY n DESC LIMIT 12''', {'p': direct}):
            rows.append([Entry(text=r['name']), Entry(text=str(r['w']), tone='good'), Entry(text=str(r['d']), tone='soft'), Entry(text=str(r['l']), tone='bad'), Entry(text=f"{r['n']:,}")])
    listing = games.listing(db, model=sha)
    recent = [[Entry(text=say(*{'win': ('胜', 'W'), 'draw': ('和', 'D'), 'loss': ('负', 'L')}[g.outcome]) if g.outcome else '—', tone={'win': 'good', 'loss': 'bad', 'draw': 'soft'}.get(g.outcome), link=f'/games/{g.id}'),
               Entry(text=next((p.name for p in g.players if p.model != sha), g.players[1].name), link=f'/games/{g.id}'), Entry(text=g.evaluation.name if g.evaluation else '—', tone='soft'),
               Entry(text=str(g.plies)), Entry(text=say(f'第 {g.worst} 步', f'ply {g.worst}') if g.worst else ('—' if not g.reviewed else say('无', 'none')), tone='soft' if not g.worst else None)]
              for g in listing.games[:8]]
    if rows:
        sections.append(Section(title=say('无搜索时的对局：按对手', 'Games without search, by opponent'),
                                table=Table(columns=[say('对手', 'Opponent'), say('胜', 'W'), say('和', 'D'), say('负', 'L'), say('局数', 'Games')], numeric=[False, True, True, True, True], rows=rows)))
    if recent:
        sections.append(Section(title=say(f'最近的对局（共 {listing.total:,} 局）', f'Latest games ({listing.total:,} in all)'),
                                table=Table(columns=[say('结果', 'Result'), say('对手', 'Opponent'), say('评测', 'Evaluation'), say('步数', 'Plies'), say('最大失误', 'Worst mistake')],
                                            numeric=[False, False, False, True, False], rows=recent),
                                links=[Fact(label=say('对局', 'Games'), value=say('全部对局', 'all games'), link=f'/games?model={sha[:16]}')]))
    return Sheet(kind='model', title=rec.title(name), verdict=None, summary=say('；'.join(parts) + '。', '; '.join(parts) + '.') if parts else '', sections=sections)
