"""Models: who is strongest, and everything about one of them."""
from __future__ import annotations

from collections import defaultdict
import json

from .. import compare
from ..shapes import Change, Difference, Link, ModelDetail, ModelLine, RankedPlayer, Ranking, Rate, ResultLine, SeatRate, SetRate, Strength, TrainedModel
from . import origins, runs

MODEL = '''SELECT m.*, e.title experiment_title FROM models m LEFT JOIN experiments e ON e.id = m.experiment_id'''


def line(row):
    return dict(sha256=row['sha256'], name=row['name'], architecture=row['architecture'], parameters=row['parameters'], trained=row['trained'],
                experiment=Link(id=row['experiment_id'], name=row['experiment_title']) if row['experiment_id'] else None)


def rate(value, error, games, openings, played):
    return Rate(rate=value, error=error, games=games, openings=openings, played=played) if games else None


def strengths(db, shas=None):
    """{model: [Strength]}, playing directly first, then by number of simulations."""
    sticks = compare.fixed_opponents(db)
    where, args = ('', []) if shas is None else (f"AND p.model IN ({','.join('?' * len(shas))})", list(shas))
    out, sets = defaultdict(list), by_set(db)
    for r in db.execute(f'''SELECT p.*, t.elo, d2.rate r2, d2.error e2, d2.games g2, d2.openings o2, d2.played p2, d3.rate r3, d3.error e3, d3.games g3, d3.openings o3, d3.played p3 FROM players p
            LEFT JOIN ratings t ON t.player = p.id
            LEFT JOIN results d2 ON (d2.player, d2.opponent, d2.scope) = (p.id, ?, 'all')
            LEFT JOIN results d3 ON (d3.player, d3.opponent, d3.scope) = (p.id, ?, 'all')
            WHERE p.kind = 'model' {where} ORDER BY p.settings != '{{}}', p.search IS NOT NULL, p.search, p.simulations''', [sticks.get('D2'), sticks.get('D3'), *args]):
        out[r['model']].append(Strength(
            player=r['id'], name=r['name'], search=r['search'], simulations=r['simulations'], settings=json.loads(r['settings']), elo=r['elo'],
            d2=rate(*(r[f'{k}2'] for k in 'regop')), d3=rate(*(r[f'{k}3'] for k in 'regop')), sets=sets.get(r['id'], [])))
    return out


def by_set(db):
    """{player: [SetRate]}: the results against the fixed opponents on each kind of openings."""
    sticks, out = {id: d for d, id in compare.fixed_opponents(db).items()}, defaultdict(list)
    for r in db.execute("SELECT * FROM results WHERE scope IN ('set:daily', 'set:acceptance', 'set:retired') ORDER BY scope = 'set:daily' DESC, scope"):
        if r['opponent'] in sticks:
            out[r['player']].append(SetRate(opponent=sticks[r['opponent']], purpose=r['scope'][4:], value=rate(*(r[k] for k in ('rate', 'error', 'games', 'openings', 'played')))))
    return out


def ranking(db):
    """Without search the stick is D2, with search it is D3: there most models beat D2 so often that it says little."""
    models = {r['sha256']: ModelLine(**line(r)) for r in db.execute(MODEL)}
    sticks, groups = compare.fixed_opponents(db), dict(direct=[], search=[])
    played = strengths(db)
    for sha, found in played.items():
        for s in found:
            groups['search' if s.search else 'direct'].append((models[sha], s))
    out = {}
    for group, stick in (('direct', 'D2'), ('search', 'D3')):
        against = lambda s: s.d2 if stick == 'D2' else s.d3
        rated = sorted((x for x in groups[group] if against(x[1])), key=lambda x: -against(x[1]).rate)
        enough = {s.player for _, s in rated if against(s).error is not None and against(s).error <= compare.ENOUGH}
        best = next((s for _, s in rated if s.player in enough), None)
        scores = compare.opening_scores(db, [s.player for _, s in rated], sticks[stick]) if best else {}
        leading = {p for p in enough if p == best.player or compare.difference(scores[best.player], scores[p])['verdict'] in ('unclear', 'equivalent')} if best else set()
        rest = [x for x in groups[group] if not against(x[1])]
        out[group] = [RankedPlayer(**s.model_dump(), model=m, leading=s.player in leading, enough=s.player in enough) for m, s in rated + rest]
    overlap = db.execute('''SELECT count(DISTINCT o.position) FROM openings o JOIN books b ON b.id = o.book_id WHERE b.purpose = 'daily'
                            AND o.position IN (SELECT a.position FROM openings a JOIN books c ON c.id = a.book_id WHERE c.purpose = 'acceptance')''').fetchone()[0]
    return Ranking(**out, overlap=overlap, untested=sorted((m for sha, m in models.items() if sha not in played), key=lambda m: -(m.trained or 0)))


def changes(db, pairs):
    """{model: model it is compared with} -> {model: Change}, for every way of playing that both have been tested in."""
    pairs = {a: b for a, b in pairs.items() if b and a != b}
    names = {r['sha256']: r['name'] for r in db.execute('SELECT sha256, name FROM models')}
    found = strengths(db, set(pairs) | set(pairs.values())) if pairs else {}
    plain = {sha: {(s.search, s.simulations): s.player for s in rows if not s.settings} for sha, rows in found.items()}
    scores = {d: compare.opening_scores(db, sorted({p for by in plain.values() for p in by.values()}), stick) for d, stick in compare.fixed_opponents(db).items()} if pairs else {}
    out = {}
    for a, b in pairs.items():
        if b not in names:
            continue
        differences = []
        for how in sorted(plain.get(a, {}).keys() & plain.get(b, {}).keys(), key=lambda k: (k[0] is not None, k[0] or '', k[1] or 0)):
            for d, by in scores.items():
                result = compare.difference(by.get(plain[a][how]), by.get(plain[b][how]))
                if result:
                    differences.append(Difference(opponent=d, search=how[0], simulations=how[1], **result))
        out[a] = Change(baseline=Link(id=b, name=names[b]), differences=differences)
    return out


def trained(db, where, args):
    """Models with their strength and what they changed; the experiment's baseline wins over the model's own parent."""
    rows = db.execute(f'''SELECT m.*, e.title experiment_title, coalesce(e.baseline, m.parent) against FROM models m
                          LEFT JOIN experiments e ON e.id = m.experiment_id WHERE {where} ORDER BY m.trained, m.name''', args).fetchall()
    found, change = strengths(db, [r['sha256'] for r in rows]), changes(db, {r['sha256']: r['against'] for r in rows})
    return [(r['run_id'], TrainedModel(**line(r), strengths=found.get(r['sha256'], []), change=change.get(r['sha256']))) for r in rows]


def detail(db, sha):
    """One model by SHA-256, the beginning of it, or any of its names; None if there is none."""
    row = db.execute(MODEL + ' WHERE m.sha256 = ? OR m.sha256 IN (SELECT sha256 FROM model_names WHERE name = ?)', (sha, sha)).fetchone()
    if row is None and len(sha) >= 4 and sha.isalnum():
        rows = db.execute(MODEL + ' WHERE m.sha256 GLOB ?', (sha + '*',)).fetchmany(2)
        row = rows[0] if len(rows) == 1 else None
    if row is None:
        return None
    sha = row['sha256']
    (_, model), = trained(db, 'm.sha256 = ?', (sha,))
    direct = next((s.player for s in model.strengths if not s.search and not s.settings), None)
    seats = []
    for d, stick in compare.fixed_opponents(db).items():
        first, second = (db.execute(f'''SELECT avg(CASE winner WHEN 0 THEN 0.5 WHEN {seat} THEN 1.0 ELSE 0.0 END) FROM games
                                        WHERE p{seat} = ? AND p{3 - seat} = ? AND repeat_of IS NULL AND opening_id IS NOT NULL''', (direct, stick)).fetchone()[0] for seat in (1, 2))
        if first is not None and second is not None:
            seats.append(SeatRate(opponent=d, first=first, second=second))
    parent = db.execute('SELECT sha256, name FROM models WHERE sha256 = ?', (row['parent'],)).fetchone()
    return ModelDetail(
        **model.model_dump(), names=[r['name'] for r in db.execute('SELECT name FROM model_names WHERE sha256 = ? ORDER BY name', (sha,))],
        path=row['path'], input=row['input'], output=row['output'], run=runs.one(db, row['run_id']), seats=seats,
        parent=Link(id=parent['sha256'], name=parent['name']) if parent else None,
        children=[Link(id=r['sha256'], name=r['name']) for r in db.execute('SELECT sha256, name FROM models WHERE parent = ? ORDER BY trained', (sha,))],
        results=results(db, 'p.model = ?', (sha,)), network=origins.network(db, row), training=origins.trainings(db, [row['run_id']]).get(row['run_id']),
        tests=origins.tests(db, [sha]))


def results(db, where, args):
    """The results of single evaluations, each with the kind of openings it was played on."""
    return [ResultLine(player=r['player_name'], opponent=r['opponent_name'], evaluation=Link(id=r['scope'], name=r['title']), purpose=r['purpose'] or '',
                       result=rate(*(r[k] for k in ('rate', 'error', 'games', 'openings', 'played'))))
            for r in db.execute(f'''SELECT r.*, p.name player_name, o.name opponent_name, e.title, b.purpose FROM results r JOIN players p ON p.id = r.player
                JOIN players o ON o.id = r.opponent JOIN evaluations e ON e.id = r.scope LEFT JOIN books b ON b.id = e.book_id
                WHERE {where} ORDER BY e.finished DESC, p.name, r.rate DESC''', args)]
