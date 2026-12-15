"""Where data came from, how a model was trained, and what its network looks like."""
from __future__ import annotations

from collections import defaultdict
import json

from .. import compare, networks
from ..shapes import Changed, Dataset, Link, Network, NetworkUse, Progress, Rate, SeedGroup, SeedModel, Test, Timing, Training

ACTIVE = ('queued', 'preparing', 'running')


def marks(values):
    return ','.join('?' * len(values))


def names(db):
    return {r['sha256']: r['name'] for r in db.execute('SELECT sha256, name FROM models')}


def linked(value, known):
    """A stored recipe with the SHA-256 of every model replaced by a link."""
    if isinstance(value, dict):
        return {k: Link(id=v, name=known.get(v, v[:8])) if k in ('model', 'value', 'parent') and isinstance(v, str) else linked(v, known) for k, v in value.items()}
    return [linked(v, known) for v in value] if isinstance(value, list) else value


def trainings(db, runs):
    """{run: Training} for those of the given runs that say how they trained."""
    runs, known, data = list(runs), names(db), defaultdict(list)
    for r in db.execute(f'''SELECT u.run_id used_by, u.weight, d.*, r.name run_name FROM run_data u JOIN datasets d ON d.id = u.dataset_id LEFT JOIN runs r ON r.id = d.run_id
                            WHERE u.run_id IN ({marks(runs)}) ORDER BY d.created DESC''', runs):
        data[r['used_by']].append(Dataset(**{k: r[k] for k in ('id', 'name', 'games', 'positions', 'seconds', 'created', 'weight')},
                                          run=Link(id=r['run_id'], name=r['run_name']) if r['run_id'] else None, recipe=linked(json.loads(r['recipe']), known)))
    return {r['run_id']: Training(recipe=linked(json.loads(r['recipe']), known), cost=json.loads(r['cost']), data=data[r['run_id']])
            for r in db.execute(f'SELECT * FROM trainings WHERE run_id IN ({marks(runs)})', runs)}


def changed(new, old, networks=(None, None)):
    """What the training new does differently from the training old: [Changed], or None if one of them was not recorded.
    networks: what networks.describe says about both."""
    if new is None or old is None:
        return None
    out, a, b = [], new.recipe, old.recipe
    if all(networks) and networks[0]['key'] != networks[1]['key']:
        head = lambda n: ' + '.join(text for kind, text, _ in n['layers'] if kind == 'value') or None
        for what, of in (('network', lambda n: n['title']), ('planes', lambda n: str(n['planes'] or n['inputs'])), ('value', head)):
            if of(networks[0]) != of(networks[1]) and not (what == 'value' and out):  # another network has another head anyway
                out.append(Changed(what=what, before=of(networks[1]), after=of(networks[0])))
    sets = [{d.id: f'{d.name} ×{d.weight:g}' if d.weight != 1 else d.name for d in t.data} for t in (old, new)]
    if sets[0] != sets[1]:
        only = [[name for id, name in sets[i].items() if sets[1 - i].get(id) != name] for i in (0, 1)]
        out.append(Changed(what='data', before='、'.join(only[0]) or None, after='、'.join(only[1]) or None))
    for field in type(a).model_fields:
        x, y = getattr(a, field), getattr(b, field)
        # The number of updates follows from the data, and the model something starts from from how it starts.
        if x != y and field != 'variants' and not (field == 'updates' and a.epochs and a.epochs == b.epochs) and not (field == 'parent' and a.start != b.start):
            plain = field in ('seed', 'epochs', 'batch', 'lr', 'average', 'value_weight', 'weight_decay', 'discount', 'updates')
            write = lambda v: None if not plain or v in (None, []) else ' / '.join(f'{i:g}' for i in (v if isinstance(v, list) else [v]))
            out.append(Changed(what=field, before=write(y), after=write(x)))
    return out


def seeds(db):
    """Trainings that differ in nothing but the random seed, with the strength of their models without search: how much is luck."""
    uses, groups = defaultdict(list), defaultdict(dict)
    for r in db.execute('SELECT * FROM run_data ORDER BY dataset_id'):
        uses[r['run_id']].append((r['dataset_id'], r['weight']))
    stick = compare.fixed_opponents(db).get('D2')
    rows = db.execute('''SELECT t.run_id, t.recipe, m.*, r.rate, r.error, r.games different, r.openings, r.played FROM trainings t JOIN models m ON m.run_id = t.run_id
                         JOIN players p ON p.model = m.sha256 AND p.search IS NULL AND p.settings = '{}' JOIN results r ON (r.player, r.opponent, r.scope) = (p.id, ?, 'all')
                         ORDER BY r.openings, m.trained''', (stick,)).fetchall()
    for r in rows:
        recipe, net = json.loads(r['recipe']), networks.describe(r)
        seed = recipe.pop('seed', None)
        recipe.pop('variants', None)
        if seed is not None and net:
            key = json.dumps([recipe, net['key'], uses[r['run_id']]], sort_keys=True)
            groups[key][r['run_id']] = SeedModel(model=Link(id=r['sha256'], name=r['name']), seed=seed, rate=Rate(rate=r['rate'], error=r['error'], games=r['different'], openings=r['openings'], played=r['played'])), net['title']
    out = []
    for by in groups.values():
        members = [m for m, _ in by.values()]
        if len({m.seed for m in members}) > 1:
            out.append(SeedGroup(network=next(iter(by.values()))[1], models=sorted(members, key=lambda m: m.seed)))
    return sorted(out, key=lambda g: -min(m.rate.openings for m in g.models))


def tests(db, models):
    models = list(models)
    return [Test(model=Link(id=r['model'], name=r['name']), **{k: r[k] for k in ('dataset', 'metric', 'value', 'before', 'positions')})
            for r in db.execute(f'SELECT t.*, m.name FROM tests t JOIN models m ON m.sha256 = t.model WHERE t.model IN ({marks(models)}) ORDER BY m.trained, t.metric', models)]


def timings(db):
    out = defaultdict(list)
    for r in db.execute('SELECT * FROM timings ORDER BY search, simulations'):
        out[r['network']].append(Timing(**{k: r[k] for k in ('search', 'simulations', 'ms', 'setup')}))
    return out


def _network(d, times):
    return dict(d, layers=[dict(kind=k, text=t, parameters=p) for k, t, p in d['layers']], timings=times.get(d['key'], []))


def network(db, model):
    """model: a row of the table models."""
    d = networks.describe(model)
    return Network(**_network(d, timings(db))) if d else None


def networks_of(db, models):
    """The different networks among the given models, the most used first."""
    models, found = list(models), {}
    for m in db.execute(f'SELECT * FROM models WHERE sha256 IN ({marks(models)}) ORDER BY trained', models):
        d = networks.describe(m)
        if d:
            found.setdefault(d['key'], (d, []))[1].append(Link(id=m['sha256'], name=m['name']))
    times = timings(db)
    return [NetworkUse(**_network(d, times), models=used) for d, used in sorted(found.values(), key=lambda x: -len(x[1]))]


def progress(row):
    """row: a run joined with its progress. Only a run that is not finished has any."""
    return Progress(done=row['done'], total=row['total'], unit=row['unit'], per_second=row['per_second'], updated=row['updated']) \
        if row['status'] in ACTIVE and row['updated'] is not None else None
