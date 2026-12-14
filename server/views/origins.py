"""Where data came from, how a model was trained, and what its network looks like."""
from __future__ import annotations

from collections import defaultdict
import json

from .. import networks
from ..shapes import Dataset, Link, Network, NetworkUse, Progress, Test, Timing, Training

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
