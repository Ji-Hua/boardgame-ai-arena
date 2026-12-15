"""Runs: one training, evaluation or diagnosis."""
from __future__ import annotations

from ..shapes import Evaluation, Link, RunDetail, RunLine, Series
from . import origins

RUN = '''SELECT r.*, e.title experiment_title, p.done, p.total, p.unit, p.per_second, p.updated FROM runs r
         LEFT JOIN experiments e ON e.id = r.experiment_id LEFT JOIN progress p ON p.run_id = r.id'''


def line(r):
    return dict(id=r['id'], name=r['name'], kind=r['kind'], status=r['status'], error=r['error'], question=r['question'], created=r['created'] or r['finished'],
                started=r['started'], finished=r['finished'], progress=origins.progress(r), experiment=Link(id=r['experiment_id'], name=r['experiment_title']) if r['experiment_id'] else None)


def one(db, id):
    row = db.execute(RUN + ' WHERE r.id = ?', (id,)).fetchone()
    return RunLine(**line(row)) if row else None


def listing(db, where='1', args=()):
    return [RunLine(**line(r)) for r in db.execute(f'{RUN} WHERE {where} ORDER BY coalesce(r.created, r.finished) DESC', args)]


def detail(db, id):
    from . import models
    row = db.execute(RUN + ' WHERE r.id = ?', (id,)).fetchone()
    if row is None:
        return None
    e = db.execute('SELECT e.id, e.title, e.book_id, b.purpose FROM evaluations e LEFT JOIN books b ON b.id = e.book_id WHERE e.run_id = ?', (id,)).fetchone()
    made = [m for _, m in models.trained(db, 'm.run_id = ?', (id,))]
    shas = [m.sha256 for m in made]
    return RunDetail(
        **line(row), source_commit=row['source_commit'], config=row['config'], path=row['path'], models=made,
        training=origins.trainings(db, [id]).get(id), networks=origins.networks_of(db, shas), tests=origins.tests(db, shas),
        evaluation=Evaluation(id=e['id'], title=e['title'], book=e['book_id'], purpose=e['purpose'], results=models.results(db, "r.scope = ? AND p.kind = 'model'", (id,))) if e else None,
        curves=[Link(id=r['metric'], name=r['part']) for r in db.execute('SELECT metric, part FROM series WHERE run_id = ? ORDER BY id', (id,))])


def curves(db, ids, metric=None):
    """{run: [Series]} with all points."""
    out = {id: [] for id in ids}
    marks = ','.join('?' * len(ids))
    rows = db.execute(f'''SELECT s.run_id, s.part, s.metric, s.axis, s.id, p.x, p.value FROM series s JOIN points p ON p.series_id = s.id
                          WHERE s.run_id IN ({marks}) AND (? IS NULL OR s.metric = ?) ORDER BY s.id, p.x''', [*ids, metric, metric])
    last = None
    for r in rows:
        if r['id'] != last:
            last, points = r['id'], []
            out[r['run_id']].append((r, points))
        points.append((r['x'], r['value']))
    return {id: [Series(part=r['part'], metric=r['metric'], axis=r['axis'], points=p) for r, p in found] for id, found in out.items()}
