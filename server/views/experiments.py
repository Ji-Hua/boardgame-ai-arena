"""Experiments: what was asked, what was tried, and whether it helped."""
from __future__ import annotations

from collections import defaultdict

from ..lang import originals
from ..shapes import ExperimentDetail, ExperimentLine, ExperimentRun, Link
from . import models, origins, runs

LINE = '''SELECT e.*, count(r.id) runs, coalesce(sum(r.status IN ('queued', 'preparing', 'running')), 0) active,
            coalesce(sum(r.status = 'failed'), 0) failed, coalesce(sum(r.status = 'unknown' OR r.config IS NULL
              OR (r.kind = 'training' AND r.status = 'succeeded' AND r.id NOT IN (SELECT run_id FROM trainings))), 0) incomplete, max(coalesce(r.finished, r.created)) latest,
            (SELECT count(*) FROM models m WHERE m.experiment_id = e.id) models
          FROM experiments e LEFT JOIN runs r ON r.experiment_id = e.id'''


def _line(row, best):
    return dict({k: row[k] for k in ('id', 'title', 'question', 'conclusion', 'runs', 'active', 'failed', 'incomplete', 'models', 'latest')}, best=best.get(row['id']))


def _best(db):
    """{experiment: its strongest model without search that has played enough games}."""
    out = {}
    for p in models.ranking(db).direct:
        if p.enough and p.model.experiment:
            out.setdefault(p.model.experiment.id, p)
    return out


def listing(db):
    best = _best(db)
    return [ExperimentLine(**_line(r, best)) for r in db.execute(LINE + ' GROUP BY e.id ORDER BY latest DESC')]


def detail(db, id):
    row = db.execute(LINE + ' WHERE e.id = ? GROUP BY e.id', (id,)).fetchone()
    if row is None:
        return None
    by_run = defaultdict(list)
    for run, model in models.trained(db, 'm.experiment_id = ?', (id,)):
        by_run[run].append(model)
    shas = [m.sha256 for made in by_run.values() for m in made]
    everything = runs.listing(db, 'r.experiment_id = ?', (id,))
    how = origins.trainings(db, [r.id for r in everything if r.kind == 'training'])
    baseline = db.execute('SELECT sha256, name FROM models WHERE sha256 = ?', (row['baseline'],)).fetchone()
    return ExperimentDetail(
        **_line(row, _best(db)), baseline=Link(id=baseline['sha256'], name=baseline['name']) if baseline else None, texts=originals(db, 'experiments', ('title', 'question', 'conclusion'))[id],
        training=[ExperimentRun(**r.model_dump(), models=by_run.get(r.id, []), training=how.get(r.id)) for r in everything if r.kind == 'training'],
        other=[r for r in everything if r.kind != 'training'], networks=origins.networks_of(db, shas), tests=origins.tests(db, shas))
