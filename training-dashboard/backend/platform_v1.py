"""Single-entry /api/v1 surface: read-only model index and experiment index.

Capability states stay separate and are never inferred from each other:
available -> analyzable / playable -> ranked (appears in a complete season) -> deployed.
"""
from __future__ import annotations

import os
import threading
import time

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.routing import APIRoute

from .experiments import Experiments
from . import ladder as ladders

# Legacy prefix -> /api/v1 prefix. The old paths keep working until every caller has moved;
# /api/platform/models* is replaced by /api/v1/models (a superset) and has no alias.
LEGACY = (('/api/agents/seasons', '/api/v1/seasons'), ('/api/agents/ladder', '/api/v1/ladder'),
          ('/api/agents/lineage', '/api/v1/lineage'), ('/api/platform/runs', '/api/v1/research/runs'),
          ('/api/platform/context', '/api/v1/research/context'), ('/api/runs', '/api/v1/research/runs'),
          ('/api/summary', '/api/v1/research/summary'), ('/api/arena', '/api/v1/research/arena'),
          ('/api/mlflow', '/api/v1/research/mlflow'), ('/api/models', '/api/v1/research/catalog'))
CAPABILITIES = ('available', 'sha_verified', 'analyzable', 'playable', 'research_playable', 'ranked', 'deployed')


class TimedCache:
    """Keeps one value for ``ttl`` seconds; the model listing joins MLflow lineage and is slow cold."""

    def __init__(self, ttl=60.0, clock=time.monotonic):
        self.ttl, self.clock, self.lock, self.value, self.stamp = ttl, clock, threading.Lock(), None, None

    def get(self, compute):
        with self.lock:
            if self.stamp is None or self.clock() - self.stamp >= self.ttl:
                self.value, self.stamp = compute(), self.clock()
            return self.value


DIAGNOSIS_FILES = ('experiments/**/diagnoses.json', 'experiments/**/search-diagnoses.json',
                   'jobs/runs/*/diagnoses.json', 'jobs/runs/*/experiment/diagnoses.json')


def diagnoses_index(data_root):
    """Checkpoint SHA -> every recorded diagnosis of exactly that SHA, with its source file."""
    root = Path(data_root).resolve()
    index, warnings = {}, []
    for pattern in DIAGNOSIS_FILES:
        for path in sorted(root.glob(pattern)):
            try:
                rows = json.loads(path.read_text())
            except (OSError, ValueError) as exc:
                warnings.append(f'{path.relative_to(root)}: {exc}')
                continue
            for row in rows if isinstance(rows, list) else []:
                sha = row.get('sha256') if isinstance(row, dict) else None
                if isinstance(sha, str) and len(sha) == 64:
                    counts = row.get('counts') or {}
                    index.setdefault(sha, []).append(dict(source=str(path.relative_to(root)), model_id=row.get('model_id'),
                        games=row.get('games'), wins=counts.get('wins'), losses=counts.get('losses'),
                        missed_immediate_win=counts.get('missed_immediate_win'), immediate_win_available=counts.get('immediate_win_available'),
                        tactical_wins=row.get('tactical_wins'), tactical_count=row.get('tactical_count'),
                        repetition_rate=row.get('repetition_rate'), mean_decision_ms=row.get('mean_decision_ms'),
                        output_semantics=row.get('output_semantics'), search=row.get('search'),
                        book_sha256=row.get('book_sha256'), unique_openings=row.get('unique_openings'),
                        probe_suites=row.get('probe_suites')))
    return index, warnings


def holdout_index(data_root):
    """Checkpoint SHA -> every D2 holdout evaluation (evaluate_holdout Jobs) of exactly that SHA."""
    root = Path(data_root).resolve()
    index, warnings = {}, []
    for path in sorted(root.glob('jobs/runs/*/holdout.json')):
        try:
            rows = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            warnings.append(f'{path.relative_to(root)}: {exc}')
            continue
        for row in rows if isinstance(rows, list) else []:
            sha = row.get('sha256') if isinstance(row, dict) else None
            if isinstance(sha, str) and len(sha) == 64:
                index.setdefault(sha, []).append(dict(row, source=str(path.relative_to(root)), job=path.parent.name))
    return index, warnings


def _ranked(row, rankings, board=None):
    """Season appearances (each with its own season-only rating) plus the unified ladder entries of the checkpoint,
    strongest first, and its description."""
    seasons = rankings.get(row['sha256'], [])
    agents = [a for a in (board or {}).get('agents', []) if a.get('sha256') == row['sha256']]
    ladder = [{k: a.get(k) for k in ('id', 'season', 'name', 'algo', 'search', 'simulations', 'elo', 'ci95',
                                    'rank', 'tier', 'games', 'wins', 'draws', 'losses')} for a in agents]
    described = next((a['model'] for a in agents if a.get('model')), None) or ladders.describe(row)
    row = dict(row, ranked=bool(seasons), seasons=seasons, ladder=ladder,
               best=next((x for x in ladder if x['elo'] is not None), None), description=described)
    if any(a.get('playable') for a in agents):
        # Its ladder Agents are offered on the play page (apps/gameplay catalog), whatever static specs say.
        row.update(playable=True, reasons=dict(row.get('reasons') or {}, playable=['unified_ladder_agent']))
    return row


def _board(evidence, warnings):
    try:
        return evidence.ladder()
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        warnings.append(f'Unified ladder unavailable: {exc}')
        return None


def model_listing(models, evidence):
    listing = models.listing()
    rankings, warnings = evidence.rankings()
    board = _board(evidence, warnings)
    rows = [_ranked(row, rankings, board) for row in listing['models']]
    summary = dict(total=len(rows), **{k: sum(1 for row in rows if row.get(k)) for k in CAPABILITIES})
    return dict(listing, models=rows, summary=summary, warnings=listing['warnings'] + warnings)


def model_detail(models, evidence, sha):
    detail = models.detail(sha, verify_sha=True)
    rankings, warnings = evidence.rankings()
    board = _board(evidence, warnings)
    return dict(_ranked(detail, rankings, board), warnings=detail['warnings'] + warnings)


def alias_legacy(app):
    """Serve each legacy research route under /api/v1 as well, with the same handler."""
    for route in list(app.router.routes):
        if not isinstance(route, APIRoute):
            continue
        for old, new in LEGACY:
            if route.path == old or route.path.startswith(old + '/'):
                app.add_api_route(new + route.path[len(old):], route.endpoint, methods=sorted(route.methods),
                                  include_in_schema=False)
                break


def install(app):
    router = APIRouter(prefix='/api/v1')
    cache = TimedCache()
    experiments = Experiments(os.environ.get('QUORIDOR_DATA_ROOT', '/data/quoridor'))
    listing = lambda: cache.get(lambda: model_listing(app.state.models, app.state.evidence))
    diagnosis_cache = TimedCache()
    data_root = os.environ.get('QUORIDOR_DATA_ROOT', '/data/quoridor')

    def call(fn, *args):
        try:
            return fn(*args)
        except KeyError as exc:
            raise HTTPException(404, 'Model or experiment not found') from exc
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc
        except (OSError, RuntimeError, ImportError) as exc:
            raise HTTPException(503, str(exc)) from exc

    @router.get('/models')
    def models(): return call(listing)

    @router.get('/models/{sha}')
    def model(sha: str): return call(model_detail, app.state.models, app.state.evidence, sha)

    @router.get('/models/{sha}/diagnoses')
    def model_diagnoses(sha: str):
        def find():
            if not (len(sha) == 64 and all(c in '0123456789abcdef' for c in sha)):
                raise ValueError('Model identity must be a full lowercase SHA-256')
            (index, warnings), (holdout, more) = diagnosis_cache.get(lambda: (diagnoses_index(data_root), holdout_index(data_root)))
            return dict(sha256=sha, diagnoses=index.get(sha, []), holdout=holdout.get(sha, []), warnings=warnings + more)
        return call(find)

    @router.get('/experiments')
    def experiment_listing(): return call(experiments.listing)

    @router.get('/experiments/{slug}')
    def experiment(slug: str):
        def detail():
            # Validate the identity before paying for the model listing.
            experiments.directory(slug)
            return experiments.detail(slug, listing()['models'])
        return call(detail)

    app.include_router(router)
