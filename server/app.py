"""The web service: the API, the website's files, and while the old system is alive the copying from it."""
from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import threading
import time
from typing import Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse

from . import db as database, jobs as controller, machine
from .lang import LANG, localize
from .paths import DATABASE
from .play.worker import Worker
from .record import Recorder
from .shapes import BranchEdit, CardEdit, Comparison, ExperimentDetail, ExperimentEdit, ExperimentLine, GameDetail, GameList, JobCancel, JobDraft, JobLog, JobOptions, JobStart, JobStarted, Machine, Match, MatchMove, MatchStart, ModelDetail, Opponent, PlayerLine, Points, Ranking, Review, Roadmap, RunDetail, Sheet, RunLine, Series, Status, Thoughts, Tree
from .views import comparison, experiments, games, matches, models, roadmap, runs, tree

log = logging.getLogger('lab')
WEB = Path(__file__).resolve().parents[1] / 'web/dist'


class OldSystem:
    """Copies what is new in the old system every few minutes. Goes away together with server/legacy."""

    def __init__(self, path, every):
        self.path, self.every, self.stop, self.synced, self.error = Path(path), every, threading.Event(), None, None
        self.one = threading.Lock()

    def copy(self, db):
        from .legacy import sync
        with self.one:
            try:
                sync.refresh_jobs()
                new = sync.run(db)
                self.synced, self.error = time.time(), None
                if any(new):
                    log.info('copied %d batches and %d side games from the old system', *new)
                return True
            except Exception as error:  # the old system may be down; the new one keeps serving what it has
                self.error = f'{type(error).__name__}: {error}'
                log.warning('copying from the old system failed: %s', self.error)
                return False

    def loop(self):
        db = database.writer(self.path)
        while not self.stop.is_set():
            if self.copy(db):
                database.snapshot(db, self.path.parent / 'snapshots')
            self.stop.wait(self.every)
        db.close()

    def now(self):
        """Right after a run was started or stopped here, so that the records show it at once."""
        if not self.every:
            return
        db = database.writer(self.path)
        try:
            self.copy(db)
        finally:
            db.close()


def create_app(path=DATABASE, sync_every=float(os.environ.get('LAB_SYNC_SECONDS', '0')), web=WEB, jobs=None):
    database.writer(path).close()  # creates or upgrades the database before the first request
    old, work, jobs = OldSystem(path, sync_every), Worker(), jobs or controller.Jobs()

    @asynccontextmanager
    async def lifespan(app):
        if sync_every:
            threading.Thread(target=old.loop, daemon=True, name='old-system').start()
        yield
        old.stop.set()
        work.close()

    app = FastAPI(title='Quoridor lab', lifespan=lifespan, docs_url='/api/docs', openapi_url='/api/openapi.json', redoc_url=None)
    app.add_middleware(GZipMiddleware, minimum_size=2000)

    @app.middleware('http')
    async def language(request: Request, call_next):
        """The website says which language it shows; everything computed for this request uses it."""
        LANG.set('en' if request.headers.get('x-lang') == 'en' else 'zh')
        return await call_next(request)

    @app.middleware('http')
    async def same_site_only(request: Request, call_next):
        """There is no login inside the home network, so another website must not be able to change anything through a visitor's browser."""
        if request.method not in ('GET', 'HEAD', 'OPTIONS'):
            origin = request.headers.get('origin')
            if origin is None or urlsplit(origin).netloc != request.headers.get('host'):
                return JSONResponse({'detail': 'changes are only accepted from this website'}, 403)
        return await call_next(request)

    def read():
        db = localize(database.reader(path))
        try:
            yield db
        finally:
            db.close()

    def found(value):
        if value is None:
            raise HTTPException(404, 'not found')
        return value

    @app.get('/api/status')
    def status(db=Depends(read)) -> Status:
        count = lambda table: db.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
        return Status(version=os.environ.get('LAB_VERSION', 'development'), models=count('models'), games=count('games'), runs=count('runs'),
                      active=runs.listing(db, "r.status IN ('queued', 'preparing', 'running')"), synced=old.synced, sync_error=old.error)

    @app.get('/api/models')
    def model_ranking(db=Depends(read)) -> Ranking:
        return models.ranking(db)

    @app.get('/api/roadmap')
    def model_roadmap(db=Depends(read)) -> Roadmap:
        return roadmap.roadmap_view(db)

    @app.get('/api/roadmap/directions/{direction}')
    def roadmap_direction(direction: str, db=Depends(read)) -> Sheet:
        try:
            return roadmap.direction_view(db, direction)
        except LookupError:
            raise HTTPException(404, 'not found') from None

    @app.get('/api/roadmap/models/{model}')
    def roadmap_model(model: str, db=Depends(read)) -> Sheet:
        try:
            return roadmap.model_view(db, model)
        except LookupError:
            raise HTTPException(404, 'not found') from None

    @app.get('/api/tree')
    def model_tree(db=Depends(read)) -> Tree:
        return tree.tree(db)

    @app.patch('/api/tree/{card:path}')
    def edit_card(card: str, edit: CardEdit) -> Tree:
        db = database.writer(path)
        try:
            with database.transaction(db):
                record = Recorder(db)
                if not (record.has('models', 'sha256', card) or record.has('cards', 'id', card)):
                    raise HTTPException(404, 'not found')
                record.edit_card(card, **{k: v or None for k, v in edit.model_dump(exclude_unset=True).items()})
            return tree.tree(localize(db))
        finally:
            db.close()

    @app.patch('/api/branches/{branch:path}')
    def edit_branch(branch: str, edit: BranchEdit) -> Tree:
        db = database.writer(path)
        try:
            with database.transaction(db):
                if all(b.id != branch for b in tree.tree(db).branches):
                    raise HTTPException(404, 'not found')
                Recorder(db).edit_branch(branch, **{k: v or None for k, v in edit.model_dump(exclude_unset=True).items()})
            return tree.tree(localize(db))
        finally:
            db.close()

    @app.get('/api/points')
    def model_points(db=Depends(read)) -> Points:
        return tree.points(db)

    @app.get('/api/compare')
    def model_comparison(model: list[str] = Query(min_length=1, max_length=comparison.MOST), base: str | None = None, db=Depends(read)) -> Comparison:
        return found(comparison.compared(db, model, base))

    @app.get('/api/machine')
    def training_machine() -> Machine:
        return machine.load()

    @app.get('/api/models/{model}')
    def model_detail(model: str, db=Depends(read)) -> ModelDetail:
        return found(models.detail(db, model))

    @app.get('/api/experiments')
    def experiment_list(db=Depends(read)) -> list[ExperimentLine]:
        return experiments.listing(db)

    @app.get('/api/experiments/{experiment}')
    def experiment_detail(experiment: str, db=Depends(read)) -> ExperimentDetail:
        return found(experiments.detail(db, experiment))

    @app.patch('/api/experiments/{experiment}')
    def edit_experiment(experiment: str, edit: ExperimentEdit) -> ExperimentDetail:
        db = database.writer(path)
        try:
            with database.transaction(db):
                record = Recorder(db)
                if not record.has('experiments', 'id', experiment):
                    raise HTTPException(404, 'not found')
                changes = edit.model_dump(exclude_unset=True)
                if changes.get('title', 'x') in (None, ''):
                    raise HTTPException(422, 'an experiment needs a title')
                if changes.get('baseline') and not record.has('models', 'sha256', changes['baseline']):
                    raise HTTPException(422, 'the baseline is not a known model')
                record.edit_experiment(experiment, **{k: v or None for k, v in changes.items()})
            return found(experiments.detail(localize(db), experiment))
        finally:
            db.close()

    @app.get('/api/curves')
    def curves(run: list[str] = Query(max_length=12), metric: str | None = None, db=Depends(read)) -> dict[str, list[Series]]:
        return runs.curves(db, run, metric)

    @app.get('/api/runs')
    def run_list(experiment: str | None = None, kind: str | None = None, db=Depends(read)) -> list[RunLine]:
        return runs.listing(db, '(? IS NULL OR r.experiment_id = ?) AND (? IS NULL OR r.kind = ?)', (experiment, experiment, kind, kind))

    @app.get('/api/runs/{run:path}')  # the side experiments' ids contain a slash
    def run_detail(run: str, db=Depends(read)) -> RunDetail:
        return found(runs.detail(db, run))

    def asked(question):
        """An answer of the Job controller, with its refusals in its own words."""
        try:
            return question()
        except LookupError:
            raise HTTPException(404, 'not found') from None
        except controller.Refused as refused:
            raise HTTPException(refused.status if refused.status in (401, 403, 404, 422) else 503, refused.detail) from None

    def recorded(id):
        db = database.reader(path)
        try:
            return runs.one(db, id) is not None
        finally:
            db.close()

    @app.get('/api/jobs/options')
    def job_options() -> JobOptions:
        return asked(jobs.options)

    @app.get('/api/jobs/draft')
    def job_draft(entry: str | None = None, template: str | None = None, run: str | None = None, model: str | None = None, db=Depends(read)) -> JobDraft:
        """What the form starts from: an earlier run, a model to put on the ladder, or one kind of run with an example."""
        if run:
            return asked(lambda: jobs.copy(run))
        if model:
            known = found(models.detail(db, model))
            return asked(lambda: jobs.rating(known.sha256, known.name))
        if not entry:
            raise HTTPException(422, 'name a run, a model or a kind of run')
        return asked(lambda: jobs.blank(entry, template))

    @app.post('/api/jobs')
    def start_job(start: JobStart) -> JobStarted:
        id = asked(lambda: jobs.start(start, start.token))
        old.now()
        return JobStarted(id=id, known=recorded(id))

    @app.post('/api/jobs/{job}/cancel')
    def cancel_job(job: str, cancel: JobCancel) -> JobStarted:
        asked(lambda: jobs.cancel(job, cancel.token))
        old.now()
        return JobStarted(id=job, known=recorded(job))

    @app.get('/api/jobs/{job}/log')
    def job_log(job: str, lines: int = Query(default=200, ge=1, le=2000)) -> JobLog:
        return JobLog(text=asked(lambda: jobs.log(job, lines)))

    @app.get('/api/players')
    def player_list(db=Depends(read)) -> list[PlayerLine]:
        return games.players(db)

    @app.get('/api/games')
    def game_list(people: bool = False, model: str | None = None, player: int | None = None, opponent: int | None = None, evaluation: str | None = None,
                  result: Literal['win', 'draw', 'loss'] | None = None, page: int = 1, db=Depends(read)) -> GameList:
        return games.with_people(db) if people else games.listing(db, model, player, opponent, evaluation, result, page)

    @app.get('/api/games/{game}')
    def game_detail(game: str, db=Depends(read)) -> GameDetail:
        return found(games.detail(db, game))

    @app.get('/api/games/{game}/review')
    def game_review(game: str, quick: bool = False, db=Depends(read)) -> Review:
        return found(games.reviewed(db, path, work, game, quick))

    @app.get('/api/games/{game}/thoughts/{ply}')
    def game_thoughts(game: str, ply: int, player: int, db=Depends(read)) -> Thoughts:
        try:
            return games.thoughts(db, work, game, ply, player)
        except LookupError as error:
            raise HTTPException(404, str(error)) from None

    def playing(change):
        """A change of a game on the play page, with its refusals as answers."""
        try:
            return change()
        except LookupError as error:
            raise HTTPException(404, str(error)) from None
        except matches.Conflict as error:
            raise HTTPException(409, str(error)) from None
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        except Exception as error:  # the opponent could not think: the person's move is kept, and asking again continues
            log.exception('the opponent did not answer')
            raise HTTPException(503, f'the opponent did not answer: {type(error).__name__}') from None

    @app.get('/api/play/opponents')
    def opponent_list(db=Depends(read)) -> list[Opponent]:
        return matches.opponents(db)

    @app.post('/api/play')
    def start_match(start: MatchStart) -> Match:
        id = playing(lambda: matches.start(path, work, start.opponent, start.seat))
        db = localize(database.reader(path))
        try:
            return matches.show(db, id)
        finally:
            db.close()

    @app.get('/api/play/{match}')
    def match_state(match: str, db=Depends(read)) -> Match:
        return playing(lambda: matches.show(db, match))

    @app.post('/api/play/{match}/moves')
    def match_move(match: str, played: MatchMove) -> Match:
        return playing(lambda: matches.move(path, work, match, played.ply, played.move))

    @app.post('/api/play/{match}/answer')
    def match_answer(match: str) -> Match:
        return playing(lambda: matches.answer(path, work, match))

    @app.post('/api/play/{match}/takeback')
    def match_take_back(match: str) -> Match:
        return playing(lambda: matches.take_back(path, match))

    @app.post('/api/play/{match}/resign')
    def match_resign(match: str) -> Match:
        return playing(lambda: matches.resign(path, match))

    @app.get('/api/{rest:path}', include_in_schema=False)
    def unknown(rest: str):
        raise HTTPException(404, 'not found')

    @app.get('/{page:path}', include_in_schema=False)
    def website(page: str):
        """A file of the built website, or its start page for every address the website handles itself."""
        file = (web / page).resolve()
        if page and file.is_file() and web.resolve() in file.parents:
            return FileResponse(file, headers={'Cache-Control': 'public, max-age=31536000, immutable'} if page.startswith('assets/') else None)
        if not (web / 'index.html').is_file():
            raise HTTPException(503, 'the website has not been built')
        return FileResponse(web / 'index.html', headers={'Cache-Control': 'no-cache'})

    return app
