"""The shapes of every API answer. The website's types are generated from these (``npm run api-types``)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

Verdict = Literal['better', 'worse', 'unclear']


class Link(BaseModel):
    id: str
    name: str


class Rate(BaseModel):
    """A share of won points (a draw counts half) with the half-width of its 95 % interval."""
    rate: float
    error: float | None
    games: int


class Strength(BaseModel):
    """One way of playing a model: directly, or with a search."""
    player: int
    name: str
    search: str | None
    simulations: int | None
    settings: dict
    d2: Rate | None
    d3: Rate | None
    elo: float | None


class Difference(BaseModel):
    """a minus b against one opponent. paired: measured on the openings both have played."""
    opponent: Literal['D2', 'D3']
    search: str | None
    simulations: int | None
    difference: float
    error: float
    openings: int
    paired: bool
    verdict: Verdict


class ModelLine(BaseModel):
    sha256: str
    name: str
    architecture: str | None
    parameters: int | None
    trained: float | None
    experiment: Link | None


class RankedPlayer(Strength):
    model: ModelLine
    leading: bool           # cannot be told apart from the best one
    enough: bool            # enough games to judge


class Ranking(BaseModel):
    direct: list[RankedPlayer]
    search: list[RankedPlayer]
    untested: list[ModelLine]


class Change(BaseModel):
    """What a model changed compared with the one it is measured against."""
    baseline: Link
    differences: list[Difference]


class RunLine(BaseModel):
    id: str
    name: str
    kind: str
    status: str
    error: str | None
    question: str | None
    created: float | None
    finished: float | None
    experiment: Link | None


class SeatRate(BaseModel):
    opponent: Literal['D2', 'D3']
    first: float
    second: float


class ResultLine(BaseModel):
    player: str
    opponent: str
    evaluation: Link
    purpose: str
    result: Rate


class ModelDetail(ModelLine):
    names: list[str]
    path: str
    input: str | None
    output: str | None
    run: RunLine | None
    parent: Link | None
    children: list[Link]
    strengths: list[Strength]
    seats: list[SeatRate]
    change: Change | None
    results: list[ResultLine]


class TrainedModel(ModelLine):
    strengths: list[Strength]
    change: Change | None


class ExperimentLine(BaseModel):
    id: str
    title: str
    question: str | None
    conclusion: str | None
    runs: int
    active: int
    failed: int
    models: int
    latest: float | None
    best: RankedPlayer | None


class ExperimentRun(RunLine):
    models: list[TrainedModel]


class ExperimentDetail(ExperimentLine):
    baseline: Link | None
    training: list[ExperimentRun]
    other: list[RunLine]


class ExperimentEdit(BaseModel):
    title: str | None = None
    question: str | None = None
    conclusion: str | None = None
    baseline: str | None = None


class Evaluation(BaseModel):
    id: str
    title: str
    book: str | None
    purpose: str | None
    results: list[ResultLine]


class Series(BaseModel):
    part: str
    metric: str
    axis: str
    points: list[tuple[float, float]]


class RunDetail(RunLine):
    started: float | None
    source_commit: str | None
    config: str | None
    path: str | None
    models: list[TrainedModel]
    evaluation: Evaluation | None
    curves: list[Link]      # id: the metric, name: the part; the points come separately


class Status(BaseModel):
    version: str
    models: int
    games: int
    runs: int
    active: list[RunLine]
    synced: float | None
    sync_error: str | None
