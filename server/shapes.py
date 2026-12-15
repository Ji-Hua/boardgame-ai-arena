"""The shapes of every API answer. The website's types are generated from these (``npm run api-types``)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Verdict = Literal['better', 'worse', 'equivalent', 'unclear']  # equivalent: the whole interval is within the margin of server/compare.py
Set = Literal['daily', 'acceptance', 'retired']  # what a book of openings is for: choosing models, the final test, no longer used


class Link(BaseModel):
    id: str
    name: str


class Rate(BaseModel):
    """A share of won points (a draw counts half) with the half-width of its 95 % interval. games: different ones; played: all that
    were recorded, including the identical games of deterministic players."""
    rate: float
    error: float | None
    games: int
    played: int
    openings: int


class SetRate(BaseModel):
    """A result on one kind of openings."""
    opponent: Literal['D2', 'D3']
    purpose: Set
    value: Rate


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
    sets: list[SetRate]


class Difference(BaseModel):
    """a minus b against one opponent. paired: measured on the openings both have played. The interval covers the luck of the
    games, not that of the training."""
    opponent: Literal['D2', 'D3']
    search: str | None
    simulations: int | None
    difference: float
    error: float
    openings: int
    paired: bool
    verdict: Verdict


class Recipe(BaseModel):
    """Stored as JSON by server/record.py, with a model's SHA-256 where an answer has a Link. A field nobody knows here is an error."""
    model_config = ConfigDict(extra='forbid')


class Search(Recipe):
    algorithm: Literal['puct', 'gumbel']
    simulations: int
    c_puct: float | None = None
    max_depth: int | None = None
    root_noise: float | None = None
    considered: int | None = None     # Gumbel: moves looked at in the root
    mirror: bool | None = None        # the mean of the position and its mirror image


class Who(Recipe):
    """Somebody who plays or teaches: a model, possibly with a search and another model's value, or a fixed program."""
    name: str | None = None
    model: Link | None = None
    value: Link | None = None
    share: float | None = None        # of the games
    searches: list[Search] = []


class DataRecipe(Recipe):
    kind: Literal['self-play', 'games', 'while learning']
    players: list[Who] = []
    opponents: list[Who] = []
    teachers: list[Who] = []
    labels: list[str] = []            # what is kept for each position: move, visits, search value, outcome, td
    random_start: int | None = None   # up to this many random moves before the game counts
    start_share: float | None = None  # of the games that begin somewhere else
    start_from: str | None = None
    random_moves: float | None = None
    random_moves_end: float | None = None
    sampled_moves: int | None = None  # the first moves are drawn in proportion to the search's visits
    max_moves: int | None = None
    schedule: bool | None = None      # the opponents changed during the run
    excluded: str | None = None


class Dataset(BaseModel):
    id: str
    name: str
    run: Link | None
    games: int | None
    positions: int | None
    seconds: float | None
    created: float | None
    weight: float
    recipe: DataRecipe


class Variant(Recipe):
    name: str
    changes: dict


class TrainingRecipe(Recipe):
    method: Literal['dqn', 'ppo', 'imitation', 'dagger', 'value', 'distillation', 'self-play']
    start: Literal['random', 'model', 'convolutions']
    parent: Link | None = None
    teacher: Who | None = None
    trains: Literal['policy', 'value', 'both', 'q']
    targets: list[str] = []
    loss: str | None = None
    optimizer: str | None = None
    lr: list[float] = []
    schedule: str | None = None
    batch: int | None = None
    epochs: int | None = None
    updates: int | None = None
    weight_decay: float | None = None
    discount: float | None = None
    reward: str | None = None
    value_weight: float | None = None
    average: float | None = None      # the weights are a moving average with this factor
    reflections: bool | None = None
    seed: int | None = None
    kept: str | None = None
    focus: str | None = None
    variants: list[Variant] = []


class TrainingCost(Recipe):
    seconds: float | None = None             # learning only, where the record separates it from playing
    gpu_seconds: float | None = None
    gpu_search_seconds: float | None = None
    students: int | None = None              # models that share these numbers
    seconds_per_epoch: float | None = None
    positions_per_second: float | None = None


class Training(BaseModel):
    recipe: TrainingRecipe
    cost: TrainingCost
    data: list[Dataset]


class Test(BaseModel):
    """before: the model it started from, measured the same way."""
    model: Link
    dataset: str
    metric: str
    value: float
    before: float | None
    positions: int | None


class Timing(BaseModel):
    search: str
    simulations: int
    ms: float
    setup: str


class Layer(BaseModel):
    kind: str
    text: str
    parameters: int


class Network(BaseModel):
    key: str
    title: str
    family: Literal['mlp', 'cnn', 'residual']
    planes: int | None
    inputs: int | None
    layers: list[Layer]
    parameters: int
    timings: list[Timing]


class NetworkUse(Network):
    models: list[Link]


class Progress(BaseModel):
    done: float
    total: float | None
    unit: str
    per_second: float | None
    updated: float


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
    overlap: int                     # positions that are in the openings for daily use and in those for acceptance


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
    started: float | None
    finished: float | None
    experiment: Link | None
    progress: Progress | None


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
    network: Network | None
    training: Training | None
    tests: list[Test]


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
    incomplete: int                  # runs without an outcome, a configuration or, if a training succeeded, a recipe
    models: int
    latest: float | None
    best: RankedPlayer | None


class ExperimentRun(RunLine):
    models: list[TrainedModel]
    training: Training | None


class ExperimentDetail(ExperimentLine):
    baseline: Link | None
    texts: dict[str, str | None]     # title, question and conclusion as stored, each also with _en: what an edit starts from
    training: list[ExperimentRun]
    other: list[RunLine]
    networks: list[NetworkUse]
    tests: list[Test]


class ExperimentEdit(BaseModel):
    """Texts in Chinese and, with _en, in English."""
    title: str | None = None
    question: str | None = None
    conclusion: str | None = None
    baseline: str | None = None
    title_en: str | None = None
    question_en: str | None = None
    conclusion_en: str | None = None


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
    source_commit: str | None
    config: str | None
    path: str | None
    models: list[TrainedModel]
    evaluation: Evaluation | None
    curves: list[Link]      # id: the metric, name: the part; the points come separately
    training: Training | None
    networks: list[NetworkUse]
    tests: list[Test]


class Source(BaseModel):
    """Where a model got something from. card: the box in the tree."""
    card: str
    name: str
    relation: Literal['weights', 'teacher', 'player']


class TreeResult(BaseModel):
    search: str | None
    simulations: int | None
    elo: float | None
    error: float | None
    ms: float | None                 # for one move
    d2: Rate | None
    d3: Rate | None
    sets: list[SetRate]


class Reason(BaseModel):
    """Why the results say that nothing more came of a model."""
    kind: Literal['sibling', 'parent']
    against: str
    difference: float


class TreeCard(BaseModel):
    """One box of the model tree: a model, with its variants, or a run whose model was not kept."""
    id: str
    title: str
    model: ModelLine | None
    run: Link | None
    route: str
    when: float
    parent: str | None
    relation: Literal['weights', 'teacher'] | None
    sources: list[Source]
    comparison: str | None           # the key of the comparison the card belongs to
    comparison_title: str | None     # its name in the language of the answer
    trains: str | None
    results: list[TreeResult]
    greedy: Test | None
    fate: Literal['kept', 'dropped', 'open', 'untested']
    reason: Reason | None            # None: a person decided, or there is nothing to explain
    marks: list[str]                 # best-direct, best-search, first-d3, biggest-step, goal:<id>
    mark: str | None
    note: str | None
    texts: dict[str, str | None]     # title, note and mark as stored, each also with _en: what an edit starts from
    also: list[Link]


class CardEdit(BaseModel):
    """Texts in Chinese and, with _en, in English."""
    title: str | None = None
    note: str | None = None
    mark: str | None = None
    title_en: str | None = None
    note_en: str | None = None
    mark_en: str | None = None
    fate: Literal['kept', 'dropped'] | None = None


class Route(BaseModel):
    id: str
    title: str
    about: str


class Changed(BaseModel):
    """Something that two trainings do differently. before, after: None where the name says enough; data: what was left out and what was added."""
    what: str
    before: str | None = None
    after: str | None = None


class Evidence(Difference):
    """One model of a branch against the baseline. verdict: with the number of models of the branch taken into account."""
    card: str
    against: str
    sets: list[Set]
    changes: list[Changed] | None    # None: one of the two trainings was not recorded


class Branch(BaseModel):
    """One question of the model tree: the cards of a controlled comparison, or a card that stands alone."""
    id: str
    title: str
    route: str
    cards: list[str]
    when: float                      # when its newest model was trained
    experiments: list[Link]          # whatever its models and runs belong to; an experiment has many branches as well
    verdict: Literal['improved', 'degraded', 'equivalent', 'unclear', 'untested']
    stated: bool                     # said by a person or a report, not decided by the games
    decision: Literal['adopted', 'stopped', 'open']
    decided: bool                    # said by a person; otherwise it follows from what was trained afterwards
    evidence: list[Evidence]         # every model that could be compared, the best first
    conclusion: str | None
    texts: dict[str, str | None]     # the conclusion as stored, also with _en: what an edit starts from


class BranchEdit(BaseModel):
    verdict: Literal['improved', 'degraded', 'equivalent', 'unclear', 'untested'] | None = None
    decision: Literal['adopted', 'stopped', 'open'] | None = None
    conclusion: str | None = None
    conclusion_en: str | None = None


class Cell(BaseModel):
    """difference: to the baseline."""
    model: str
    rate: Rate | None
    sets: list[SetRate]
    difference: Difference | None


class Protocol(BaseModel):
    """One way of playing against one opponent."""
    opponent: Literal['D2', 'D3']
    search: str | None
    simulations: int | None
    cells: list[Cell]


class SeedModel(BaseModel):
    model: Link
    seed: int
    rate: Rate                       # without search against Minimax D2


class SeedGroup(BaseModel):
    """Trainings that differ in nothing but the random seed."""
    network: str
    models: list[SeedModel]


class Comparison(BaseModel):
    models: list[ModelDetail]
    base: str
    protocols: list[Protocol]
    seeds: list[SeedGroup]



class GoalHit(BaseModel):
    """How one way of playing one model did on the goal's openings."""
    card: str                        # its box in the model tree
    model: Link
    player: str
    search: str | None
    simulations: int | None
    wins: float
    games: int
    rate: float
    low: float                       # lower end of the 95 % (Wilson) interval
    ms: float | None                 # time per move, one thread
    when: float                      # when the model was trained


class Goal(BaseModel):
    """A line of strength the project aims at, and where in the tree it was first crossed."""
    id: str
    title: str
    about: str
    opponent: str
    book: str
    line: float
    limit: float | None              # ms per move allowed (the opponent's own), for a goal in equal time
    first: GoalHit | None            # the earliest model that crossed the line
    best: GoalHit | None             # the strongest result so far, crossed or not
    reached: int                     # boxes of the tree that crossed it


class Tree(BaseModel):
    routes: list[Route]
    cards: list[TreeCard]
    branches: list[Branch]
    opponents: list['FixedPoint']
    main: list[str]                  # from the strongest model back to where its line began
    seeds: list[SeedGroup]           # how much is luck of the training
    goals: list[Goal]


class Point(BaseModel):
    """One rated way of playing one model, with everything it can be drawn against."""
    model: Link
    card: str
    route: str
    network: str | None
    search: str | None
    simulations: int | None
    elo: float
    error: float | None
    parameters: int | None
    positions: int | None            # it learned from
    seconds: float | None            # of learning
    ms: float | None                 # for one move


class FixedPoint(BaseModel):
    name: str
    elo: float
    ms: float | None


class Points(BaseModel):
    points: list[Point]
    opponents: list[FixedPoint]      # Minimax and the other programs that never change
    setup: str | None                # how the time for one move was measured


class Machine(BaseModel):
    """How busy the training machine is, in percent; None: the monitoring does not say."""
    gpu: float | None
    gpu_memory: float | None
    cpu: float | None
    memory: float | None


class Status(BaseModel):
    version: str
    models: int
    games: int
    runs: int
    active: list[RunLine]
    synced: float | None
    sync_error: str | None

class JobRange(BaseModel):
    low: float
    high: float


class JobEntry(BaseModel):
    """One kind of run the controller can start."""
    id: str
    title: str
    about: str | None
    kind: str  # train, evaluate, collect
    gpu: bool
    format: Literal['json', 'yaml']
    templates: list[str]  # configuration files kept with the code
    follow_ups: bool  # whether steps can follow a success
    cpus: float
    memory_gb: float
    timeout_h: float


class JobOptions(BaseModel):
    writes: bool  # whether the controller accepts changes at all
    source: str | None  # the commit new runs take their code from
    gpu: str | None
    cpu_runs: int | None  # how many runs without GPU go at once
    ranges: dict[str, JobRange]
    entries: list[JobEntry]


class JobDraft(BaseModel):
    """What a run is started with."""
    model_config = ConfigDict(extra='forbid')
    entry: str = Field(max_length=80)
    name: str = Field(max_length=80)
    experiment: str | None = Field(default=None, max_length=80)
    config: str = Field(max_length=200_000)
    format: Literal['json', 'yaml'] = 'json'
    cpus: float
    memory_gb: float
    timeout_h: float
    on_success: list[str] = Field(default=[], max_length=5)
    priority: int = Field(default=0, ge=-10, le=10)


class JobStart(JobDraft):
    token: str = Field(max_length=200)


class JobCancel(BaseModel):
    model_config = ConfigDict(extra='forbid')
    token: str = Field(max_length=200)


class JobStarted(BaseModel):
    id: str
    known: bool  # whether the run is already in the records, so that its page can be opened


class JobLog(BaseModel):
    text: str


class PlayerLine(BaseModel):
    id: int
    name: str
    kind: Literal['model', 'minimax', 'greedy', 'random']
    model: str | None
    search: str | None
    simulations: int | None
    elo: float | None
    games: int


class GamePlayer(BaseModel):
    """id None: a person, or a player without any other game."""
    id: int | None
    name: str
    model: str | None


class GameLine(BaseModel):
    """outcome: from the side of the model or player the list is about. worst: the ply of the loser's biggest mistake, once the game is reviewed."""
    id: str
    players: list[GamePlayer]
    winner: int
    ending: str
    plies: int
    opening: int | None
    evaluation: Link | None
    played: float | None
    outcome: Literal['win', 'draw', 'loss'] | None
    reviewed: bool
    worst: int | None


class GameList(BaseModel):
    games: list[GameLine]
    total: int
    counts: dict[str, int]
    page: int
    pages: int


class Position(BaseModel):
    """Squares and walls are the numbers of the moves that lead there (server/play/rules.py)."""
    turn: Literal[1, 2]
    pawns: list[int]
    walls: list[int]
    stock: list[int]
    paths: list[int | None]


class Game(BaseModel):
    """opening: how many of the moves the opening book prescribed."""
    id: str
    players: list[GamePlayer]
    winner: int
    ending: str
    opening: int
    book: str | None
    evaluation: Link | None
    played: float | None
    moves: list[int]


class Judge(BaseModel):
    """Who reviews the games: PUCT with this many simulations, and more (deep) where the chance to win fell."""
    model: str
    name: str
    simulations: int
    deep: int


class GameDetail(Game):
    positions: list[Position]        # before the first move and after every move
    judge: Judge
    references: list[GamePlayer]     # fixed programs that can be asked about a position as well
    mistake: float
    blunder: float


class Candidate(BaseModel):
    """rank: from 1 in the order of preference. See Thought in server/play/think.py."""
    move: int
    rank: int
    share: float | None
    win: float | None
    score: float | None


class Judged(BaseModel):
    """chance: player 1's chance to win. rank and loss belong to the move that was played here; loss: the chance after the best
    other move minus the chance after this one."""
    ply: int
    chance: float
    simulations: int
    moves: list[Candidate]
    rank: int | None
    loss: float | None


class Play(BaseModel):
    """How well one side played, by the judge. loss: chance lost per move; agreement: share of moves the judge would play too."""
    moves: int
    loss: float
    agreement: float
    mistakes: int
    blunders: int


class Defeat(BaseModel):
    """Where the loser lost the game. worst: the ply of its biggest mistake, None if no single move was one. behind: after so many
    moves its chance was below one half for good, None if it always was. start: its chance after the opening."""
    player: Literal[1, 2]
    worst: int | None
    behind: int | None
    start: float


class Review(BaseModel):
    complete: bool                   # False: only the first look, the doubtful positions are not searched deeper yet
    positions: list[Judged]
    sides: list[Play]
    defeat: Defeat | None            # None: a draw


class Thoughts(BaseModel):
    """kind: what the numbers are. policy: share only; puct, gumbel: share and win; q, steps: score."""
    player: Link
    kind: Literal['policy', 'puct', 'gumbel', 'q', 'steps']
    value: float | None
    moves: list[Candidate]
    rank: int | None


class Opponent(BaseModel):
    """A recorded player that a person can play against; it answers as it plays in the evaluations. elo: None without rated games."""
    id: int
    name: str
    kind: Literal['model', 'minimax', 'greedy']
    model: str | None
    search: str | None
    simulations: int | None
    elo: float | None


class MatchStart(BaseModel):
    opponent: int
    seat: Literal[1, 2]  # the person's side; 1 moves first


class MatchMove(BaseModel):
    ply: int = Field(ge=0)  # how many moves the person has seen; a move on an older position is refused
    move: int = Field(ge=0, le=208)


class Match(BaseModel):
    """A game of a person on this website. legal: the person's moves now, empty while the opponent is to move or the game is over.
    before: the position before the last move. value: the opponent's own chance to win after its last move. ending None: still going."""
    id: str
    opponent: GamePlayer
    seat: Literal[1, 2]
    moves: list[int]
    position: Position
    before: Position | None
    legal: list[int]
    winner: int
    ending: Literal['goal', 'resigned', 'ply_limit'] | None
    takebacks: int
    value: float | None
    created: float


class Bar(BaseModel):
    """One measured value of a chart, with its interval where it has one."""
    label: str
    group: str | None = None         # bars of the same label side by side, one for each group
    note: str | None = None
    value: float
    low: float | None = None
    high: float | None = None
    wins: float | None = None
    games: int | None = None
    detail: str | None = None
    link: Link | None = None         # the run or model it was measured on


class Line(BaseModel):
    label: str
    points: list[list[float]]        # [x, value]
    link: Link | None = None


class Chart(BaseModel):
    """A small chart that answers one question."""
    title: str
    unit: Literal['rate', 'elo', 'ms', 'count']
    bars: list[Bar]
    lines: list[Line]
    reference: float | None = None   # a line to read against, such as 50 %
    marks: list[Bar] = []            # fixed values drawn as lines, such as the rating of Random
    axis: str | None = None          # what the x of the lines counts
    source: str


class Choice(BaseModel):
    """Something on the roadmap to choose: a model by name or a direction by id."""
    model: str | None = None
    direction: str | None = None


class Fact(BaseModel):
    """label: value. when: a moment the page writes out; link: a page of the site; choose: something on the map."""
    label: str
    value: str
    when: float | None = None
    link: str | None = None
    choose: Choice | None = None


class Entry(BaseModel):
    text: str
    when: float | None = None
    link: str | None = None
    choose: Choice | None = None
    tone: Literal['good', 'bad', 'soft'] | None = None


class Table(BaseModel):
    columns: list[str]
    numeric: list[bool]              # for each column: whether its values are numbers, set to the right
    rows: list[list[Entry]]


class Section(BaseModel):
    """A part of a sheet that answers one question: with facts, a note, charts or a table."""
    title: str
    note: str | None = None
    facts: list[Fact] = []
    charts: list['Chart'] = []
    table: Table | None = None
    links: list[Fact] = []           # further pages, after the rest


class Sheet(BaseModel):
    """Everything about a model or a direction, by one template for each kind."""
    kind: Literal['model', 'direction']
    title: str
    verdict: Literal['works', 'dead', 'open'] | None
    summary: str
    sections: list[Section]


class MapModel(BaseModel):
    """A node of the roadmap. replaced: a direction from it led to a better model. title: of its card in the tree."""
    sha256: str
    name: str
    title: str
    family: str | None
    elo: float | None                # played directly
    search: str | None               # its best rated search, where it has one
    search_elo: float | None
    stage: int
    replaced: bool


class MapDirection(BaseModel):
    """A branch of the roadmap: a direction of experiment from one model, to the model it led to."""
    id: str
    source: str | None
    target: str | None
    title: str
    verdict: Literal['works', 'dead', 'open']
    summary: str


class Stage(BaseModel):
    name: str
    start: float | None              # when its first and last model were trained
    end: float | None


class Level(BaseModel):
    """A fixed opponent's Elo on the unified ladder: a height line on the roadmap."""
    name: str
    elo: float


class Roadmap(BaseModel):
    stages: list[Stage]
    levels: list[Level]
    models: list[MapModel]
    directions: list[MapDirection]


