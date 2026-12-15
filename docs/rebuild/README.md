# Rebuild

The website was rebuilt in a separate copy of this repository (copied at `8d2389d`, 2026-12-13) and returned to `main`
on 2026-12-15 as one pull request: there is one repository again. The rebuilt website (`server/`, `web/`, port 8890 on
Dev) shows experiments, models and games and lets a person play. Creating and running jobs and the training code are
still the old system's (steps 5 and 6 below); its services keep running from the images they were released with, and the
new website reads their records.

## Rules

- The old data root `/home/jihua/quoridor-data` is read only. New data goes to `/home/jihua/quoridor-next-data`.
- The old website (port 8790) can no longer be built from `main`: its source is gone. The Job controller can still be
  released (`deploy/RELEASE.md`), with the platform and gateway images left as they are.
- The owner is asked first before: using the Training machine, stopping or changing the old services.
- Rules of the game, paths and search stay in the Rust engine (`AGENTS.md`).
- Pull requests are merged with a merge commit, never squashed: runs record the commit they used.

## Home is the roadmap

Settled with the owner on 2026-12-14, after the plan in the next section was written; where the two differ, this wins.

- Home is one picture, a tech tree that grows up from the ground: a **node** is a model, a **branch** is a direction of
  experiment. A direction that worked grows a new model; one that led nowhere ends in ✕. The tree carries names and Elo
  and no other text; icons and colours carry the meaning. It is a table of contents, not a book.
- Height is Elo without search, in order, with the spacing compressed; horizontal lines mark the fixed opponents.
- Choosing a node or a branch opens one panel that gathers what the records say about it: facts, and one or two
  sentences of summary. Never a story, and never the reasoning of the person who did the analysis.
- One template for every model and one for every direction. One small chart answers one question.
- The other pages stay ordinary pages; the tree is the way into them.

The structure is in `server/roadmap.py` (directions point at branches of the model tree, models are named by
`models.name`), the two templates in `server/views/roadmap.py`, the picture in `web/src/ui/Map.tsx`.

## The tree is the website

The whole website tells one story: which experiments were done, which lines of work they tested, which models came out,
how good those models are and how they are related. The model tree holds that story. It is not one page among others but
the one model of the data: every page, every number, every conclusion and every chart is a slice of the tree along one
dimension, and answers one question about it. Whatever answers no question about the tree goes, or sits below as detail.

The tree:

- a **node** is a model (a card: the checkpoints, learning rates and seeds of one training share it);
- an **edge** says where a model came from: the weights it kept, or the teacher and players of the data it learned from;
- a **branch** is one question, "did this change help?": a baseline and the models that try to beat it, with a verdict;
- a **line of work** (route) is a direction, such as behavior cloning, search distillation or large networks;
- an **experiment** is what was done to grow one or more branches;
- a **goal** is a line of strength, such as "without search at least 70 % against Minimax D2 on the acceptance book";
  the tree says at which node it was first reached.

| Question about the tree | Slice | Where |
|---|---|---|
| Where is the tree now: the strongest node, the goals, the branches still open, what is growing? | its front | home |
| How did we get here? | the main line over time | strength over time |
| Which lines of work were tried, and where did each end? | lines of work | the tree |
| Did this change help? | one branch: edges from the baseline, with difference and interval | branch |
| What did this experiment grow? | a part of the tree | experiment |
| Where does this model come from, what changed, how strong is it, what was built on it? | one node with its neighbours | model |
| How was this edge trained? | the making of one edge | run (curves, settings) |
| What did each step cost? | nodes and edges in strength × cost | scatter plot |
| Where is this node strong or weak, and why does it lose? | the games of one node | review |
| How does it feel to play it? | one node | play |

Rules that follow:

1. **One answer everywhere.** One measure of strength per question, the same on every page: Elo on the unified ladder for
   "how strong", the paired difference against the same opponent on the same openings for "did it help", and the win rate on
   the acceptance book for a goal. "The strongest model" is one model, the same on every page. A result that exists but is
   not imported is a bug of the import, not a different truth.
2. **Every view says where it is in the tree**: line of work › experiment › branch › model, each a link to that place in
   the tree.
3. **One selection.** The chosen node, branch or experiment is part of the address and stays chosen when the view changes:
   tree, list, scatter plot and strength over time show the same thing highlighted.
4. **Every chart draws the tree.** Points are joined by their edges, an edge shows the gain it brought, and the main line
   stands out. A ranking shows where each model sits in the tree.
5. **One name per thing.** A model is called by its card title (N4 · ResNet 20×192) with its recorded name (w8big) beside
   it; an experiment by its title, its id only as detail.
6. **A branch states its question** in words ("Does data set N1 help?"), not only its date and label.
7. **Bookkeeping is detail.** Missing records, settings and raw curves support an answer; they are never the headline.

### Plan

| Step | What | Fixes | State |
|---|---|---|---|
| T1 | Import every side result: the w8big games on the development, final-test and acceptance openings; the final-test openings as their own acceptance book. Goals as records, with the node that first reached each. | home, ranking and tree name different strongest models; N4 says "unclear" while the report says +3 points; goal 1 appears nowhere | done; the side results still come only when `server/legacy/fetch.sh` is run |
| T2 | One lineage: the model page takes its sources and descendants from the tree's edges, teachers and data included. Cards say what their numbers are compared with. Branches state their question. | the model page of w8big says "no source, nothing built on it" | lineage done; branch questions and what card numbers compare with open |
| T3 | One selection across tree, list, scatter plot and strength over time; the place in the tree on every page. | choosing a node in one view is lost in the next | tree, scatter plot, model page and ranking done; strength over time open |
| T4 | Scatter plot as a slice: edges with their gain, the main line, the chosen branch; a point tells its card, experiment, branch, what changed and the gain; time as an axis. | no relation to the tree, no information about the models | done |
| T5 | Ranking as a slice: card names, line of work, branch and parent of every model; group by line of work or branch. | a flat list of raw names | place in the tree done; grouping open |
| T6 | Home as the front of the tree: goals and where they were reached, the strongest node, the latest branches and their verdicts, the open branches, what is running. | two tiles and four links | done |
| T7 | Experiment page: the part of the tree and its branches first; data, network and search settings below as detail. Experiments overview: bookkeeping tiles move below. | bookkeeping as headline | overview done; experiment page open |
| T8 | Review by question: the games of a node, its losses first, and the comparison with the node it came from. | 250,000 games in the order of their numbers | open |

## Design

- One SQLite database is the only record. Weights, training data and logs stay files, referenced by path and SHA-256.
- A *player* is a way of choosing moves (model, search, simulations). The same behaviour is the same player under any name.
- An identical game between the same players counts once. Win rates carry a 95 % interval computed over openings. A result
  always says how many different games (`games`), recorded games (`played`) and openings it rests on.
- Opening books have a purpose: `daily` for choosing between models, `acceptance` for final checks only. The first daily
  book (the side experiments' 700 generated openings) holds 544 different positions; repeated ones count once. Results are
  kept per purpose as well (scope `set:daily`, ...), and the pages show which of D2 / D3 × daily / acceptance is missing.
  214 positions are in daily and acceptance books alike, so the acceptance results are not fully independent.
- "Better", "worse", "equivalent" or "cannot tell" is decided by one rule (`server/compare.py`) on every page: against the
  same fixed opponent, opening by opening where that is more precise. Equivalent means that the whole interval lies within
  ±3 points; no clear difference alone is not evidence for that. When several models answer one question, each has to be
  that much clearer (Bonferroni). The intervals cover the luck of the games only: trainings that differ in nothing but the
  seed (`origins.seeds`) are 1 to 3 points apart, as much as the interval of one result over 544 openings. A model is compared with its experiment's baseline, or else
  with the model it started from.
- An experiment, a training and a model answer six questions in a fixed order: where the data comes from, what the model
  is, how it was trained, how the training went, what came out, what is happening now. Each answer is a tile on top of the page and a numbered section below it.
  They are recorded as a
  *recipe* (words and numbers, `Recipe` in `server/shapes.py`); a word the shapes do not know is an error, not a guess.
- The model tree shows only recorded relations. A model hangs on the one whose weights it kept, or else on the teacher of
  its newest data. Checkpoints, learning rates and seeds of one training share a card.
- A card is crossed out when nothing was built on it and either another model of the same comparison is clearly better or
  it is not better than the model it came from, both judged by the rule above; a new value head only by play with search.
  A person can overrule this. Untested is not dropped. Titles, notes and marks are stored (`cards`), as are
  the questions and conclusions of the experiments. The import keeps its own texts up to date and never touches one that
  a person has edited (`edited`).
- A *branch* of the tree is one comparison, or a card that stands alone. Experiments and branches are many to many, and
  the link is never stored: a branch belongs to the experiments of its models and of the runs that trained them.
- What the games say about a branch and what was decided about it are two things. The verdict is improved when one of its
  models is clearly better than the baseline by the rule above, degraded when all are clearly worse, equivalent when all
  are, untested without comparable games, and unclear otherwise. The decision is adopted when later work used its models or
  one of them is the best, stopped when the work went on without it, and open when nothing came after it. The baseline is
  stored (`branches`), or else it is the model each one came from. A verdict from a report or a person goes before the
  computed one, a decision of a person before the inferred one, and the page says which of the two it is.
- A conclusion shows everything it rests on without pointing at it: baseline, what was changed, difference, interval,
  number of openings, way of playing, kind of openings, and what was not tested. Two trainings are compared recipe by
  recipe (`origins.changed`); with more than one change the page says that the difference has no single cause.
- Up to five models can be compared side by side (`/models?view=compare`): settings, results under the same way of
  playing, seeds and cost, all against a baseline that can be changed.
- In the curves a run keeps its colour until it is taken out. Every curve says what it was measured on (`split` in
  `text.ts`, after the training programs).
- The website is in Chinese and in English, switched at the top right; both say exactly the same. Every text of the website
  is written as a pair, `t('首页', 'Home')` (`web/src/lang.ts`); the choice is kept in the browser and the page is loaded
  again. The service answers in the language of the header `X-Lang` (`server/lang.py`): texts in the database have an English
  column next to the Chinese one (`title_en`, ...; English empty: the Chinese is shown), and the import takes the English of
  its own texts from `legacy/english.py`. A person edits both languages at once.
- The website uses the technical terms of the field (行为克隆, 监督目标, 访问次数分布, Top-1 一致率), never a paraphrase in
  everyday words. All of them stand in the dictionaries at the top of `ui/origins.tsx` and in `text.ts`, with their English terms (behavior cloning, supervised target, visit-count distribution, top-1 agreement).
- A network is described layer by layer only if its layers add up to the recorded number of parameters.
- A game is reviewed by one fixed strong player, the *judge* (`server/play/review.py`): PUCT 400 on every position, then PUCT
  1600 wherever the chance to win jumps, until no jump is left that was not searched deeply. Without the second look a model
  that is its own judge would never make a mistake. What a move lost is the chance after the best other move minus the chance
  after the move itself, the latter from the search of the next position; from 10 points on it is a mistake, from 20 a
  serious one. The page names the loser's biggest mistake and the move after which its chance stayed below one half.
- The judge is not perfect: against a player that is stronger than it, its verdict is only a hint, and the page says so.
- Any recorded player can be asked what it thinks of a position. It answers as it plays, with its own network and search.
- A person can play against any recorded player whose choices can be repeated and whose files are here; it answers with the
  same code as on the review page, so exactly as it played in the evaluations. A game (`matches`) is stored after every move,
  so the page can be closed and opened again; a move made on a position that is no longer the newest is refused. Taking back
  a move is allowed and counted. Games on this page are never rated; they appear with the old site's games under review.
- A run is started from the website (`/runs/new`): from one kind of run and its example, from an earlier run with a change
  (the page lists what differs before it is sent), or from a model, to rate it on the ladder. A run that is queued or
  going can be stopped, and what it printed can be read. For now `server/jobs.py` only asks the old Job controller, which
  checks and decides; its refusals are shown in its own words. The controller wants the platform token for every change:
  the visitor types it, the browser keeps it, the server hands it on and never stores it.
- One server process and one website with five pages: home, experiments, models, review, play.

### Where things are

| Part | Job |
|---|---|
| `server/migrations/` | the tables; numbered files, applied once and never edited afterwards |
| `server/db.py` | opening the database, migrations, transactions, one snapshot a day (7 kept) |
| `server/record.py` | the only code that writes records: the import, the website and later the training worker use it |
| `server/networks.py` | the layers of a network, worked out from what is kept with a model |
| `server/play/` | playing strength: `rules.py` positions and moves by the Rust engine, `nets.py` every network from its file alone, `think.py` what a player thinks of a position, `review.py` the judge, `worker.py` the processes that compute |
| `server/machine.py` | how busy the training machine is, from the monitoring |
| `server/rating.py` | everything computed from games: results, ratings, scores per opening |
| `server/views/`, `server/shapes.py` | what the pages show, and the exact shape of every answer; `views/matches.py` the games of the play page |
| `server/app.py` | the web addresses; serves the built website too |
| `server/legacy/` | everything that knows the old system; removed as a whole after the switch |
| `web/` | the website. A page is a file in `src/pages/` with a `loader` (its data) and a `Component`; the address holds its state. `src/ui/origins.tsx`: the six questions; `layout.ts`: where the boxes and lines of the model tree go, for the whole or a part of it; `branches.tsx`: branches, their routes and verdicts; `Board.tsx`, `Track.tsx`, `moves.ts`: the board (also to play on), the charts over the moves of a game and the names of moves |
| `deploy/lab/` | the container on Dev, port 8890 |

A changed answer shape: edit `server/shapes.py`, run `python -m server.openapi` and `npm run api-types --workspace web`;
the website then no longer compiles where it does not fit.

The server needs the engine and PyTorch in its environment as well:

```sh
uv pip install --python .venv/bin/python maturin==1.9.6
uv pip install --python .venv/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
(cd engine && VIRTUAL_ENV=$PWD/../.venv ../.venv/bin/maturin develop --uv --release)   # again after a change in engine/
```

`server/play` was compared with the old code on 2026-12-13: all 213 models gave the same outputs on 12 positions (relative
difference at most 4e-6), 77 the same PUCT trees, Minimax and Greedy the same moves; and every player without search or with
PUCT that was checked chose the moves it had really played. Gumbel players agreed in about three of four moves, because
their evaluations added random noise to the root.

### Release

```sh
deploy/lab/release.sh             # builds the committed HEAD and starts it; keeps the version before it
deploy/lab/release.sh 1a2b3c4     # goes back to that version
```

The old data root is mounted read only. While both systems run, the server copies new jobs, models, curves and games
from the old one every ten minutes. Results of containers that the old system does not know (`bn-*`) come only with
`server/legacy/fetch.sh`, by hand; for the same reason the website cannot show that such a container is running.

## The old services go when

1. These questions are each answered on one page: which model is strongest with and without search, and how often does it
   beat D2 and D3; did the last experiment help; where was this game lost; repeat a run with one setting changed.
2. Pages open within one second, also while Training is fully loaded.
3. Models, games and runs match the old system, with every difference explained (`python -m server.legacy.check`).
4. Training and evaluation through the new system are as strong as before, within the error.

Until then the old entry (8790) stays up: the import reads the old API through it.

## Order

| Step | New | Then removed here | State |
|---|---|---|---|
| 0 | separate copy, database, import | | done |
| 1 | models page | ladder, models | done |
| 2 | experiments and runs with curves and settings | projects, experiments, training, arena pages | done |
| 2b | six questions per experiment and run; models as list, tree and scatter plot | | done |
| 2c | experiments as dashboard and list; branches of the tree linked with experiments, a verdict for each | | done |
| 3 | review page: games, the judge, what any player thinks | | done |
| 4 | play (home is done) | old website and its services, with replay and lab | play done; old web app, play service and game backend removed 2026-12-15, the rest as listed below |
| 4b | every view a slice of the tree (T1–T8 above) | | T1, T4, T6 done; others in part |
| 5 | creating and running jobs and evaluations; recording from containers without network | jobs pages, old job service, MLflow | 5a done 2026-12-15: runs are started, started again with a change and stopped from the website, through the old Job controller (`server/jobs.py`); running them without it is open |
| 6 | training code | old training code | |

Still here from the old website, because code of steps 5 and 6 uses it:

| Kept | Used by | Goes with |
|---|---|---|
| `training-dashboard/` (the old API) | the Job controller builds its model index with `platform_entry.py` (`apps/jobs/model_store.py`) | step 5 |
| `deploy/` except `deploy/lab/`, `scripts/start_unified_platform.sh`, `scripts/sync_gameplay_mirror.sh` | the old release, which installs the Job controller together with the old website; its files still name `apps/web` and `apps.gameplay`, which are gone, so the old website cannot be built again; the running services keep their images | step 5 |
| `agent_system/analysis/` with `decision-lab/` (the lab) | training and evaluation import its search and explanations; its tests start the lab's web entry | step 6 |
| `backend-server/backend/adapters/engine_adapter.py` | evaluation, games and training serialize positions with it | step 6 |

Not carried over: the lab's pictures of activations, weights and gradients, and the promotion panel. The latter was used
once, for a drill (`promotions.jsonl`); which model is strongest now follows from the results.

For step 5: changes are accepted only from the website's own address, which is enough for text; starting jobs needs a
fixed list of allowed host names as well.

## Import

```sh
server/legacy/fetch.sh            # snapshots of the old API and the side experiments (reads Training)
python -m server.legacy.sync      # adds what is new; 25 s on an empty database, 0.1 s when nothing changed
python -m server.legacy.check     # compares everything with the old system
```

`legacy/origins.py` reads data, method and cost of an old training from the files it left (raise its `VERSION` after a
change, then everything is read again); `legacy/cards.py` holds the titles,
notes and comparisons of the tree, the baselines and conclusions of its branches and the texts of the old experiments.

The time for one move is measured once for every kind of network, on one CPU thread of Dev, so that all are comparable:
`legacy/side_timings.py` says how. The result is `imports/timings.json`. Numbers that are almost zero count as zero there:
an Intel CPU needs up to four times as long for them, and some old weights are full of them.

Not imported: 3,200 games of one-off decision rules (listed in `import_notes`).
