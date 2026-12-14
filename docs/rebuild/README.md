# Rebuild

This repository is a full copy of `Ji-Hua/boardgame-ai-arena` (copied at `8d2389d`, 2026-12-13). Everything is rebuilt
here; the original repository and the running system stay as they are. When the new system is good enough it takes over,
and after that has proved itself the result returns to GitHub as one pull request.

## Rules

- The old data root `/home/jihua/quoridor-data` is read only. New data goes to `/home/jihua/quoridor-next-data`.
- The old services refuse to start from this copy (`QUORIDOR_LEGACY_OK`). Remotes: `origin` is the private Gitea, `github`
  is fetch only, for merging research changes.
- The owner is asked first before: using the Training machine, changing the old system, switching over, the final PR.
- Rules of the game, paths and search stay in the Rust engine (`AGENTS.md`).
- The final pull request keeps the history (merge commit, no squash): runs record the commit they used.

## Design

- One SQLite database (`server/schema.sql`) is the only record. Weights, training data and logs stay files, referenced by
  path and SHA-256.
- A *player* is a way of choosing moves (model, search, simulations). The same behaviour is the same player under any name.
- An identical game between the same players counts once. Win rates carry a 95 % interval computed over openings.
- Opening books have a purpose: `daily` for choosing between models, `acceptance` for final checks only. The first daily
  book (the side experiments' 700 generated openings) holds 544 different positions; repeated ones count once.
- One server process and one website with five pages: home, experiments, models, review, play.

## Ready to switch when

1. These questions are each answered on one page: which model is strongest with and without search, and how often does it
   beat D2 and D3; did the last experiment help; where was this game lost; repeat a run with one setting changed.
2. Pages open within one second, also while Training is fully loaded.
3. Models, games and runs match the old system, with every difference explained (`python -m server.check`).
4. Training and evaluation through the new system are as strong as before, within the error.

The final PR follows after a week of use without going back to the old site.

## Order

| Step | New | Then removed here | State |
|---|---|---|---|
| 0 | separate copy, database, import | | done |
| 1 | models page | ladder, models | sketch for the owner |
| 2 | experiments page with curves | projects, experiments, training, jobs pages | |
| 3 | review page | replay, lab | |
| 4 | home and play | old website and its services | |
| 5 | running jobs and evaluations | old job service, MLflow | |
| 6 | training code | old training code | |

## Import

```sh
server/legacy_tools/fetch.sh      # snapshots of the old API and the side experiments (reads Training)
python -m server.load             # rebuilds the database, about 25 s
python -m server.check            # compares it with the old system
```

Not imported: 3,200 games of one-off decision rules (listed in `import_notes`). Metrics and curves follow with step 2.
