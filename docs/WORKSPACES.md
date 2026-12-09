# Workspaces, runtime paths and tests

**Last verified:** 2026-12-06 (main `adcc818`). Baseline and rules: [MAIN_CONSOLIDATION.md](MAIN_CONSOLIDATION.md).
Releases: [deploy/RELEASE.md](../deploy/RELEASE.md). Backups: [BACKUP.md](BACKUP.md).

## Source checkouts

Both hosts have one formal checkout, `/home/jihua/workspace/boardgame-ai-arena` on `main`, clean. It is also
`JOBS_REPO`: the Job controller exports Job source snapshots from its git objects, so never leave it dirty.

Work happens on `codex/<topic>` branches from updated `main`, in a separate worktree
(`git worktree add ~/worktrees/<name> -b codex/<topic> origin/main`), merged by PR and then deployed as a fixed
`main` commit. Old worktrees, the 10-25 release sources and the unified-platform branch work are archived in
`~/archive/boardgame-ai-arena-20261122` (both hosts) and `~/quoridor-backups/from-dev/` (Training copy of Dev's
earlier backups and unused images).

## Runtime paths

| What | Where |
|---|---|
| Data root (Training; Dev keeps a read-only mirror, except Dev-owned `games/`) | `/home/jihua/quoridor-data` |
| Release configuration (Training compose + Dev entry) | `~/quoridor-releases/main-current` (`release.env`, compose, `manifest.json`) |
| Job controller | user unit `quoridor-jobs.service`; source snapshot `~/quoridor-runtime/releases/<commit>` |
| Python for the controller and tests (Training) | `~/quoridor-runtime/python/bin/python` |
| Node for frontend builds (Training) | `~/quoridor-runtime/node22/bin` |
| Platform write token | `~/quoridor-runtime/private/token` |
| GPU worker dependency image | `quoridor-train-gpu:d940db1` (`sha256:1c80e553…`): engine with per-square distance maps; previous `quoridor-train-gpu:39aba9c` (`sha256:9f6e5604…`) |
| Dev evidence mirror | user units `quoridor-mirror.timer` / `.service`, script in `~/quoridor-releases/main-current` |
| State backups | `~/quoridor-backups/state/<host>/`, copies under `state-remote/` on the other host |

Platform Jobs data: `jobs/jobs.sqlite` and `jobs/projects.sqlite` (records), `jobs/<id>/` (job.json, source,
stdout.log), `jobs/runs/<id>/` (run directory, research artifact root), `catalog-jobs.json`, `models/<sha>.pt` and
`models/verified.json` (verified store), `promotions.jsonl` (promotion audit log), `probes/` (versioned suites).
Only one Job controller may use a data root.

## Tests (repository root, Training)

Set `PY=~/quoridor-runtime/python/bin/python` and `PATH=~/quoridor-runtime/node22/bin:$PATH`.

- Frontend (the same four steps as CI `Unified web checks`): `npm ci`, `npm run typecheck`, `npm run test:ui`
  (vitest), `npm test --workspace apps/web` (node tests in `apps/web/tests/*.test.mjs`), `npm run build`.
- Platform backend: `PYTHONPATH=training-dashboard:.:backend-server:engine $PY -m unittest discover -s training-dashboard/backend -p "test_*.py"`.
  `training-dashboard` must come first: `test_mlflow.py` imports the local adapter `backend/mlflow.py` as `mlflow`.
  Add `ARENA_REPLAY_TEST_ROOT=/home/jihua/quoridor-data/experiments/cnn-architecture-20261021-213018/arena-v2` for the optional real-replay test.
- Gameplay: same `PYTHONPATH`, `-m unittest discover -s apps/gameplay/tests -t .`.
- Jobs, games and agent suites: `PYTHONPATH=.:backend-server:engine` (here `training-dashboard` must **not** come
  first, or `backend` resolves to the platform package and `backend.adapters` is missing):
  `$PY -m unittest discover -s apps/jobs/tests -t .`, `$PY -m unittest discover -s agent_system/games/tests -t .`,
  `$PY -m unittest agent_system.training.tests.test_jobs agent_system.evaluation.tests.test_probes`.
- Repository integration tests: `PYTHONPATH=.:backend-server:engine $PY -m pytest -q tests`.
- Training regression: `PYTHONPATH=.:backend-server:engine $PY -m pytest -q agent_system/training/tests`.
- Browser: `npm run build`, then `VERIFY_JOBS_DATA=<throwaway dir> scripts/verify_stack.sh start` (Platform 18793,
  Lab 18794, gateway 18795, Jobs 18796, gameplay 18797, all loopback; `VERIFY_JOBS_DATA` keeps the test controller
  off the live data root, `VERIFY_JOBS_MLFLOW` points it at a throwaway MLflow), then in `apps/web`
  `E2E_BASE_URL=http://127.0.0.1:18795 E2E_RESULTS_DIR=<external dir> npx playwright test --config tests/e2e/playwright.config.mjs`,
  then `scripts/verify_stack.sh stop`. Headless Chromium needs
  `LD_LIBRARY_PATH=/home/jihua/.cache/ms-playwright/local-libs/usr/lib/x86_64-linux-gnu`.
