# Quoridor AI Agent Guide

This is the shared entry point for Copilot, Codex, human developers, and other
automation working in this repository.

## This copy is being rebuilt

Read [docs/rebuild/README.md](docs/rebuild/README.md) first: it wins over every older document. New code lives in
`server/`, `web/` and `deploy/lab/`; everything else is the old system, kept until its replacement is done and never
started from this copy.

## Current design authority (old system)

Read [monorepo deployment design](documents/system/design/monorepo-deployment.md),
[agent workflow](docs/AGENT_WORKFLOW.md) and [migration status](docs/MIGRATION_STATUS.md) first.
The accepted 2026-10-25 design supersedes conflicting older deployment assumptions.
Record uncertain decisions without blocking independent authorized work.

## Frontend workspace

The website is `web/`, the only npm workspace: `npm ci`, `npm test` and `npm run build` at the repository root, with
Node 22. The old UI (`apps/web`, `packages/board-ui`), the old play service (`apps/gameplay`) and the old game backend
are removed from this copy; the rebuild plan lists what is left of the old system and why.

## Read first

1. Read [README.md](README.md) for module navigation.
2. Read [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) for the current
   integrated baseline and open risks.
3. Read [docs/ENVIRONMENTS.md](docs/ENVIRONMENTS.md) before using Dev,
   Training, MLflow, model storage, or services.
4. Follow [docs/DEVELOPMENT_WORKFLOW.md](docs/DEVELOPMENT_WORKFLOW.md) for
   branches, validation, synchronization, experiment provenance, and handoff.
5. Read the relevant authoritative design or governance document in
   [documents/](documents/) before changing behavior or boundaries.

## Authority and scope

- `documents/system/design/` defines target architecture and module
  responsibilities; `documents/system/governance/` defines contribution and
  test rules.
- `docs/` records shared Dev/Training operational facts. Update it when those
  facts change.
- `.copilot/` is ignored local working material, not the shared project record.
- The Rust engine is the rule authority. Do not recreate legality, path, or
  state-transition logic in Python.
- Path geometry is engine output too. Shortest-path lengths, per-cell distance
  maps, shortest-path cells and any other quantity derived from wall blocking
  come only from the Rust engine through its Python bindings
  (`quoridor_engine.calculation`), whether used as model input, search feature,
  training target or analysis. When a new quantity is needed, add it to the
  engine with Rust tests, expose it in the bindings and release a new engine
  build; Python may only call it, reshape or normalize it, never compute it by
  its own search over the board (no Python BFS, even as a prototype or a test
  oracle).

## Non-negotiable safeguards

- Never run `git reset --hard`, `git clean`, a force push, or overwrite another
  worktree's uncommitted work.
- Never add model weights, replay data, experiment outputs, MLflow databases,
  or generated run logs to Git. Use `/home/jihua/quoridor-data/` on Training.
- Preserve output semantics: DQN outputs are Q-values; policy-distillation
  outputs are policy logits. Do not label one as the other.
- Do not change a production roster, champion alias, or deployed service while
  doing research unless the task explicitly authorizes it.
- Start from a feature/integration branch, make focused commits, run the
  smallest relevant test suite, and record the result in the handoff.

## End-of-task handoff

Before handing work to another person or agent:

1. Leave source changes committed on a named branch or explicitly state why
   they are intentionally uncommitted.
2. Record the branch, commit, tests run, and any remaining artifact paths.
3. Update the relevant `docs/` status or research record when shared facts have
   changed.
4. Do not report unverified training, benchmark, or MLflow results as facts.
