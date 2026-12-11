# Project Status

## Current (2026-12-06)

- **Baseline:** `main` on GitHub (`adcc818` on 2026-12-06), deployed on both hosts; the deployed commit is the one
  in `~/quoridor-releases/main-current/manifest.json` ([MAIN_CONSOLIDATION.md](MAIN_CONSOLIDATION.md),
  [deploy/RELEASE.md](../deploy/RELEASE.md)).
- **Platform:** one entry `http://192.168.68.102:8790` for training, diagnosis and play
  ([design](../documents/system/design/unified-rl-platform.md), phases P0-P8 in
  [the task record](tasks/20261031-unified-rl-platform.md)): Jobs with live curves and health alerts, MLflow logging,
  verified model store and merged index, versioned probe suites, gate evaluation, human-confirmed promotion, durable
  games, Lab.
- **Integrity audit 2026-12-06:** all release checks and test suites pass; 137 models SHA-verified, Lab lists 129;
  no model deployed (one authorized promotion drill on 2026-11-22 was withdrawn). Follow-ups: daily state backups
  ([BACKUP.md](BACKUP.md), done), behaviour metrics for the CNN research runner (done 2026-12-06), Job
  dependencies/priority (done 2026-12-06), post-success steps (done 2026-12-06), `collect_holdout` (done 2026-12-06), registration of checkpoints written by cancelled Jobs (done 2026-12-06).
- **Second audit 2026-12-06 (after the follow-ups):** deployment, backups, model store and tests are consistent.
  Since 2026-11-22 the platform has only run acceptance drills (16 of 18 live Jobs); no model beats the frozen D2
  policy CNN. Next: D2 holdout agreement as a Job (done 2026-12-06), gate protocol v2 (larger fresh book, search candidates; done 2026-12-06, book published by the release hook), then
  research through Jobs. Docker images and old one-off snapshots in `~/quoridor-backups` await a retention decision.
- **Research (2026-12-08):** AlphaZero-lite round 2 ran through Jobs (value data, then MLP value capacity). Value fit improved, play did not: against Minimax D2 PUCT search scores below the actor-only D2 CNN and gets worse with more simulations. Diagnosis: the regression was search breaking deterministic cycle draws. On the new gate-v3 (decisive and cycle metrics reported separately), the frozen actor's priors with a three-parameter shortest-path value win 201–171 against a tie-randomised Minimax D2 at 200 simulations, while the network value (Cmlp + MCTS100) wins 14–337: the value network's features are the bottleneck. Round 3 (2026-12-09) gave the value head the shortest-path features: validation MSE about 0.42 and play equal to the path-v1 formula within noise; actor features add nothing, and conv features hurt in play. Step 2 distilled the policy from a fixed path-MCTS200 teacher: with the same value head, student + MCTS100 wins 38.5% of decisive games against tie-randomised Minimax D2 (32.2% before; teacher 48.2%); without search the student beats the original actor 118–19 but still not Minimax D2. A second iteration made the teacher stronger (D1e4 + MCTS200: Elo 2886 vs Minimax D2 2913) while the student stalled. A play diagnosis (`diagnose_play` Job, Job page tab) showed the gap is walls: the networks rarely rank Minimax D2's high-gain walls near the top. Step 4 (2026-12-10) added per-square distance planes computed by the Rust engine (`dqn_obs_cnn_v2`, GPU Job image `quoridor-train-gpu:d940db1`): on the same teacher games, the distance students agree better with the teacher (held-out KL 0.229 → 0.192) and rank D2's key walls higher, and with MCTS100 win 47–50% of decisive games against Minimax D2 (7-plane control 33.7%; Elo 3006 vs 3034), matching the MCTS200 teacher at half the time per move. The search-budget sweep (2026-12-10, gate-v3-d3) shows strength rising monotonically up to 400 simulations: Dist3e4 + MCTS200 is the first setting significantly above Minimax D2 (decisive win rate 60.2%, CI [0.51, 0.70]) and Dist3e4 + MCTS400 is level with Minimax D3 (Elo 2834 vs 2830), but at equal time Minimax is still stronger (D2 21 ms and D3 233 ms per move versus 270 ms and 1.15 s for the matching budgets). Gumbel AlphaZero search at fixed networks (step 2b) helps only at small budgets (≤100 simulations, +30 to +68 Elo for the weaker networks, far fewer cycle draws) and falls behind PUCT at 200–400 simulations; a search probe shows that key walls are evaluated correctly once visited, and that the gap is discovery at small budgets and conversion at large ones. A controlled distillation at 100 simulations (step 2c, same positions, only the target differs) then showed that Gumbel's improved policy is the better training target: the Gumbel-target student beats the PUCT-target student under every search (+45 to +63 Elo with PUCT), makes PUCT more efficient (PUCT100 ≈ the teacher's PUCT400; about level with Minimax D3 at equal time) and with PUCT400 is significantly above Minimax D3 (Elo 2901 vs 2817). PUCT remains the better playing search. Fresh openings (gate-v4-d2d3) confirm it: PUCT400 2925 versus Minimax D3 2810, PUCT100 level with D3 at equal mean time; a second iteration with this student as teacher (2026-12-11) adds only about 20 Elo (Ig1e4 + PUCT400 2916 on gate-v3, 68% of decisive games against Minimax D3): distillation from a fixed 100-simulation teacher is saturating ([alphazero-lite.md](../documents/agent/training/alphazero-lite.md)). No model is promoted.
- **Release e0ef68c (2026-12-11):** the PUCT and Gumbel tree search runs in the Rust engine (Python keeps the network; bit-identical results, 1.35–1.66× per move), in both the Jobs image and the platform; humans can play every season's search Agents on the redesigned play page.
- **Research note:** the `platform_job_smoke` DQN config does not learn (0 wins against random and greedy; loops or
  loses quickly); use it only as a pipeline check.

Everything below this section is historical and does not describe the current baseline.

## Historical
> 2026-11-02 isolated Dev branch: first multi-game foundation completed on codex/multi-game-rl-platform. See [implementation scope, verification and remaining phases](tasks/20261102-multi-game-rl-platform.md). No deployment; this does not supersede the current service baseline.

> Migration update 2026-10-25: use [MIGRATION_STATUS.md](MIGRATION_STATUS.md) for the current candidate baseline. The deployment/preview observations below are historical and do not establish current availability. Existing services have not been switched.

**Last verified:** 2026-10-22

## Unified platform P3-A completed (isolated branch)

`feature/unified-platform-p3-a` implements Training -> exact checkpoint -> Play
-> human versus CNN in the unified React shell. Source is committed/pushed;
the separate Dev worktree is synchronized. Preview entry is
`http://192.168.68.88:8752`, through isolated Dev Gameplay 8774 to Training
research Runtime 8753. Production 8764 -> 8743 and the P1/P2 8751 entry remain
unchanged. Session-scoped AgentSpecs use the existing loader, verify actual SHA
and semantics, and keep Rust authoritative for all game transitions.

Final real browser acceptance: **6/6 passed**, including C-resnet_seed-42 full
P1/P2 games (36/39 plies), refresh/navigation/offline recovery, wall bit 63,
illegal/stale rejection and all three prior P1/P2 cases. Additional verification:
81 backend/runtime/spec pytest tests plus six real-model subtests, 121 Dashboard
tests (one optional skip), 38 Lab, 21 Node and 22 React tests; types/build passed.
These are functional checks, not a new training or benchmark result.

Research sessions are in memory, bounded to four hours, and not user-authenticated
or TLS-protected. Pause/resume, live Lab analysis and durable human games remain
P3-B/P4 work. See [source versions, evidence, deployment and prerequisites](UNIFIED_PLATFORM_P3_A.md).

## Unified research platform P1/P2 completed (isolated branch)

`feature/unified-platform-p1-p2` in the platform worktree, baseline `a8fc58d`,
has completed P1/P2 routed research navigation and exact checkpoint/replay/ply
handoff into an isolated same-origin Lab. Implementation and documentation are
committed on the named feature branch; no shared-baseline promotion
or production replacement is implied. Live HTTP 8751 + loopback Lab 8754 now use
the foreground supervisor under transient user unit
`quoridor-platform-p1-p2-preview.service` after an earlier caller exited. This
is not reboot-autostart deployment. Existing Training
services and the supplied unchanged Dev deployment remain separate.

Final real Playwright evidence: **3/3 passed in 75.572s**. Focused revalidation:
119 backend tests run (118 passed / 1 skipped), 38 Lab, 21 frontend Node and
18 React UI tests passed; typecheck/build passed on Node 22.22.0. The exact
C-resnet replay ply-7 import and explicitly clicked neural analysis returned
HTTP 200 with 121 legal policy-logit candidates. The live index has 92 unique
SHA identities with static capabilities, not 92 verified loads/deployments.

On the historical P1/P2 branch, Play remains external and there is no checkpoint
session service. The additional P3-A branch above implements bounded research
sessions and safe wall DTOs. Lab remains a transition, not a full React Lab;
durable pause, user auth/TLS and a shared source-list cache are not implemented.
No Model Registry, champion alias or production roster mutation occurred.
See [full contracts, evidence, commands and handoff](UNIFIED_PLATFORM_P1_P2.md).

## Training dashboard integration

The isolated `feature/unified-training-dashboard` worktree integrates the shared
baseline and `feature/cnn-architecture-benchmark`. Legacy and MLflow experiments
now use one provider-neutral Runs/detail/metrics/evaluation/replay/Compare UI.
Training's Dashboard and Decision Lab deployment/acceptance facts, metric gaps,
test results and protected dirty-worktree boundaries are recorded in
[UNIFIED_DASHBOARD_20261022.md](UNIFIED_DASHBOARD_20261022.md).
This does not promote the feature branch into the shared integration baseline.

## Integrated baseline

The active shared integration branch is `integration/dev-training-20261021`.
It preserves both prior Dev work and the Training research branch:

| Item | Commit | Notes |
|---|---|---|
| Dev DQN dependency update | `9bd2aa2` | Added PyTorch dependency. |
| Shared Training baseline | `63ef2bb` | Training system and dashboard. |
| Training environment/deployment history | `04bd419` through `3cfb19f` | Dashboard, environment documentation, reproducible matrix, pinned inference, and MLflow registry. |
| Preserved research source | `9737338` | CNN research workflows, configs, tests, diagnostics, model-management helpers, and Decision Lab. |
| Dev integration | `7a43e7d`, `4996782` | Non-destructive merges of the Training baseline and research branch. |

The integration branch is the reviewable synchronization point. `feature/dqn`
and `codex/environment-deployment` remain intact and must not be rewritten.
A clean Training worktree at
`/home/jihua/workspace/boardgame-ai-arena-integration` checks out this same
branch, while the original Training worktree retains its external experiment
outputs. See [ENVIRONMENTS.md](ENVIRONMENTS.md) for the distinction.
See [DEVELOPMENT_WORKFLOW.md](DEVELOPMENT_WORKFLOW.md) for promotion steps.

## Implemented capabilities

- Rust rule engine with Python bindings; it remains authoritative for legal
  actions and state transitions.
- Backend/frontend gameplay, replay, and Agent Service.
- Agent definitions and Arena evaluation for Random, Greedy, Minimax, DQN, and
  registered checkpoint-backed agents.
- Vector-observation DQN training plus CNN observation, supervised
  policy-distillation, CNN research, benchmark, diagnostics, and Decision Lab
  tooling.
- Training dashboard, MLflow Tracking/Registry, an immutable SHA-addressed
  checkpoint catalog, and external experiment storage on Training.

## Research state

The frozen D2 policy-CNN checkpoint is stored outside Git and has SHA-256
`09ce6ba9b46ad1cde01407f8293da41fffe7c44492f41f8bab4850c1a1a0c5a4`.
Historical D2 distillation data is external to Git and contains 124,493
training positions. Historical results are recorded in
[RESEARCH_LOG.md](RESEARCH_LOG.md); they are context, not a current benchmark.

The next architecture-comparison work must hold observation planes, legal mask,
D2 labels, cross-entropy objective, augmentation, data split, and evaluation
protocol constant. It must not combine architecture changes with PPO, DQN,
DAgger, MCTS, reward shaping, a value head, path features, or action-head
changes.

## Open risks and required follow-up

1. Training's worktree intentionally still has modified and untracked
   experiment outputs. They were not committed and must remain external.
2. Earlier commits tracked some files below `agent_system/training/artifacts/`.
   New artifacts are now ignored; do not normalize or delete historical files
   without a dedicated migration and data-retention decision.
3. The legacy D2 distillation dataset was all used for training. Create a new
   source-game/opening-group-held-out, teacher-labelled validation set before
   interpreting architecture generalization.
4. The integration branch needs normal review and a PR before becoming the
   branch used by both environments.
