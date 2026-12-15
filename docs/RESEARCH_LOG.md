# Research Log

This is a concise index of verified research provenance and conclusions. It is
not a replacement for experiment manifests, MLflow artifacts, or the detailed
documents under `documents/agent/training/`.

## 2026-10-21 — source integration and provenance baseline

- Preserved CNN research source on Training in commit `9737338` and pushed it
  as `codex/environment-deployment`.
- Integrated Training commits into Dev on
  `integration/dev-training-20261021` without rewriting either source branch.
- Verified the MLflow server, persistent SQLite backend, artifact store, and
  registry mechanism. Details: [ENVIRONMENTS.md](ENVIRONMENTS.md).
- No new model, checkpoint, champion alias, or training run was created.

## Historical D2 policy distillation

| Field | Verified record |
|---|---|
| Training data | `/home/jihua/quoridor-data/experiments/cnn-distillation-20261020/shared-data/shared.pt` |
| Dataset SHA-256 | `8ffb562e2fbaa602629371c69d32b606d1feea2233ece3e4f807e8d5899a576a` |
| Dataset metadata | 2,000 games; 124,493 training positions; no separate same-source validation split. |
| Frozen checkpoint | `.../02-policy-d2/checkpoints/update012000.pt` |
| Checkpoint SHA-256 | `09ce6ba9b46ad1cde01407f8293da41fffe7c44492f41f8bab4850c1a1a0c5a4` |
| Output meaning | Policy logits under legal-action masking; not Q-values. |

The historical report documents 473 wins in 800 games against Greedy for the
frozen D2 policy CNN on its own frozen opening protocol. That is historical
context only. It is not evidence of superiority to Minimax D2 and must not be
compared directly with a new holdout or architecture benchmark.

## Architecture-comparison guardrails

The planned A/B/C comparison is **architecture-only**:

- Keep the seven-plane `[7, 9, 9]` observation, 209 logits, legal-action mask,
  D2 labels, cross-entropy, reflection augmentation, and frozen data/evaluation
  protocol constant.
- Compare fixed-update learning efficiency separately from a predeclared
  convergence budget; use multiple independent initialization seeds.
- Create a new source-game/opening-group-held-out teacher-labelled validation
  set and a separate fresh paired-opening playing-strength book.
- Report training fit, held-out agreement/equivalent-optimal actions, paired
  W/D/L against Random/Greedy/Minimax D1/Minimax D2/old CNN, reliability, and
  cost.
- Do not add a value head, attention, path features, hierarchical action heads,
  PPO, DQN, DAgger, self-play, MCTS, reward shaping, or a new teacher in this
  comparison.

See [PROJECT_STATUS.md](PROJECT_STATUS.md) and the detailed historical
[policy-distillation document](../documents/agent/training/cnn-policy-distillation.md).

## 2026-12-07/08 — AlphaZero-lite round 2 (actor frozen, platform Jobs)

- Experiment `alphazero-lite-r2` (MLflow `platform/alphazero-lite-r2`), configs in
  `agent_system/training/configs/cnn_alphazero_lite_r2/`, all evaluated on gate-v2
  (200 fresh paired openings, 400 games per pairing, pair-level CI about ±0.096).
- Step 1, value data: 4,096 calibration games (prefix 24 or 48) improved validation MSE only slightly over
  the 1,024-game linear head; no measurable difference in games.
- Step 2, value capacity: MLP value heads on the frozen hidden layer (`2456f419…`) and conv features
  (`285d900a…`) cut validation MSE by 13.4% and 16.9% relative to constant 0 (linear: 7.0%) on the same
  games. Against Greedy no candidate is distinguishable from the actor-only D2 CNN (0.608). Against
  Minimax D2 every search candidate scores below the actor-only CNN (0.163) and the MLP heads degrade
  monotonically with simulations (Hmlp 0.121 → 0.066 from 50 to 200). Conclusions hold on the 130 openings
  not touched by calibration self-play.
- Conclusion: value accuracy is not the bottleneck; the search-versus-D2 regression must be diagnosed
  before further value work. No promotion. Details:
  [alphazero-lite.md](../documents/agent/training/alphazero-lite.md).
- Step 3, diagnosis (read-only on Dev): the search-versus-D2 "regression" came from search breaking
  deterministic cycle draws; wins against D2 were 2–12 of 400 for every candidate. A three-parameter
  shortest-path value (`path-v1`) beats every network value head on validation MSE (0.427 vs Cmlp 0.559).
- gate-v3 (`4780e94`): gate-v2 book and seed, no Minimax D1, a tie-randomised D2 (`minimax_d2_ties`),
  and reports split wins, decisive win rate, cycle draws and other draws.
- Step 4, Job `job-20261208-174749-f64163` on gate-v3: with the frozen actor's priors and the path value,
  PUCT improves monotonically with budget. Decisive win rate against `minimax_d2_ties`: argmax 0.7%,
  MCTS50 20.4%, MCTS100 33.4%, MCTS200 54.0% (201–171); the network value (Cmlp + MCTS100) reaches 4.0%.
  The value network's features, not search, are the bottleneck. No promotion.

## 2026-12-09 — AlphaZero-lite round 3 step 1: path-aware value heads

- `value_arch.path` feeds six Rust shortest-path features to the value head (code `59ab7a0`, configs
  `agent_system/training/configs/cnn_alphazero_lite_r3/`, experiment `alphazero-lite-r3`), on the round 2
  calibration games and split.
- Validation MSE: path-only head 0.419, hidden + path 0.418, conv + path 0.432 (overfits); path-v1 0.427,
  round 2 Cmlp 0.559. Actor features add nothing on top of the path features.
- gate-v3 (`job-20261209-014723-8b9fa9`), decisive win rate against `minimax_d2_ties`: path-only MCTS100
  32.2%, hidden + path MCTS100 31.1% and MCTS200 47.2%, conv + path MCTS100 19.4%; path-v1 gave 33.4% and
  54.0%. Learned path values match the formula within noise; the value line is exhausted. Next: distil a
  policy from path-MCTS self-play. No promotion. Details:
  [alphazero-lite.md](../documents/agent/training/alphazero-lite.md).

## 2026-12-09 — AlphaZero-lite round 3 step 2: policy distillation from path-MCTS

- New `alphazero.phase: "distillation"` (code `c99a7dc`, config
  `cnn_alphazero_lite_r3/04-distill-pmlp-mcts200.json`): a fixed teacher (A + path-only value Pmlp,
  MCTS200, no root noise) plays 4,096 self-play games; students train only the actor on the visit
  distributions, with the value head kept byte for byte. Job `job-20261209-134828-15dc85`.
- Held-out KL to the teacher fell from 0.571 to 0.327, but top-1 agreement stayed at about 70% and the
  argmax wall rate at 11% (teacher 18.6%).
- gate-v3 (`job-20261209-155248-5aaeb6`): student argmax beats A 118–19 in decisive games but still wins
  only 2–3% against Minimax D2. Student + MCTS100 wins 38.5% of decisive games against
  `minimax_d2_ties` (Pmlp + MCTS100: 32.2%; teacher MCTS200: 48.2%) and 34.5% against Minimax D2
  (24.7%), with the same value head and latency: a better prior makes equal-budget search stronger.
  Next: iterate the teacher (expert iteration), sharper targets, recalibrate the value on the new data.
  No promotion. Details: [alphazero-lite.md](../documents/agent/training/alphazero-lite.md).

## 2026-12-09 — AlphaZero-lite round 3 step 3 (expert iteration 2) and play diagnosis

- Iteration 2 (`job-20261209-174159-493a02`): teacher = iteration-1 student D1e4 + Pmlp, MCTS200. gate-v3
  (`job-20261209-193816-2f4462`): the teacher wins 53.9% of decisive games against `minimax_d2_ties` and 46.5%
  against Minimax D2 (Elo 2886 vs 2913), the strongest candidate so far; the new student is flat (MCTS100 36.3%,
  argmax 3–4% against D2). No promotion.
- Play diagnosis (`agent_system/evaluation/play_diagnosis.py`, Job entrypoint `diagnose_play`, Job page tab; code
  `0ee135c`, not yet released): Minimax D2 places more and far more effective walls (mean path gain +2.1 vs +1.0–1.8;
  5–9% useless vs 9–25%) and ends games with almost none left; the networks rank D2's walls at a median of about 7th
  (pawn moves: top-1 60–65%), a third of high-gain walls below 10th, and in 20–26% of their own positions they move a
  pawn where D2 would wall. Next: give the network per-cell distance information. Details:
  [alphazero-lite.md](../documents/agent/training/alphazero-lite.md).

## 2026-12-10 — AlphaZero-lite round 3 step 4: distance-plane input (dqn_obs_cnn_v2)

- Engine (`d940db1`): `quoridor_engine.calculation.goal_distance_map` / `pawn_distance_map` (per-square BFS, same
  blocking as `shortest_path_len`), Rust unit tests and a 200-random-game consistency test. GPU Job image
  `quoridor-train-gpu:d940db1` (`sha256:1c80e553…`), released through the new `JOBS_IMAGE` release setting
  (release `ce2752d`). Rule recorded in `AGENTS.md`: path geometry comes only from the engine.
- `dqn_obs_cnn_v2` = v1 planes + goal distance and shortest-path squares for both players; students widen the
  first layer with zero weights. Config `06-distill-distance-planes.json`: teacher D1e4 + MCTS200, three
  students on the same teacher games (`job-20261209-205650-dfc99a`, MLflow `25599c36…`).
- Held-out agreement with the teacher (new `evaluate_policy_heldout` Job, release `29ddd63`): KL 0.229 (7-plane
  control `c83485a7…`) vs 0.192 / 0.197 (distance `d32d70df…` / `62a3b647…`); top-1 75.6% vs 78.8% / 78.3%.
- Prior rank of Minimax D2's high-gain walls (`diagnose_play`, `job-20261210-000552-c6f7ec`): median rank 6 → 5 / 4,
  ranks beyond 30 down about 60%.
- gate-v3 (`job-20261209-225943-aba0f2`, MLflow `92884d8b…`), decisive win rate against Minimax D2 with MCTS100:
  control 33.7%, distance 47.4% / 49.6% (score 0.496, 95% CI [0.40, 0.59]); Elo 3006 vs Minimax D2 3034; equal to
  the D1e4 + MCTS200 teacher at half the time per move. Without search still 7–11%.
- Next (plan in alphazero-lite.md): search-budget sweep with equal-time comparison against Minimax.

## 2026-12-10 — step 2c: Gumbel improved policy versus PUCT visits as distillation target

- Config 08 (`job-20261210-151742-623179`): teacher Dist3e4 searches every position with PUCT100 and Gumbel100, alternating
  which one plays; students differ only in the target (same 142,847 positions, architecture, init, lr, epochs, frozen
  value head `ee546c5e`).
- Gumbel-target student Sg1e4 (`82e573fb`) beats the PUCT-target student Sp1e4 (`9ebf2814`) under every search and
  budget: +45 to +63 Elo with PUCT, +106 with argmax; the lr 3e-4 pair agrees. Pooled Elo (D2 = 2716, D3 = 2817):
  Sg1e4 + PUCT100 2806 (~234 ms, about level with D3 at equal time), + PUCT400 2901 (decisive 67.2% vs D3, CI
  [0.58, 0.77]); the teacher needs PUCT800 (2883, 2.2 s).
- Probe: Sg1e4 ranks D3's key walls higher (top-3 60% vs 41% for the teacher), so PUCT discovers and selects them more
  often (PUCT400 81% / 49% vs 73% / 45%); evaluation is unchanged. PUCT still beats Gumbel as the playing search.
- Selection was on gate-v3-d2d3. Fresh book gate-v4-d2d3 (`job-20261211-025410-9d6eb8`, 300 unseen paired openings plus the
  standard opening, 600 games per cell) confirms it: Sg1e4 + PUCT400 2925 vs D3 2810 (decisive 67.1%, CI [0.59, 0.75]),
  Sg1e4 + PUCT100 2799 at 222 ms (level with D3 at equal mean time), Sp1e4 2747 / 2863, teacher 2707 / 2862.
- Next: second iteration with Sg1e4 as teacher (config 10, `job-20261211-065554-f8c0c1`).

## 2026-12-10 — next-stage step 2b: Gumbel AlphaZero versus PUCT

- Gumbel search (`runtime/search/gumbel.py`, mctx-faithful, m = 16) at fixed networks; full comparison
  `job-20261210-103839-dab502` (gate-v3-d2d3, 400 games per cell), PUCT cells from the step-2 sweep (identical games).
- Gumbel wins at small budgets and with weak priors: Pmlp/D1e4 at 50–100 simulations +30 to +68 Elo, far fewer cycle
  draws. At 200–400 it falls behind for the stronger models (Dist3e4 −45 / −34 Elo, D1e4-400 −37); the best setting is
  still Dist3e4 + PUCT400 (Elo 2829). Gumbel is 2–18% faster per move, so equal time gives the same picture.
- Search probe `job-20261210-150102-d70390` (D3 moves as expert references, 600 key-wall positions): evaluation is not
  the bottleneck (when visited, the reference wall's Q is within 0.1 of the best in 91–97%). Discovery is: PUCT50 visits
  about half of them, Gumbel50 62–79%. Gumbel's discovery is fixed by the Top-16 sample and does not grow with budget,
  and once visited it converts less often (400 simulations: 53–61% vs 62–68%). m = 32 raises discovery to 84–92% but
  not selection.
- Gumbel's advantage is not general, so the Gumbel-target expert iteration (config 07) is not launched.

## 2026-12-10 — next-stage step 2: search-budget sweep

- `job-20261210-002441-568e0d` (gate-v3-d3 = gate-v3 + deterministic Minimax D3, source `b7aa6e2`, ~10 h,
  MLflow `e76d6284…`): Pmlp, D1e4 and Dist3e4, each argmax and PUCT 50/100/200/400, 400 games per cell.
- Strength rises monotonically with budget, not saturated at 400 (+50–90 Elo per doubling); cycle draws vanish.
  At every budget Dist3e4 > D1e4 > Pmlp; distance planes are worth about one doubling of the budget.
- Dist3e4 + MCTS200 is the first setting significantly above Minimax D2 (decisive win rate 60.2%, score 0.601, 95%
  CI [0.51, 0.70]); MCTS400 68.1%. Against Minimax D3 the best (Dist3e4 + MCTS400) is level: 53.8%, CI [0.44, 0.63],
  Elo 2834 vs 2830.
- Equal time still favours Minimax: D2 takes 21 ms per move and D3 233 ms, while matching them needs PUCT100
  (~270 ms) and PUCT400 (~1.15 s); search runs at 350–425 simulations/s on one CPU thread.
- Next: Gumbel AlphaZero versus PUCT at fixed networks (plan step 2b).

## 2026-12-11 — second Gumbel-target iteration, Rust search, play release

- Config 10 (`job-20261211-065554-f8c0c1`): teacher Sg1e4, otherwise identical to config 08. Students Ig1e4
  (Gumbel target, `8db9d8b3`) and Ip1e4 (PUCT target, `fc2911ba`). Gumbel-target held-out KL 0.464 (teacher) →
  0.428; D3 key walls in the prior top 3: 60% → 70%; PUCT400 selection 49% → 54%.
- gate-v3-d2d3 (`job-20261211-100707-d21cd4`), pooled with round 1 (`job-20261210-182513-2d0265`), D2 = 2716:
  Ig1e4 + PUCT400 2916 (68.0% of decisive games against D3) versus Sg1e4 2895; about +20 Elo at every PUCT budget,
  +42 for argmax, each within its 95% CI. Ip1e4 now matches the teacher. Diminishing returns: the next gain must
  come from a stronger teacher (more simulations, outcome-trained value, self-play loop).
- MCTS/PUCT and Gumbel tree search moved into the Rust engine (`quoridor_engine.SearchBatch`, branch
  `codex/rust-search`); network inference stays in Python. Bit-identical to the Python search on 100 positions;
  per move 1.35–1.66× faster, the search itself about 2×; inference is now about 65% of the time.
- Release `e0ef68c` (Jobs image `quoridor-train-gpu:e0ef68c`): season MCTS Agents playable by humans on the play
  page (redesigned). Twelve standard-opening games (each pair both seats) are listed on the play page for replay.

## 2026-12-11 — unified ladder and calibration calib-v1

- Season Elo was fitted per season with different anchors, so one Agent showed up once per season with unrelated
  numbers. The ladder is now one rating per distinct Agent (checkpoint SHA, search parameters, policy; not name,
  path, device or search backend), pooled over the calibration seasons, Minimax D2 = 2716
  (`training-dashboard/backend/ladder.py`, `GET /api/v1/ladder`). Per-season ratings remain as history only.
- Protocol `calib-v1` (`agent_system/evaluation/arena/gates/calib-v1.json`): every candidate plays the panel
  Random, Greedy, Minimax D1/D2/D3 on 50 paired fresh openings plus the standard opening (100 games per cell).
  Season `job-20261211-215405-dc7fbd` (source `692857c`, Rust search, 2.9 h): 13 representative checkpoints,
  27 Agents; old MLP/CNN/PPO/architecture models kept only as representatives (user decision).
- Result (95% CI about ±45 for candidates; only the panel links candidates, so candidates are compared through
  their scores against the same five opponents):

  | Agent | Elo | Tier |
  |---|---|---|
  | Ip1e4 + PUCT400 | 2876 | 大师 |
  | Ig1e4 + PUCT400 | 2863 | 大师 |
  | Ig1e4 + PUCT100 | 2839 | 高级 |
  | Sg1e4 + PUCT400 | 2827 | 高级 |
  | Minimax D3 | 2798 | 高级 |
  | Dist3e4 + PUCT400 | 2794 | 高级 |
  | D1e4 + PUCT400 | 2733 | 中级 |
  | Ip1e4 argmax (no search) | 2691 | 中级 |
  | Frozen D2 policy argmax | 2493 | 初级 |
  | Greedy = Minimax D1 | 2377 | 初级 |
  | CNN DQN (obs 2k) | 1829 | 入门 |
  | MLP DQN | 1420 | 入门 |

  On these fresh openings the two second-iteration students are level (difference within CI), both ahead of
  Minimax D3 (Ig1e4 + PUCT400 wins 69 of 100 against D3); without search the best network (Ip1e4) is just below
  Minimax D2. Tiers: 大师 ≥ 2850, 高级 ≥ 2750, 中级 ≥ 2600, 初级 ≥ 2300, 入门 below.

## 2026-12-11 — cross-game batched inference in the arena

- What changed: a worker process now plays several games at once on threads. Their leaf evaluations go through one shared forward pass, padded to at least 16 rows. From 16 rows up, a row's CPU output no longer depends on its batch, and a check enforces this on first use. Unified calibration uses 16 games per worker; every other Job still evaluates one game at a time (#65).
- Measured on Training, one CPU, Ig1e4 PUCT100 vs greedy, 32 openings: one game per worker took 57.9 ms per move, 16 per worker 43.5 ms (11.0 rows per pass), 32 per worker 44.8 ms (14.1 rows per pass). Trajectory hashes were identical in all three runs.
- Ceiling: about 25%. Every evaluation still spends about 0.3 ms on encoding, Rust search and Python glue, which no batch removes on one CPU. Moving inference itself out of PyTorch is the next lever (deferred, ask first).

## 2026-12-12 — unified ladder re-anchored at Minimax D1 = 1500

- The unified ladder now anchors Minimax D1 = 1500 instead of Minimax D2 = 2716 (user decision). No games were replayed: the Bradley-Terry fit fixes only rating differences, so every rating moves by the same amount, 1500 − 2377.2 = −877.2. Convert older numbers with new = old − 877 (D2 2716 → 1839, D3 2798 → 1921, Ip1e4 + PUCT400 2876 → 1998). The 95% intervals are now measured relative to D1.
- Tier thresholds moved by the same amount and were rounded: 大师 ≥ 1975, 高级 ≥ 1875, 中级 ≥ 1725, 初级 ≥ 1425. No Agent changes tier. Elo figures in earlier entries and in `documents/agent/training/alphazero-lite.md` remain on the old D2 = 2716 scale.

## 2026-12-12 — overnight plan: value/policy alternation and mirror averaging

- Direction (user): alternate rounds that recalibrate the value head and distil the policy, until the model stably beats Minimax D3. Working criterion: at PUCT100 (about D3's time per move), decisive win rate against D3 on calib-v1 with a 95% CI lower bound above 50%. Ratings are on the D1 = 1500 scale.
- Chain: iteration 3 (`job-20261212-040013-2f652e`: teacher Ig1e4 8db9, 200 simulations, otherwise config 10) → value round 4 (`job-20261212-042102-a3d4b8`) → policy round 4 (`job-20261212-042102-c23806`). Every train Job auto-calibrates on calib-v1.
- Value round 4 keeps the iteration-3 gumbel-lr1e-4 actor and fits a fresh hidden + path value head on the iteration-3 teacher's own PUCT200/Gumbel200 search games, read from that Job's training-data (`calibration_data_from`, #69). This is the position distribution search actually plays, at no extra compute. The path-only head `ee546c5e` was fitted on round-2 games. `calibration.json` scores the old head on the same withheld games. Against the iteration-3 student, same actor, calib-v1 isolates the value head's effect in play. Policy round 4 uses this checkpoint as teacher; its students inherit the new head.
- Mirror averaging (`job-20261212-042102-c1b229`, #69): Ig1e4 PUCT100/400 with every leaf evaluation averaged over the left-right mirror, on calib-v1. No retraining is needed. Compare at equal simulations and at equal time, since inference roughly doubles.
- Mirror averaging result (`job-20261212-042102-c1b229`, same calib-v1 openings as `job-20261211-215405-dc7fbd`): against Minimax D3, Ig1e4 + PUCT100 went 49–51 with mirroring and 51–49 without; PUCT400 went 72–28 with and 69–31 without. Unified Elo: PUCT100 1911 vs 1956, PUCT400 1986 vs 1980 (each ±~48). No measurable gain, and network inference doubles, so mirror averaging is not adopted. Separately, PUCT100 only draws level with D3 (51/100); PUCT400 beats it clearly.

## 2026-12-12 — a human beat PUCT400 with a goal-line barrier; human-barrier/v1 value probe

- Play `bb6b87109b6ac6a2dde8ab7919eb6cfc`: a human (P1) beat value round 4 (8bae4110) + PUCT400 in 57 plies. From ply 13 the human walled the AI's goal line (d1h f1h h1h b1h, then a2v b3h d3h f3h). The AI's shortest path grew from 3 to more than 22, and the AI's own walls a4h, c4h and e4v helped seal it in. Replaying with the same search reproduces every AI move.
- Failure: before plies 18 and 20 the AI led 3 to 7 on shortest paths and its value head rated the position +0.64 and +0.73. A 12800-simulation search scores every AI move between −0.62 and −0.99 there. The value head reads the path difference and not how few walls it takes to close the goal line. At ply 16 PUCT400 played e6v (Q +0.07); with 3200 or more simulations the search plays f7h (Q +0.6), a move with prior 0.285. Neither self-play nor Minimax D3 builds such barriers, so calibration could not show this.
- Exploration in self-play is weak early: the prior on the standard opening moves is 0.98–0.998, so temperature sampling over the first plies changes almost nothing. Root noise was off in iteration 3 and round 4. The random prefix has a uniform length of 0–48 moves, each a pawn move with probability 0.7 and otherwise a uniformly random wall.
- Probe: suite `human-barrier/v1` (`probes.py`) holds plies 16–26 of the game plus their left-right mirrors, 22 positions. The value label is the sign for the player to move on plies 17–26, from the game outcome and a 12800-simulation search; ply 16 carries avoid e6v. `value_probe.py` reports, per model, the network value sign and, per PUCT budget, the sign of the played move's Q and whether the avoid move was skipped. Every calibration now runs it on each searched candidate network, in `value-probe.json` and a `value_probe` event; a probe failure never fails the season.
- Baseline (value sign / PUCT100, 400 and 3200 avoid): Ig1e4 6/20 (mean signed value −0.08), 0/2, 1/2, 2/2; iteration 3 identical, since it inherits the path-only head; value round 4 6/20 (−0.20), 1/2, 1/2, 2/2. The searched Q sign is right on 20/20 at every budget, so the probe's signal is in the raw value and in avoiding e6v. The new hidden + path head, better on search games (held-out MSE 0.295 against 0.533), is more confidently wrong here.

## 2026-12-12 — policy round 4 result; training starts from Elo mid-game positions

- Policy round 4 (`job-20261212-132756-23bde8`, teacher value round 4, 4,096 games at 200 simulations) selected puct-lr3e-4 (`518e6df3`). calib-v1 (`job-20261212-211205-05778a`, 100 games per cell): argmax 45–55, PUCT100 66–34 and PUCT400 70–30 against D3; PUCT400 80–20 against D2. PUCT400 rates 2617, the highest on the ladder (D3 2457). The steps from iteration 3 (66–34) and value round 4 (68–32) are within noise. A confirmation on gate-v4-d2d3 (300 fresh pairs) runs as `job-20261212-215858-4526b6`.
- Value probe `human-barrier/v1` on `518e6df3` (run by hand; that calibration predates #72): value sign 10/20 (mean signed −0.18), against 6/20 for Ig1e4, iteration 3 and value round 4. Avoid e6v: 0/2 at PUCT100, 2/2 at PUCT400 and PUCT3200. The PUCT100 Q sign drops to 18/20.
- Direction (user): training should not start only from random prefixes; it should also start from mid-game positions of Elo (Arena) games. `start_positions.py` mines them from every recorded Arena run under the data root. It skips games whose opening is in a protected gate book (calib-v1 and gate-v4-d2d3), control blocks (the standard opening), and games with a weak agent (random, Greedy, Minimax D1) or with no strong one. It tags positions as `barrier` (a wall that lengthened the opponent's path by 2 or more relative to the mover's, or a path 6 or more longer than the straight distance), `upset` (a neural agent lost the game to Minimax) or `plain`. Up to 4 positions per game are drawn with weights 3, 2 and 1, then the file is drawn uniformly from the pool after deduplication by board symmetry, and pinned by SHA-256. A first draw (detour 4, weights applied twice) came out 92% barrier and was discarded. Only the start position comes from the recorded game; every move and target is the run's own.
- `alphazero.start_positions {path, sha256, fraction}` starts that fraction of games from a mined position instead of a random prefix, on its own random stream. `calibration_search` lets a value round play PUCT search games (the distribution search plays) and join them with stored `calibration_data`. Without `value_reset`, `parent_head_heldout` scores the head before the refit.
- Caveat: positions from gate-v2/v3 seasons may enter training, so gate-v3 results after this point are no longer clean. calib-v1 and gate-v4 stay protected.

## 2026-12-12 — training self-play on the Rust search tree

Policy round 5 (`job-20261213-012941-2e63fd`) was cancelled at 900/4096 games on request: self-play ran the
Python PUCT/Gumbel tree on one CPU core with the GPU 1–2% busy. `alphazero.search_backend: "rust"` (default
`"python"`) now plays self-play and calibration-search games with `quoridor_engine.SearchBatch`; the network stays
in PyTorch. `initialization.json` records the backend.

Benchmark: one 64-game batch of the round-5 teacher (baf85dac, PUCT200 + Gumbel targets, Elo starts 0.5),
Training 3080 Ti, image `quoridor-train-gpu:cfe9cc5`, one torch thread:

| backend : inference | seconds | plies/s | games identical to rust:cuda |
|---|---|---|---|
| python : cuda | 264.7 | 7.65 | 64/64 |
| rust : cuda | 82.2 | 24.61 | — |
| rust : cpu | 135.5 | 14.89 | 62/64 (float rounding) |

Rust is 3.2× faster and plays the same games bit for bit on the GPU. A cProfile of the Rust run puts 64 of 94 s
in `SearchBatch.request` (selection and leaf inputs, single-threaded Rust, about 20 leaves per request) and about
13 s in the network. The next gain is parallel self-play (several processes or a threaded `request`), not the GPU.

## 2026-12-13 — new goals; equal-time D3 met; distillation proxies saturate

Goals (user): (1) argmax, no search, wins at least 70% against Minimax D2 on gate-v4; (2) then beat D3 at equal
time. Training CPU use is capped at 80%.

**Per-move time, measured alone** (one process, one torch thread, 200 elo-v2 mid-game positions): D3 mean 113 ms
(p50 49, p90 251), D2 7.8 ms, argmax 0.65 ms, PUCT100 60 ms, PUCT200 106 ms, PUCT400 184 ms. The arena's
`mean_decision_ms` (D3 ~600 ms, PUCT400 ~3 s, argmax ~0.5 s) is wall time inside 16-thread batched workers and must
not be used to compare thinking time.

**Equal-time gate** (`job-20261213-045205-2d48ac`, gate-v4-d2d3, 600 games per cell, Wilson 95%):

| candidate | vs D2 | vs D3 |
|---|---|---|
| 518e (policy r4) PUCT100, 60 ms | 428–172, 0.713 [0.676, 0.748] | 374–226, 0.623 [0.584, 0.661] |
| 518e PUCT200, 106 ms | 464–136, 0.773 [0.738, 0.805] | 400–200, 0.667 [0.628, 0.703] |
| baf8 (value r5) PUCT100 | 414–186, 0.690 | 378–222, 0.630 [0.591, 0.668] |

PUCT200 matches D3's mean time and wins 66.7%; PUCT100 uses about half and wins 62.3%. Goal 2 holds now, before
goal 1. Value round 5 did not change strength (PUCT100 vs D3 0.630 against 0.623).

**Distillation studies** on round 4's stored teacher games (teacher 8bae, PUCT200; #77, #78):

- Study 1 (`job-20261213-045144-f87b82`): sharper targets, a top-1 term, changed-position weights and top-1
  selection all lowered held-out top-1 after one epoch (0.902 → 0.83–0.87).
- The 0.902 is biased: the teacher network agrees with its own search 0.902 in the searched orientation and
  0.81 in the three reflected ones (its search leans on its prior). Round 4's students sit at 0.81–0.84 in every
  orientation. `sym_top1_agreement` averages the four reflections.
- Study 2 (`job-20261213-051356-46e716`, select sym_top1): parent 0.831; best students 0.837 (tau 0.5), 0.834
  (tau 0.25), 0.833 (top-1 term); the plain loss kept epoch 0.
- Learning curve (same teacher, plain loss, sym selection): 45k, 90k, 179k positions of round 4 and 357k with
  round 3's games added all end at held-out sym 0.826–0.830 with train sym 0.86–0.87. More data does not help.

The distillation targets carry little learnable signal beyond the teacher's own policy: PUCT200 changes the
network's choice in about 10% of positions, often among near-equal visit counts. Offline top-1 proxies have
saturated, and arena results across rounds rose only 45% → 48% against D2. Goal 1 needs a change in what the
network can see or compute, not in the loss.

## 2026-12-13 — residual tower trained on its own games: no-search play beats Minimax D2 and D3

Side experiment outside the Job system (Training `~/bignet-20261213`: code, data, games, logs; report `README.md`).
New CNN variant `tower` (`model.py`): residual blocks with BatchNorm, global pooling in every third block, and a value
head on the tower that also reads the path features.

| Model `w8big` | |
|---|---|
| Network | 20 blocks x 192 channels, 14.86 M parameters, 11 input planes |
| Platform checkpoint SHA-256 | `6a0cbdea5ed9e81c1c47ef368cb7dd90f96222ec9411001ab70a36f02f2ebdfd` (converted from `models/w8big.pt`, `92be4ea5...`; policy and value bit-identical on 3,072 positions) |
| Data | policy rounds 3 and 4 plus four new sets N1-N4 (423k positions): the student plays Minimax D2 (N1 also D3) and itself, a PUCT400 teacher labels its positions (from N2 on mostly undecided ones); N3 and N4 were labelled by an earlier tower |
| Training | from scratch, 20 epochs, AdamW 1e-3 with cosine decay, batch 512, weight average 0.999, policy cross-entropy + 0.5 x value error |

Results without search (both seats of each opening, 95 % intervals over openings):

| Opponent | gate-v4-d2d3 (600 games, run once after the choice) | own test openings (D2 1,400 games, D3 400) | `518e` on the same test openings |
|---|---|---|---|
| Minimax D2 | 76.8 % +-3.2 | 80.9 % +-2.0 | 52.4 % +-2.6 |
| Minimax D3 | 65.2 % +-3.9 | 65.0 % +-4.7 | - |

The goal "no search, at least 70 % against D2" is met. The platform's match runner repeats the 600 D2 games with the
converted checkpoint on the CPU: 461 wins again, 599 games identical move by move. Models were chosen on 700 other
openings; gate-v4, calib-v1 and the test openings were excluded from the training openings with all their reflections.

What moved the D2 result on the 700 development openings (1,400 games, +-2.5):

- New data mattered most: the 15 x 128 tower went 57 (mean of three seeds, old data only), 66, 70, 74, 79 % with each new set.
- Size helps too: on the same data (N1) the old three-layer network reached 59 %, 6 x 64 65 %, 15 x 128 66 %.
- No gain from three older rounds of data, from sampling contested positions more often, or from learning-rate decay alone.
- One training run differs from its repetition by several points. A single 61.6 % for a larger network on the old data
  was partly luck (57.6 and 52.6 % with other seeds).
- Held-out top-1 agreement cannot rank models above about 0.83: the PUCT200 teacher agrees with itself on the mirrored
  position only that often. Play on balanced openings is the yardstick.

With PUCT100 (300 development games) `w8big` scores 89.7 % against D3 (`518e` with PUCT400: 76.3 %). Replacing only the
policy of `518e` had not moved that number, so its limit was the value head.

Limits: about 60 % of the new positions come from games against D2; strength against `518e` or people is not measured.
One move costs 21 ms on one Training CPU thread (`518e` 0.25 ms) and about 90 ms on Dev, where PUCT100 needs 8-9 s per
move, so on the site it should play without search. The equal-time comparison with D3 was not repeated.
