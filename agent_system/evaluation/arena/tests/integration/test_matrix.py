# TEST_CLASSIFICATION: SPECIFIED
import pytest
from agent_system.evaluation.arena.matrix import make_openings, play_block, summarize

A = {"id": "a", "algo": {"type": "greedy"}, "policy": {"type": "top_k", "k": 1}}
B = {"id": "b", "algo": {"type": "random"}, "policy": {"type": "top_k", "k": 209}, "deterministic": False}


def test_opening_suite_is_reproducible_unique_and_balanced():
    book = make_openings(5, 42)
    assert book == make_openings(5, 42)
    assert len({o["state_hash"] for o in book}) == 5
    assert all(len(o["actions"]) == 4 for o in book)
    assert all(o["state"]["current_player"] == 1 for o in book)


def test_seats_accounting_and_control_exclusion():
    opening = make_openings(1, 7)[0]
    block = play_block(A, B, opening, max_plies=4, seed=8)
    assert [g["p1"] for g in block["games"]] == ["a", "b"]
    assert len(block["games"]) == 2
    assert all(g["termination"] == "ply_limit" for g in block["games"])
    report = summarize([A, B], [block], expected_blocks=1)
    assert report["ranked_games"] == 2
    assert report["matrix"]["a"]["b"]["score"] == 0.5
    assert report["matrix"]["b"]["a"]["score"] == 0.5
    assert report["matrix"]["a"]["b"]["p1_games"] == 1
    assert report["matrix"]["a"]["b"]["p2_games"] == 1
    assert [r["rank"] for r in report["ranking"]] == [1, 1]
    block["control"] = True
    report = summarize([A, B], [block], expected_blocks=1)
    assert report["ranked_games"] == 0 and report["control_games"] == 2


def test_top_ties_policy_only_chooses_equal_best_and_is_seeded():
    import random
    from agent_system.evaluation.arena.agents.core import TopTiesPolicy
    scored = [({"id": i}, s) for i, s in enumerate([1.0, 3.0, 2.0, 3.0, 3.0, -1.0])]
    policy = TopTiesPolicy()
    picks = {policy.select(scored, random.Random(seed))["id"] for seed in range(200)}
    assert picks == {1, 3, 4}
    first = [policy.select(scored, random.Random(7))["id"] for _ in range(3)]
    assert first == [policy.select(scored, random.Random(7))["id"] for _ in range(3)]
    kinds = [({"id": 0, "type": "horizontal"}, 1.0), ({"id": 1, "type": "pawn"}, 3.0), ({"id": 2, "type": "vertical"}, 3.0),
             ({"id": 3, "type": "pawn"}, 3.0), ({"id": 4, "type": "horizontal"}, 3.0)]
    same = TopTiesPolicy(same_kind=True)
    assert {same.select(kinds, random.Random(seed))["id"] for seed in range(100)} == {1, 3}
    walls_first = [kinds[2], kinds[1], kinds[4]]
    assert {same.select(walls_first, random.Random(seed))["id"] for seed in range(100)} == {2, 4}


def test_stochastic_policies_are_never_treated_as_deterministic():
    from agent_system.evaluation.arena.matrix import _memoryless_deterministic
    assert _memoryless_deterministic(A)
    assert not _memoryless_deterministic(B)
    assert not _memoryless_deterministic({"id": "t", "algo": {"type": "minimax"}, "policy": {"type": "top_ties"}})
    assert not _memoryless_deterministic({"id": "k", "algo": {"type": "greedy"}, "policy": {"type": "top_k", "k": 2}})


def test_exact_ties_keep_only_truly_equal_best_root_actions():
    from agent_system.evaluation.arena.agents.scorers import MinimaxScorer, _ENGINE, _alphabeta, _build_state
    state = make_openings(1, 11)[0]["state"]
    plain, exact = MinimaxScorer(depth=2).score(state), MinimaxScorer(depth=2, exact_ties=True).score(state)
    assert [a for a, _ in plain] == [a for a, _ in exact]
    best = max(v for _, v in plain)
    assert max(v for _, v in exact) == best
    raw = _build_state(state)
    children = [_ENGINE.apply_action(raw, a) for a in _ENGINE.legal_actions(raw)]
    assert len(children) == len(exact)
    full = [_alphabeta(c, 1, float("-inf"), float("inf"), False, raw.current_player) for c in children]
    assert max(full) == best
    # Every action still tied after the re-search is truly equal-best; every truly best action stays tied.
    assert [v == best for _, v in exact] == [f == best for f in full]


def test_reports_split_cycle_draws_from_decisive_games():
    from agent_system.evaluation.arena.matrix import outcome_counts
    opening = make_openings(1, 7)[0]
    block = play_block(A, B, opening, max_plies=4, seed=8)
    report = summarize([A, B], [block], expected_blocks=1)
    cell = report["matrix"]["a"]["b"]
    assert (cell["decisive_games"], cell["decisive_win_rate"], cell["cycle_draws"], cell["other_draws"]) == (0, None, 0, 2)
    games = [{"winner": "a", "termination": "goal"}, {"winner": "b", "termination": "goal"},
             {"winner": "a", "termination": "goal"}, {"winner": None, "termination": "deterministic_cycle"},
             {"winner": None, "termination": "ply_limit"}]
    assert outcome_counts(games, "a") == {"decisive_games": 3, "decisive_win_rate": 2 / 3, "cycle_draws": 1, "other_draws": 1}
    row = next(r for r in report["ranking"] if r["id"] == "a")
    assert row["decisive_games"] == 0 and row["other_draws"] == 2
