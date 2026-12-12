"""Start positions mined from recorded Arena games, and AlphaZero-lite games that begin from them."""
import gzip
import hashlib
import json
import random

import pytest
import torch

from agent_system.analysis.state import ENGINE, Move, Position, build_state, to_position, wire_action
from agent_system.training.dqn.alphazero_lite import actor_hash, collect, train_alphazero
from agent_system.training.dqn.checkpoint import load_checkpoint, save_checkpoint
from agent_system.training.dqn.model import CNNQNetwork
from agent_system.training.dqn.policy_research import ComputeMeter
from agent_system.training.dqn.start_positions import (
    game_candidates, load_start_positions, mine, start_state,
)
from backend.adapters.engine_adapter import _serialize_state
from scripts.train_dqn import TrainConfig


def random_game(seed, plies=40):
    """Wire actions of a legal game that does not end early (winning pawn moves are avoided)."""
    from agent_system.training.dqn.alphazero_lite import prefix_action
    rng, state, actions = random.Random(seed), ENGINE.initial_state(), []
    for _ in range(plies):
        action = prefix_action(ENGINE, state, rng)
        if action is None:
            break
        actions.append(wire_action(action))
        state = ENGINE.apply_action(state, action)
    return actions


def write_run(root, name, blocks, book_state=None):
    run = root / name
    (run / "blocks").mkdir(parents=True)
    wire = _serialize_state(book_state or ENGINE.initial_state())
    book = [{"id": 3, "seed": 1, "actions": [], "state": wire, "state_hash": "h-open"},
            {"id": -1, "seed": 0, "actions": [], "state": wire, "state_hash": "h-standard"}]
    (run / "manifest.json").write_text(json.dumps({"book": book}))
    for i, block in enumerate(blocks):
        with gzip.open(run / "blocks" / f"{i:04d}.json.gz", "wt") as stream:
            json.dump(block, stream)
    return run


def block(a, b, games, opening_id=3, opening_hash="h-open"):
    return {"a": a, "b": b, "opening_id": opening_id, "opening_hash": opening_hash, "control": opening_id < 0,
            "games": [{"p1": a if i % 2 == 0 else b, "p2": b if i % 2 == 0 else a, "winner": w, "actions": acts,
                       "error": None} for i, (acts, w) in enumerate(games)]}


def test_game_candidates_replay_tag_and_skip_early_and_late_plies():
    actions = random_game(7)
    game = {"p1": "net-puct400", "p2": "minimax_d3", "winner": "minimax_d3", "actions": actions}
    opening = {"state": _serialize_state(ENGINE.initial_state())}
    found = game_candidates(game, opening, min_ply=8, tail=2)
    assert found and all(8 <= ply <= len(actions) - 2 for ply, _, _ in found)
    state = ENGINE.initial_state()
    states = []
    for wire in actions:
        states.append(state)
        state = ENGINE.apply_action(state, Move(**wire).engine_action())
    for ply, candidate, tags in found:
        assert to_position(candidate) == to_position(states[ply])
        assert "upset" in tags  # a neural agent lost to Minimax
    won = game_candidates(dict(game, winner="net-puct400"), opening, min_ply=8)
    assert all("upset" not in tags for _, _, tags in won)


def test_barrier_tag_marks_a_wall_that_lengthens_the_opponent_path():
    # P2 at e5 heading for row 1: a third P1 wall in the row in front of it adds two steps; P1 on the i file is unaffected.
    position = Position(pawns=((8, 1), (4, 4)), walls_remaining=(8, 10), turn=1,
                        walls=[{"orientation": "horizontal", "x": 0, "y": 3}, {"orientation": "horizontal", "x": 2, "y": 3}])
    state = build_state(position)
    wall = {"player": 1, "type": "horizontal", "target": [4, 3]}
    after = ENGINE.apply_action(state, Move(**wall).engine_action())
    follow = random_game(3, plies=0)  # no extra moves needed beyond a reply
    reply = wire_action(next(a for a in ENGINE.legal_actions(after) if a.kind == "MovePawn"))
    pawn = wire_action(next(a for a in ENGINE.legal_actions(ENGINE.apply_action(after, Move(**reply).engine_action()))
                            if a.kind == "MovePawn"))
    game = {"p1": "a-puct", "p2": "b-puct", "winner": None, "actions": [wall, reply, pawn, *follow]}
    opening = {"state": _serialize_state(state)}
    found = {ply: tags for ply, _, tags in game_candidates(game, opening, min_ply=0, tail=1)}
    assert "barrier" in found[1]


def test_mine_skips_protected_weak_and_control_blocks_and_is_deterministic(tmp_path):
    games = [(random_game(s), "minimax_d3" if s % 2 else "net-puct400") for s in range(6)]
    blocks = [block("net-puct400", "minimax_d3", games[0:2]),
              block("net-puct400", "minimax_d2", games[2:4]),
              block("net-puct400", "random_legal", games[4:6]),               # weak opponent
              block("net-argmax", "net2-argmax", games[0:2]),                 # no strong agent
              block("net-puct400", "minimax_d3", games[4:6], -1, "h-standard"),  # control (standard opening)
              block("net-puct400", "minimax_d3", games[2:4], 3, "h-protected")]
    run = write_run(tmp_path, "job-x", blocks)
    copy = write_run(tmp_path / "copy", "job-x", blocks)  # the same run name is read once
    report = mine([run, copy], protected={"calib-v1": {"h-protected"}}, limit=1000, per_game=3, workers=1, progress=lambda m: None)
    assert report["skipped"]["weak_block"] == 2 and report["skipped"]["control_block"] == 1
    assert report["skipped"]["protected_opening"] == 1 and report["skipped"]["games_used"] == 4
    assert 0 < len(report["positions"]) <= 12
    assert {p["source"]["block"] for p in report["positions"]} <= {"0000", "0001"}
    for item in report["positions"]:
        assert not ENGINE.is_game_over(start_state(item["position"]))
    again = mine([run], protected={"calib-v1": {"h-protected"}}, limit=1000, per_game=3, workers=1, progress=lambda m: None)
    assert again["positions"] == report["positions"]
    small = mine([run], protected={}, limit=3, per_game=3, workers=1, progress=lambda m: None)
    assert len(small["positions"]) == 3 and small["pool"] > 3


def mined_file(tmp_path, count=5):
    positions = []
    for seed in range(count):
        state = ENGINE.initial_state()
        for wire in random_game(100 + seed, plies=20):
            state = ENGINE.apply_action(state, Move(**wire).engine_action())
        positions.append({"position": to_position(state), "tags": ["plain"], "source": {}})
    path = tmp_path / "starts.json"
    path.write_text(json.dumps({"schema": 1, "positions": positions}))
    return path, hashlib.sha256(path.read_bytes()).hexdigest(), [p["position"] for p in positions]


def tiny_parent(tmp_path, value=True):
    torch.manual_seed(3)
    net = CNNQNetwork(cnn_channels=[2], dense_width=8, value_head=value)
    path = tmp_path / "parent.pt"
    save_checkpoint(path, net, model_arch="cnn", algorithm="alphazero_lite", eval_summary={"value_head_status": "calibrated"})
    return net, path, hashlib.sha256(path.read_bytes()).hexdigest()


BASE = {"batch_seed": 42, "rollout_seed": 711, "random_prefix_max": 6, "max_plies": 6, "search": {"simulations": 2},
        "temperature_plies": 2, "games_per_batch": 4, "calibration_epochs": 2, "calibration_lr": .001,
        "calibration_greedy": False}


def test_collect_starts_from_mined_positions_with_its_own_random_stream(tmp_path):
    path, digest, positions = mined_file(tmp_path)
    assert load_start_positions(path, digest) == positions
    with pytest.raises(ValueError):
        load_start_positions(path, "0" * 64)
    net, *_ = tiny_parent(tmp_path)
    meter = ComputeMeter("cpu")
    config = dict(BASE, start_positions={"path": str(path), "sha256": digest, "fraction": 1.})
    _, totals, traces, _ = collect(net, config, 0, 4, "cpu", meter, starts=positions)
    assert totals["mined_starts"] == 4 and totals["prefix_plies"] == 0
    for trace in traces:
        assert trace["prefix"] == [] and trace["opening"] == positions[trace["start"]]
    # Fraction 0.5: the random-prefix games are exactly those of a run without start positions.
    _, _, plain, _ = collect(net, BASE, 0, 8, "cpu", meter)
    _, mixed_totals, mixed, _ = collect(net, dict(config, start_positions=dict(config["start_positions"], fraction=.5)),
                                        0, 8, "cpu", meter, starts=positions)
    assert 0 < mixed_totals["mined_starts"] < 8
    for a, b in zip(plain, mixed):
        if b["start"] is None:
            assert a["prefix"] == b["prefix"] and a["opening"] == b["opening"]


def test_value_round_plays_search_games_from_mined_starts_and_joins_stored_rows(tmp_path):
    net, parent, digest = tiny_parent(tmp_path)
    path, start_digest, positions = mined_file(tmp_path)
    cfg = TrainConfig(seed=42, episodes=8, model_arch="cnn", device="cpu", batch_size=4, lr=1e-4, grad_clip_norm=1.)
    config = dict(BASE, phase="calibration", parent_checkpoint=str(parent), parent_sha256=digest, checkpoint_episodes=[8])
    # Stored rows: an earlier calibration run's own games.
    first = tmp_path / "first"
    first.mkdir()
    train_alphazero(cfg, dict(config, calibration_search=True), first, lambda p, r: None)
    files = sorted(str(f) for f in (first / "training-data").glob("games*.pt"))
    stored_positions = sum(len(torch.load(f)["episode"]) for f in files)
    output = tmp_path / "value"
    output.mkdir()
    saved = []
    result = train_alphazero(cfg, dict(config, calibration_search=True, calibration_data=files,
                                       start_positions={"path": str(path), "sha256": start_digest, "fraction": 1.}),
                             output, lambda p, r: saved.append(p))
    assert result["actor_sha256"] == actor_hash(net)
    report = json.loads((output / "calibration.json").read_text())
    assert report["source"] == {"new_games": 8, "stored_games": 8, "stored_positions": stored_positions, "mined_starts": 8}
    new_positions = report["train_examples"] + report["validation_examples"] - stored_positions
    assert new_positions > 0 and set(report["parent_head_heldout"]) >= {"mse", "zero_mse"}
    with gzip.open(output / "training-games.jsonl.gz", "rt") as stream:
        traces = [json.loads(line) for line in stream]
    assert all(t["start"] is not None and t["opening"] == positions[t["start"]] for t in traces)
    # Search games are played by PUCT: the recorded targets are visit distributions, not the policy softmax.
    batch = torch.load(sorted((output / "training-data").glob("games*.pt"))[0])
    assert bool(((batch["pi"] * 2) == (batch["pi"] * 2).round()).all())  # 2 simulations: visit shares in {0, .5, 1}
    assert load_checkpoint(saved[0]).eval_summary["value_head_status"] == "calibrated"


def test_start_position_and_calibration_search_validation(tmp_path):
    net, parent, digest = tiny_parent(tmp_path)
    path, start_digest, _ = mined_file(tmp_path)
    cfg = TrainConfig(seed=42, episodes=4, model_arch="cnn", device="cpu", batch_size=4, lr=1e-4, grad_clip_norm=1.)
    config = dict(BASE, phase="calibration", parent_checkpoint=str(parent), parent_sha256=digest, checkpoint_episodes=[4])
    for bad in ({"start_positions": {"path": str(path), "sha256": start_digest, "fraction": 0}},
                {"start_positions": {"path": str(path), "sha256": start_digest}},
                {"start_positions": {"path": str(path), "sha256": "0" * 64, "fraction": .5}},
                {"start_positions": {"path": str(path), "sha256": start_digest, "fraction": .5}, "calibration_data": ["x"]},
                {"calibration_search": True, "phase": "selfplay"},
                {"calibration_search": True, "value_reset": True, "value_arch": {"source": "hidden", "width": 4, "path": True}}):
        with pytest.raises((ValueError, FileNotFoundError)):
            train_alphazero(cfg, dict(config, **bad), tmp_path / "unused", lambda p, r: None)
