"""Play diagnosis over a small recorded gate: replay, wall gains, prior ranks and recomputed reference choices."""
import gzip
import hashlib
import json

import pytest
import torch

from agent_system.evaluation.arena.matrix import make_openings, play_block
from agent_system.evaluation.play_diagnosis import diagnose, load_gate, path_lengths, replay, wall_gain
from agent_system.games.quoridor import Quoridor
from agent_system.training import jobs
from agent_system.training.dqn.checkpoint import save_checkpoint
from agent_system.training.dqn.model import CNNQNetwork

D2 = {"id": "minimax_d2", "display_name": "Minimax D2", "deterministic": True,
      "algo": {"type": "minimax", "params": {"depth": 2}}, "policy": {"type": "top_k", "k": 1}}
# The same deterministic algorithm under another id: its recorded moves are exactly the reference's choices.
TWIN = {**D2, "id": "d2_twin", "display_name": "D2 twin"}
GREEDY = {"id": "greedy", "display_name": "Greedy", "deterministic": True,
          "algo": {"type": "greedy", "params": {}}, "policy": {"type": "top_k", "k": 1}}


def write_gate(run, specs, pairs, openings=2, max_plies=40):
    book = make_openings(openings, 7)
    blocks = (run / "arena" / "blocks")
    blocks.mkdir(parents=True)
    for a, b in pairs:
        for opening in book:
            block = play_block(a, b, opening, max_plies=max_plies, seed=3)
            with gzip.open(blocks / f"{a['id']}-{b['id']}-{opening['id']}.json.gz", "wt") as stream:
                json.dump(block, stream)
    (run / "arena" / "manifest.json").write_text(json.dumps({"roster": {"agents": specs}, "book": book,
                                                             "manifest_sha256": "m"}))


@pytest.fixture(scope="module")
def gate(tmp_path_factory):
    run = tmp_path_factory.mktemp("data") / "jobs" / "runs" / "job-1"
    write_gate(run, [D2, TWIN, GREEDY], [(GREEDY, D2), (TWIN, D2)])
    return run


def test_report_counts_every_recorded_action_and_recomputes_wall_gains(gate):
    report = diagnose([gate], ["greedy", "d2_twin"], max_choice_positions=10 ** 6, progress=lambda m: None)
    _, book, blocks = load_gate(gate)
    quoridor = Quoridor()
    walls, actions, gains = {}, {}, {}
    for block in blocks:
        agent = ({block["a"], block["b"]} - {"minimax_d2"}).pop()
        for game in block["games"]:
            seats = {1: game["p1"], 2: game["p2"]}
            for ply, seat, state, action in replay(game, book[block["opening_id"]], quoridor):
                key = (agent, seats[seat])
                actions[key] = actions.get(key, 0) + 1
                if action["type"] != "pawn":
                    walls[key] = walls.get(key, 0) + 1
                    from backend.adapters.engine_adapter import _action_to_engine
                    from agent_system.training.dqn.action_space import encode_engine_action
                    after = quoridor.apply(state, encode_engine_action(_action_to_engine(action)))
                    gains.setdefault(key, []).append(wall_gain(path_lengths(state, quoridor.engine),
                                                               path_lengths(after, quoridor.engine), seat))
    rows = {(r["agent"], r["side"]): r for r in report["wall_usage"]}
    assert set(rows) == set(actions)
    for key, row in rows.items():
        assert row["actions"] == actions[key]
        assert row["wall_rate"] == pytest.approx(walls.get(key, 0) / actions[key])
        assert row["games"] == 4 and sum(p["actions"] for p in row["by_phase"]) == actions[key]
        if gains.get(key):
            assert row["wall_gain"]["mean"] == pytest.approx(sum(gains[key]) / len(gains[key]))
    assert rows[("greedy", "minimax_d2")]["is_reference"] and not rows[("greedy", "greedy")]["is_reference"]


def test_a_twin_of_the_reference_always_agrees_with_the_recomputed_choice(gate):
    report = diagnose([gate], ["greedy", "d2_twin"], max_choice_positions=10 ** 6, progress=lambda m: None)
    choices = {c["agent"]: c for c in report["choices"]}
    assert choices["d2_twin"]["positions"] > 0 and choices["d2_twin"]["agreement"] == 1.0
    confusion = choices["d2_twin"]["confusion"]
    assert confusion["pawn->wall"] == confusion["wall->pawn"] == 0
    assert choices["greedy"]["agreement"] < 1.0


def test_prior_ranks_cover_every_reference_position(gate, tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "net.pt"
    save_checkpoint(path, CNNQNetwork(cnn_channels=[2], dense_width=8), model_arch="cnn", algorithm="policy_distillation")
    report = diagnose([gate], ["greedy"], models={"net": path}, max_choice_positions=5, max_examples=1000,
                      progress=lambda m: None)
    prior = report["prior"][0]
    assert prior["positions"] == report["positions"]["reference"] > 0
    assert sum(prior["rank_histogram"].values()) == prior["positions"]
    assert sum(p["positions"] for p in prior["by_phase"]) == prior["positions"]
    kinds = {k["kind"]: k["positions"] for k in prior["by_kind"]}
    assert kinds["pawn"] + kinds["wall"] == prior["positions"] and kinds["wall_gain_ge2"] <= kinds["wall"]
    for example in report["examples"]:
        assert example["rank"] > 10 and example["gain"] >= 2 and len(example["model_top"]) == 3
        assert set(example["position"]) == {"pawns", "walls_remaining", "walls", "turn"}
    assert report["choices"][0]["positions"] <= 6


def test_the_job_validates_inputs_and_writes_the_report(gate, tmp_path):
    root = gate.parents[2]
    run = tmp_path / "run"
    run.mkdir()
    events = jobs.Events(run)
    good = {"gate_jobs": ["job-1"], "agents": ["greedy"], "max_choice_positions": 5}
    for bad in ({**good, "gate_jobs": []}, {**good, "gate_jobs": ["../x"]}, {**good, "gate_jobs": ["job-2"]},
                {**good, "agents": []}, {**good, "models": {"m": "a" * 64}}, {**good, "max_choice_positions": 0}):
        with pytest.raises(ValueError):
            jobs.diagnose_play(dict(config=bad, data_root=str(root)), run, events)
    torch.manual_seed(0)
    (root / "models").mkdir(exist_ok=True)
    tmp = root / "models" / "tmp.pt"
    save_checkpoint(tmp, CNNQNetwork(cnn_channels=[2], dense_width=8), model_arch="cnn", algorithm="policy_distillation")
    sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.rename(root / "models" / f"{sha}.pt")
    assert jobs.diagnose_play(dict(config=json.dumps({**good, "models": {"net": sha}}), data_root=str(root)), run, events) == []
    report = json.loads((run / "play-diagnosis.json").read_text())
    assert report["model_sha256"] == {"net": sha} and report["prior"][0]["model"] == "net"
    assert json.loads((run / "events.jsonl").read_text().splitlines()[-1])["event"] == "play_diagnosis"


def test_a_distance_plane_copy_ranks_moves_like_its_parent(gate, tmp_path):
    from agent_system.training.dqn.alphazero_lite import widen_input
    from agent_system.evaluation.play_diagnosis import PriorModel
    from agent_system.training.dqn.action_space import encode_engine_action
    from agent_system.analysis.state import ENGINE
    torch.manual_seed(4)
    parent = CNNQNetwork(cnn_channels=[2], dense_width=8)
    paths = {}
    for name, network in (("board", parent), ("wide", widen_input(parent, 11))):
        paths[name] = tmp_path / f"{name}.pt"
        save_checkpoint(paths[name], network, model_arch="cnn", algorithm="policy_distillation")
    states = [ENGINE.initial_state()]
    for _ in range(6):
        states.append(ENGINE.apply_action(states[-1], ENGINE.legal_actions(states[-1])[3]))
    chosen = [encode_engine_action(ENGINE.legal_actions(s)[0]) for s in states]
    board, wide = (PriorModel(n, paths[n]).ranks(states, chosen, ENGINE) for n in ("board", "wide"))
    assert [r[0] for r in board] == [r[0] for r in wide]
    assert [r[1] for r in board] == pytest.approx([r[1] for r in wide])
