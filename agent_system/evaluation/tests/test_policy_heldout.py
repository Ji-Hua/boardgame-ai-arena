import hashlib
import json

import pytest
import torch

from agent_system.training import jobs
from agent_system.training.dqn.alphazero_lite import policy_metrics, widen_input
from agent_system.training.dqn.checkpoint import save_checkpoint
from agent_system.training.dqn.model import CNNQNetwork
from agent_system.evaluation.policy_heldout import evaluate


def _register(root, network):
    (root / "models").mkdir(parents=True, exist_ok=True)
    tmp = root / "models" / "tmp.pt"
    save_checkpoint(tmp, network, model_arch="cnn", algorithm="alphazero_lite",
                    eval_summary={"value_head_status": "calibrated"})
    sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.rename(root / "models" / f"{sha}.pt")
    return sha


@pytest.fixture
def recorded(tmp_path):
    """A recorded run: 20 games of 6 rows, random legal masks and visit targets, half of them walls."""
    g = torch.Generator().manual_seed(0)
    n = 120
    legal = torch.rand(n, 209, generator=g) < .3
    legal[:, 0] = legal[:, 100] = True
    pi = torch.rand(n, 209, generator=g) * legal
    pi[::2, 100] += 5  # the teacher's first choice: the wall 100 on even rows, the pawn move 0 on odd rows
    pi[1::2, 0] += 5
    pi /= pi.sum(-1, keepdim=True)
    data = {"obs": torch.rand(n, 7, 9, 9, generator=g), "legal": legal, "pi": pi,
            "distance": torch.rand(n, 4, 9, 9, generator=g), "episode": torch.arange(n) // 6 + 1}
    run = tmp_path / "jobs" / "runs" / "job-data"
    (run / "experiment" / "training-data").mkdir(parents=True)
    torch.save({k: v[:60] for k, v in data.items()}, run / "experiment" / "training-data" / "games00001-00010.pt")
    torch.save({k: v[60:] for k, v in data.items()}, run / "experiment" / "training-data" / "games00011-00020.pt")
    (run / "experiment" / "experiment.json").write_text(json.dumps({"alphazero": {"parent_sha256": "t" * 64}}))
    return tmp_path, run, data


def test_metrics_rank_the_teachers_choice_and_count_its_walls(recorded):
    _, _, data = recorded
    torch.manual_seed(1)
    network = CNNQNetwork(cnn_channels=[2], dense_width=8).eval()
    ids = torch.arange(len(data["obs"]))
    m = policy_metrics(network, data, ids, "cpu")
    assert m["top1_agreement"] <= m["top3_agreement"] <= m["top5_agreement"] <= 1
    assert m["teacher_wall_positions"] == 60 and m["teacher_wall_rate"] == .5
    assert 0 <= m["wall_top1_agreement"] <= m["wall_top5_agreement"] <= 1
    with torch.no_grad():  # a network that always prefers the wall 100 gets every wall row right
        network.head[-1].bias[100] = 1e6
    m = policy_metrics(network, data, ids, "cpu")
    assert m["wall_top1_agreement"] == 1 and m["top1_agreement"] >= .5 and m["student_wall_rate"] == 1


def test_held_out_games_score_board_and_distance_models_alike(recorded, tmp_path):
    root, run, _ = recorded
    torch.manual_seed(2)
    board = CNNQNetwork(cnn_channels=[2], dense_width=8)
    models = {"board": board, "wide": widen_input(board, 11)}
    report = evaluate(run, {name: root / "models" / f"{_register(root, net)}.pt" for name, net in models.items()},
                      progress=lambda m: None)
    assert report["games"] == 4 and report["positions"] == 24 and report["teacher"] == "t" * 64
    first, second = report["models"]
    assert (first["observation_version"], second["observation_version"]) == ("dqn_obs_cnn_v1", "dqn_obs_cnn_v2")
    # Zero weights on the added planes: the widened copy scores exactly like its parent.
    for key in ("kl", "top1_agreement", "top5_agreement", "wall_top5_agreement"):
        assert first[key] == pytest.approx(second[key])


def test_the_job_validates_inputs_and_writes_the_report(recorded, tmp_path):
    root, _, _ = recorded
    out = tmp_path / "out"
    out.mkdir()
    events = jobs.Events(out)
    sha = _register(root, CNNQNetwork(cnn_channels=[2], dense_width=8))
    good = {"data_job": "job-data", "models": {"m": sha}}
    for bad in ({**good, "data_job": "../x"}, {**good, "models": {}}, {**good, "models": {"m": "a" * 64}},
                {**good, "data_job": "job-missing"}):
        with pytest.raises((ValueError, FileNotFoundError)):
            jobs.evaluate_policy_heldout(dict(config=bad, data_root=str(root)), out, events)
    assert jobs.evaluate_policy_heldout(dict(config=json.dumps(good), data_root=str(root)), out, events) == []
    report = json.loads((out / "policy-heldout.json").read_text())
    assert report["models"][0]["sha256"] == sha
    assert json.loads((out / "events.jsonl").read_text().splitlines()[-1])["event"] == "policy_heldout"
