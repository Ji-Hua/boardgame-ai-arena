"""Collection batches played in several processes (``alphazero.selfplay_workers``) give the one-process games."""
import gzip
import hashlib
import json

import pytest
import torch

from agent_system.training.dqn.alphazero_lite import initialize, selfplay_workers, train_alphazero
from agent_system.training.dqn.checkpoint import save_checkpoint
from agent_system.training.dqn.model import CNNQNetwork
from scripts.train_dqn import TrainConfig


def teacher(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(1)
    parent = CNNQNetwork(cnn_channels=[2], dense_width=8)
    saved = tmp_path / "parent.pt"
    save_checkpoint(saved, parent, model_arch="cnn", algorithm="policy_distillation")
    network = initialize(saved, hashlib.sha256(saved.read_bytes()).hexdigest(), {"source": "none", "width": 4, "path": True})
    calibrated = tmp_path / "calibrated.pt"
    save_checkpoint(calibrated, network, model_arch="cnn", algorithm="value_calibration",
                    eval_summary={"value_head_status": "calibrated"})
    return {"parent_checkpoint": str(calibrated), "parent_sha256": hashlib.sha256(calibrated.read_bytes()).hexdigest(),
            "value_arch": {"source": "none", "width": 4, "path": True}}


def run(tmp_path, name, config, cfg):
    output = tmp_path / name
    output.mkdir()
    result = train_alphazero(cfg, config, output, lambda p, r: None)
    with gzip.open(output / "training-games.jsonl.gz", "rt") as stream:
        games = [json.loads(line) for line in stream]
    data = [torch.load(f) for f in sorted((output / "training-data").glob("*.pt"))]
    return result, games, data, output


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_parallel_distillation_games_equal_one_process(tmp_path, backend):
    config = {"phase": "distillation", **teacher(tmp_path), "search_backend": backend,
        "batch_seed": 4, "rollout_seed": 13, "random_prefix_max": 4, "max_plies": 8, "games_per_batch": 3,
        "search": {"simulations": 4, "noise_fraction": .25}, "temperature_plies": 2, "checkpoint_episodes": [12],
        "targets": {"behavior": "alternate", "gumbel": {"max_considered": 4}},
        "students": [{"name": "s", "lr": 1e-3, "epochs": 1}]}
    cfg = TrainConfig(seed=42, episodes=12, model_arch="cnn", device="cpu", batch_size=8, lr=1e-4, grad_clip_norm=1.)
    one = run(tmp_path, "one", config, cfg)
    many = run(tmp_path, "many", dict(config, selfplay_workers=3, selfplay_device="cpu"), cfg)
    assert many[1] == one[1] and len(many[2]) == len(one[2]) == 4
    for a, b in zip(one[2], many[2]):
        assert a.keys() == b.keys()
        for key in a:
            assert torch.equal(a[key], b[key]), key
    untimed = lambda totals: {k: v for k, v in totals.items() if "seconds" not in k}
    assert untimed(many[0]["totals"]) == untimed(one[0]["totals"])
    assert many[0]["student_actor_sha256"] == one[0]["student_actor_sha256"]
    init = json.loads((many[3] / "initialization.json").read_text())
    assert init["selfplay_workers"] == 3 and init["selfplay_device"] == "cpu"


def test_parallel_calibration_search(tmp_path):
    config = {"phase": "calibration", **teacher(tmp_path), "calibration_search": True, "search_backend": "rust",
        "batch_seed": 4, "rollout_seed": 17, "random_prefix_max": 4, "max_plies": 8, "games_per_batch": 4,
        "search": {"simulations": 3}, "temperature_plies": 2, "checkpoint_episodes": [8],
        "calibration_epochs": 1, "calibration_lr": 1e-3}
    cfg = TrainConfig(seed=42, episodes=8, model_arch="cnn", device="cpu", batch_size=8, lr=1e-4, grad_clip_norm=1.)
    one = run(tmp_path, "one", config, cfg)
    many = run(tmp_path, "many", dict(config, selfplay_workers=2, selfplay_device="cpu"), cfg)
    assert many[1] == one[1]
    assert json.loads((many[3] / "calibration.json").read_text())["heldout"] == \
        json.loads((one[3] / "calibration.json").read_text())["heldout"]


def test_selfplay_worker_settings_are_checked():
    assert selfplay_workers({}, False) == 1
    assert selfplay_workers({"selfplay_workers": 4, "selfplay_device": "cuda"}, True) == 4
    for bad, fixed in (({"selfplay_workers": 2}, False), ({"selfplay_workers": 0}, True), ({"selfplay_workers": 13}, True),
                       ({"selfplay_workers": True}, True), ({"selfplay_device": "cpu"}, True),
                       ({"selfplay_workers": 2, "selfplay_device": "tpu"}, True)):
        with pytest.raises(ValueError):
            selfplay_workers(bad, fixed)
