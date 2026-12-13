"""Distillation aimed at the search's first choice: sharpened targets, a top-1 term, changed-position weights,
top-1 epoch selection, and distillation from stored teacher games."""
import hashlib
import json

import pytest
import torch

from agent_system.training.dqn.alphazero_lite import (
    actor_hash, check_student, initialize, policy_loss, sharpen, student_loss, train_alphazero, value_head_hash,
)
from agent_system.training.dqn.checkpoint import load_checkpoint, save_checkpoint
from agent_system.training.dqn.model import CNNQNetwork
from scripts.train_dqn import TrainConfig


def targets(rows=6, actions=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    legal = torch.rand(rows, actions, generator=g) < .7
    legal[:, 0] = True
    pi = torch.rand(rows, actions, generator=g).masked_fill(~legal, 0.)
    return torch.randn(rows, actions, generator=g), legal, pi / pi.sum(-1, keepdim=True)


def test_default_student_loss_is_the_soft_cross_entropy():
    logits, legal, pi = targets()
    changed = torch.zeros(len(pi), dtype=torch.bool)
    assert student_loss(logits, legal, pi, changed, {}) == pytest.approx(float(policy_loss(logits, legal, pi)))


def test_sharpen_top1_and_changed_weights():
    logits, legal, pi = targets()
    sharp = sharpen(pi, .25)
    assert torch.allclose(sharp.sum(-1), torch.ones(len(pi)))
    assert bool((sharp.argmax(-1) == pi.argmax(-1)).all()) and bool((sharp.max(-1).values >= pi.max(-1).values).all())
    assert not bool(sharp.masked_select(~legal).any())
    changed = torch.tensor([True, False, False, False, False, False])
    logp = logits.masked_fill(~legal, -torch.inf).log_softmax(-1)
    rows = -(pi * logp.masked_fill(~legal, 0.)).sum(-1) - 2. * logp.gather(-1, pi.argmax(-1, keepdim=True)).squeeze(-1)
    weight = torch.tensor([4., 1, 1, 1, 1, 1])
    expected = float((rows * weight).sum() / weight.sum())
    assert student_loss(logits, legal, pi, changed, {"top1_weight": 2., "changed_weight": 3.}) == pytest.approx(expected)
    with pytest.raises(ValueError):
        student_loss(logits, legal, pi * 2, changed, {})


@pytest.mark.parametrize("bad", [{"target_temperature": 0}, {"target_temperature": 1.5}, {"top1_weight": -1},
                                 {"changed_weight": True}, {"select": "kl"}, {"temperature": .5}])
def test_student_settings_are_checked(bad):
    with pytest.raises(ValueError):
        check_student({"name": "s", "lr": 1e-3, "epochs": 1, **bad})


def teacher(tmp_path):
    torch.set_num_threads(1)
    parent = CNNQNetwork(cnn_channels=[2], dense_width=8)
    saved = tmp_path / "parent.pt"
    save_checkpoint(saved, parent, model_arch="cnn", algorithm="policy_distillation")
    network = initialize(saved, hashlib.sha256(saved.read_bytes()).hexdigest(), {"source": "none", "width": 4, "path": True})
    calibrated = tmp_path / "calibrated.pt"
    save_checkpoint(calibrated, network, model_arch="cnn", algorithm="value_calibration",
                    eval_summary={"value_head_status": "calibrated"})
    return network, calibrated


def test_distillation_from_stored_teacher_games(tmp_path):
    network, calibrated = teacher(tmp_path)
    config = {"phase": "distillation", "parent_checkpoint": str(calibrated),
        "parent_sha256": hashlib.sha256(calibrated.read_bytes()).hexdigest(),
        "value_arch": {"source": "none", "width": 4, "path": True},
        "batch_seed": 4, "rollout_seed": 13, "random_prefix_max": 4, "max_plies": 8, "games_per_batch": 5,
        "search": {"simulations": 4, "noise_fraction": 0.}, "temperature_plies": 2, "checkpoint_episodes": [10],
        "targets": {"behavior": "alternate", "gumbel": {"max_considered": 4}},
        "students": [{"name": "plain", "lr": 1e-3, "epochs": 2}]}
    cfg = TrainConfig(seed=42, episodes=10, model_arch="cnn", device="cpu", batch_size=8, lr=1e-4, grad_clip_norm=1.)
    first = tmp_path / "first"
    first.mkdir()
    train_alphazero(cfg, config, first, lambda p, r: None)
    files = sorted(str(f) for f in (first / "training-data").glob("games*.pt"))
    positions = sum(len(torch.load(f)["episode"]) for f in files)
    students = [{"name": "plain", "lr": 1e-3, "epochs": 2},
                {"name": "sharp", "lr": 1e-3, "epochs": 2, "target_temperature": .25, "top1_weight": 1.,
                 "changed_weight": 2., "select": "top1", "input": "distance"},
                {"name": "gumbel", "lr": 1e-3, "epochs": 1, "target": "gumbel"},
                {"name": "sym", "lr": 1e-2, "epochs": 3, "select": "sym_top1"}]
    second = tmp_path / "second"
    second.mkdir()
    saved = []
    stored = {k: v for k, v in config.items() if k != "targets"}
    result = train_alphazero(cfg, dict(stored, distillation_data=files, students=students), second,
                             lambda p, r: saved.append(p))
    assert result["actor_sha256"] == result["initial_actor_sha256"] == actor_hash(network)
    assert [p.name for p in saved] == ["ep00010-plain.pt", "ep00010-sharp.pt", "ep00010-gumbel.pt", "ep00010-sym.pt"]
    assert not list((second / "training-data").glob("*.pt"))  # no new games
    reports = json.loads((second / "distillation.json").read_text())
    for report in reports:
        assert report["source"] == {"files": len(files), "games": 10, "positions": positions}
        assert report["train_examples"] + report["validation_examples"] == positions == report["positions"]
        assert 0 <= report["changed_positions"] <= positions
        assert all("train_top1_agreement" in h for h in report["history"])
    # Stored rows are the first run's own: the default student repeats its distillation exactly.
    first_report = json.loads((first / "distillation.json").read_text())[0]
    assert reports[0]["history"][-1]["cross_entropy"] == pytest.approx(first_report["history"][-1]["cross_entropy"])
    sharp = reports[1]
    best = max(range(len(sharp["history"])), key=lambda e: (sharp["history"][e]["top1_agreement"], -e))
    assert sharp["selected_epoch"] == best
    sym = reports[3]
    best = max(range(len(sym["history"])), key=lambda e: (sym["history"][e]["sym_top1_agreement"], -e))
    assert sym["selected_epoch"] == best
    assert all(0 <= h["sym_top1_agreement"] <= 1 and "train_sym_top1_agreement" in h for h in sym["history"])
    for path in saved:
        assert value_head_hash(load_checkpoint(path).network) == value_head_hash(network)
    for i, (bad, error) in enumerate(((({"phase": "calibration"}), "distillation phase only"),
                                      ({"students": [{"name": "x", "lr": 1e-3, "epochs": 1, "top1_weight": -1}]}, "top1_weight"),
                                      ({"distillation_data": [str(tmp_path / "missing.pt")]}, "missing"))):
        (tmp_path / f"bad{i}").mkdir()
        with pytest.raises((ValueError, FileNotFoundError), match=error):
            train_alphazero(cfg, {**stored, "distillation_data": files, "students": students, **bad}, tmp_path / f"bad{i}",
                            lambda p, r: None)


def test_symmetric_agreement_averages_the_four_reflections():
    from agent_system.training.dqn.alphazero_lite import REFLECTIONS, reflect_examples, symmetric_agreement
    torch.manual_seed(0)
    net = CNNQNetwork(cnn_channels=[2], dense_width=8).eval()
    rows = 12
    obs = torch.rand(rows, 7, 9, 9)
    legal = torch.rand(rows, 209) < .5
    legal[:, 0] = True
    pi = torch.rand(rows, 209).masked_fill(~legal, 0.)
    data = {"obs": obs, "legal": legal, "pi": pi / pi.sum(-1, keepdim=True)}
    ids = torch.arange(rows)
    expected = 0
    with torch.no_grad():
        for fx, fy in REFLECTIONS:
            x, l, p = reflect_examples(obs, legal, data["pi"], fx, fy)
            expected += int((net(x).masked_fill(~l, -torch.inf).argmax(-1) == p.argmax(-1)).sum())
    assert symmetric_agreement(net, data, ids, "cpu")["sym_top1_agreement"] == pytest.approx(expected / (4 * rows))
