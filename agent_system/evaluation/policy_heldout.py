"""Policy agreement with a teacher's search on the held-out games of a recorded AlphaZero-lite run.

Every model is scored on the same positions: the run's games with ``episode % 5 == 0``, the split that
distillation withholds. Targets are the teacher's MCTS visit distributions; the teacher's first choice is
its most visited move. A distance-plane (dqn_obs_cnn_v2) model reads the planes stored with each row,
which the Rust engine computed when the games were played.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from agent_system.training.dqn.alphazero_lite import policy_metrics, student_data
from agent_system.training.dqn.checkpoint import load_checkpoint
from agent_system.training.dqn.observation_cnn import CNN_CHANNELS

VERSION = 1


def load_rows(run):
    files = sorted((Path(run) / "experiment" / "training-data").glob("*.pt"))
    if not files:
        raise ValueError(f"{Path(run).name} has no recorded training data")
    parts = [torch.load(f) for f in files]
    return {key: torch.cat([p[key] for p in parts]) for key in parts[0]}


def teacher_of(run):
    path = Path(run) / "experiment" / "experiment.json"
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return (config.get("alphazero") or {}).get("parent_sha256")


def evaluate(run, models, device="cpu", progress=print, target="puct"):
    """``models``: {name: checkpoint path named <sha256>.pt}. Returns the report written as policy-heldout.json.

    ``target``: the teacher's PUCT visit distributions, or Gumbel's improved policy when the run recorded both."""
    data = load_rows(run)
    ids = torch.nonzero(data["episode"] % 5 == 0).flatten()
    if not len(ids):
        raise ValueError("The run has no held-out games (episode % 5 == 0)")
    rows = []
    for name, path in models.items():
        loaded = load_checkpoint(path)
        network = loaded.network.to(device).eval()
        if network.in_channels != CNN_CHANNELS and "distance" not in data:
            raise ValueError(f"{name} reads distance planes, which this run did not record")
        metrics = policy_metrics(network, student_data(data, network.in_channels, target), ids, device)
        rows.append(dict(name=name, sha256=Path(path).stem, observation_version=loaded.observation_version, **metrics))
        progress(f"{name}: KL {metrics['kl']:.3f}, top-1 {metrics['top1_agreement']:.3f}")
    return dict(version=VERSION, source=Path(run).name, target=target, teacher=teacher_of(run), positions=len(ids),
                games=int(data["episode"][ids].unique().numel()), models=rows)
