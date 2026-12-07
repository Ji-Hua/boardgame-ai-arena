"""D2 holdout agreement of a checkpoint on an isolated, teacher-labelled dataset.

The dataset is the output of ``collect_holdout`` (``heldout.pt``: CNN observations, legal masks, the depth-1/2
teacher actions, every depth-2 optimal action and the immediately winning actions). The checkpoint acts by the
argmax of its legal-masked output, as its Arena agent does, so the rates apply to Q-value and policy-logit
checkpoints alike; cross-entropy is reported only for policy logits.

A holdout is independent only while nobody tunes on it: these numbers are for final comparisons, not for
choosing checkpoints, and every evaluation of a dataset is recorded so repeated use is visible.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

CNN_OBSERVATION = 'dqn_obs_cnn_v1'
BATCH = 4096


def file_sha256(path) -> str:
    with open(path, 'rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def output_semantics(loaded) -> str | None:
    recorded = (loaded.eval_summary or {}).get('output_semantics')
    if recorded:
        return recorded
    algorithm = str((loaded.model_config or {}).get('algorithm') or '')
    return None if not algorithm else 'q_values' if 'dqn' in algorithm else 'policy_logits'


def load_dataset(path):
    import torch
    dataset = torch.load(path, map_location='cpu', weights_only=True)
    metadata = dataset.get('metadata') or {}
    if metadata.get('teacher_depth') != 2 or not metadata.get('isolation') or 'validation' not in dataset:
        raise ValueError('The dataset is not an isolated D2 holdout (collect_holdout output)')
    return dataset['validation'], metadata


def score(checkpoint, data, metadata) -> dict:
    """Agreement rates of one checkpoint on loaded holdout tensors."""
    import torch
    from agent_system.training.dqn.checkpoint import load_checkpoint
    loaded = load_checkpoint(Path(checkpoint))
    if loaded.observation_version != CNN_OBSERVATION:
        raise ValueError(f'Holdout positions are CNN observations; this checkpoint uses {loaded.observation_version}')
    semantics = output_semantics(loaded)
    network = loaded.network.eval()
    picks, losses = [], []
    with torch.no_grad():
        for start in range(0, len(data['obs']), BATCH):
            obs = data['obs'][start:start + BATCH].float()
            legal = data['legal'][start:start + BATCH]
            output = network(obs)
            output = output[0] if isinstance(output, (tuple, list)) else output
            masked = output.masked_fill(~legal, -torch.inf)
            picks.append(masked.argmax(1))
            if semantics == 'policy_logits':
                losses.append(torch.nn.functional.cross_entropy(masked, data['expert_d2'][start:start + BATCH], reduction='sum'))
    selected = torch.cat(picks)
    if not bool(data['legal'].gather(1, selected[:, None]).all()):
        raise ValueError('The checkpoint chose an illegal action under the legal mask')
    winning = data['winning']
    available = winning.any(1)
    positions = len(selected)
    return dict(
        positions=positions, output_semantics=semantics,
        strict_action_agreement=round((selected == data['expert_d2']).float().mean().item(), 6),
        equivalent_optimal_action_rate=round(data['optimal_d2'].gather(1, selected[:, None]).float().mean().item(), 6),
        d1_agreement=round((selected == data['expert_d1']).float().mean().item(), 6),
        immediate_win_available=int(available.sum().item()),
        immediate_win_taken=int(winning.gather(1, selected[:, None])[available].sum().item()),
        cross_entropy=round(float(sum(losses)) / positions, 6) if losses else None,
        source_game_family=metadata.get('source_game_family'))
