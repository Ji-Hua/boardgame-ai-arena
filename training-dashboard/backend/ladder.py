"""Unified ladder: one rating per distinct Agent, plus model descriptions and lineage.

Season ratings are fitted separately, each with its own anchor, so their numbers are not comparable and the
same Agent appears once per season. Here an Agent is identified by its behaviour (algorithm, parameters,
checkpoint SHA, policy), not by its name or file path, and all recorded games of all seasons are fitted
together with the same regularised Bradley-Terry model the seasons use.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
import re

import numpy as np

from .replay import _stable_hash

# The fit fixes only differences; the anchor sets the origin (until 2026-12-12: Minimax D2 = 2716, i.e. D1 = 2377).
ANCHOR_NAME, ANCHOR_ELO = 'Minimax D1', 1500.0
SCALE = 400 / math.log(10)
PRIOR_PRECISION = 1 / math.log(10) ** 2  # 400 Elo prior SD, as in the season fit
IGNORED_PARAMS = ('checkpoint', 'device', 'backend')  # backend: same search, tree in Rust or Python
NAMING_KEYS = ('id', 'display_name', 'description', 'algo', 'policy', 'deterministic')


def behaviour(spec):
    """The parts of an Agent spec that decide its moves. A top-1 policy is deterministic even where older
    manifests did not record it."""
    algo = spec.get('algo') or {}
    policy = spec.get('policy') or {}
    deterministic = spec.get('deterministic')
    if deterministic is None and policy.get('type') == 'top_k' and policy.get('k') == 1:
        deterministic = True
    return dict(algo=algo.get('type'), params={k: v for k, v in (algo.get('params') or {}).items() if k not in IGNORED_PARAMS},
                policy=policy, deterministic=deterministic, **{k: v for k, v in spec.items() if k not in NAMING_KEYS})


def agent_key(spec):
    return _stable_hash(behaviour(spec))[:16]


def fit(keys, pairs, anchor):
    """pairs: {(a, b): (score of a, games)} with a < b. Returns {key: (elo, half-width of the 95% interval)}."""
    index = {k: i for i, k in enumerate(keys)}
    strength = np.zeros(len(keys))
    hessian = np.eye(len(keys)) * PRIOR_PRECISION
    for _ in range(200):
        grad = PRIOR_PRECISION * strength
        hessian = np.eye(len(keys)) * PRIOR_PRECISION
        for (a, b), (score, n) in pairs.items():
            i, j = index[a], index[b]
            p = 1 / (1 + math.exp(float(np.clip(strength[j] - strength[i], -40, 40))))
            delta = n * p - score
            grad[i] += delta
            grad[j] -= delta
            variance = n * p * (1 - p)
            hessian[i, i] += variance
            hessian[j, j] += variance
            hessian[i, j] -= variance
            hessian[j, i] -= variance
        update = np.linalg.solve(hessian, grad)
        strength -= update
        if np.max(np.abs(update)) < 1e-9:
            break
    cov = np.linalg.inv(hessian)
    a = index[anchor]
    out = {}
    for k, i in index.items():
        var = max(cov[i, i] + cov[a, a] - 2 * cov[i, a], 0.0)
        out[k] = (ANCHOR_ELO + (strength[i] - strength[a]) * SCALE, 1.96 * math.sqrt(var) * SCALE)
    return out


def build(seasons):
    """seasons: complete season rosters (Evidence.roster), newest first."""
    agents, pairs, totals = {}, defaultdict(lambda: [0.0, 0]), defaultdict(Counter)
    for roster in seasons:
        season = roster['season']
        keys = {a['id']: agent_key(a['spec']) for a in roster['agents']}
        for a in roster['agents']:
            key = keys[a['id']]
            row = agents.get(key)
            if row is None:  # newest appearance names the Agent and is the one played
                params = a['spec']['algo'].get('params', {})
                algo = a['spec']['algo']['type']
                row = agents[key] = dict(
                    key=key, id=a['id'], season=season, name=a['name'], kind=a['kind'], sha256=a['sha256'],
                    algo=algo, search=params.get('algorithm', 'puct') if algo == 'mcts' else None,
                    simulations=params.get('simulations'), depth=params.get('depth'),
                    policy=a['spec'].get('policy'), playable=a['playable'], aliases=[], seasons=[])
            if a['name'] not in row['aliases']:
                row['aliases'].append(a['name'])
            row['seasons'].append(dict(season=season, agent=a['id'], gate=roster.get('gate'),
                                       elo=(a.get('ranking') or {}).get('elo')))
        seen = set()
        for a, cells in (roster.get('matrix') or {}).items():
            for b, cell in (cells or {}).items():
                if not cell or not cell.get('games') or (b, a) in seen or a not in keys or b not in keys:
                    continue
                seen.add((a, b))
                ka, kb = keys[a], keys[b]
                if ka == kb:
                    continue
                score = cell['wins'] + cell['draws'] / 2
                pair = (ka, kb) if ka < kb else (kb, ka)
                pairs[pair][0] += score if pair[0] == ka else cell['games'] - score
                pairs[pair][1] += cell['games']
                for k, w, l in ((ka, cell['wins'], cell['losses']), (kb, cell['losses'], cell['wins'])):
                    totals[k].update(games=cell['games'], wins=w, losses=l, draws=cell['draws'])
    anchor = next((k for k, r in agents.items() if r['name'] == ANCHOR_NAME and r['algo'] == 'minimax'), None)
    # Only Agents connected to the anchor by games share its scale.
    links = defaultdict(set)
    for a, b in pairs:
        links[a].add(b)
        links[b].add(a)
    connected, todo = set(), [anchor] if anchor else []
    while todo:
        k = todo.pop()
        if k not in connected:
            connected.add(k)
            todo.extend(links[k] - connected)
    keys = sorted(connected)
    ratings = fit(keys, {p: tuple(v) for p, v in pairs.items() if p[0] in connected}, anchor) if anchor else {}
    rows = []
    for key, row in agents.items():
        elo, ci = ratings.get(key, (None, None))
        rows.append(dict(row, elo=elo, ci95=ci, **{k: totals[key][k] for k in ('games', 'wins', 'draws', 'losses')}))
    rows.sort(key=lambda r: (r['elo'] is None, -(r['elo'] or 0), r['name']))
    for i, row in enumerate(r for r in rows if r['elo'] is not None):
        row['rank'] = i + 1
    return dict(agents=rows, anchor=dict(name=ANCHOR_NAME, elo=ANCHOR_ELO),
                seasons=[r['season'] for r in seasons],
                rating=(f'All complete seasons pooled; one rating per distinct Agent (same checkpoint, search and policy); '
                        f'regularised Bradley-Terry Elo, {ANCHOR_NAME} = {ANCHOR_ELO:.0f}; ±: 95% interval'),
                warning=('Seasons used different opening books and protocols; pooled ratings assume an Agent\'s '
                         'strength does not depend on the book. Agents never connected to the anchor are unrated.'))


# Strength tiers on the unified scale (Minimax D1 = 1500, D2 about 1839, D3 about 1921).
TIERS = (('master', '大师', 1975.0), ('advanced', '高级', 1875.0), ('intermediate', '中级', 1725.0),
         ('novice', '初级', 1425.0), ('beginner', '入门', -math.inf))


def tier(elo):
    if elo is None:
        return None
    return next(dict(id=i, label=label, min=None if low == -math.inf else low) for i, label, low in TIERS if elo >= low)


SCHEMES = {'alphazero_lite': 'AlphaZero-lite 专家迭代', 'value_calibration': '价值头标定', 'policy_distillation': '策略蒸馏',
           'ppo_imitation': 'PPO 强化学习 + 模仿', 'double_dqn': 'DQN 强化学习', 'dqn': 'DQN 强化学习'}


def _records(model):
    return [e.get('record') or {} for e in model.get('evidence') or []]


def describe(model):
    """Short training-scheme description of a model-index row, from its recorded metadata only."""
    meta = model.get('metadata') or {}
    alias = sorted(model.get('aliases') or [''], key=len)[0]
    algorithm = meta.get('model_config.algorithm') or meta.get('algorithm')
    parts = [SCHEMES.get(algorithm, algorithm or '训练方案未记录')]
    if model.get('architecture') == 'mlp' and algorithm in (None, 'dqn', 'double_dqn'):
        parts = ['MLP DQN 强化学习']
    elif model.get('architecture') == 'cnn' and algorithm in ('dqn', 'double_dqn'):
        parts = ['CNN DQN 强化学习']
    text = ' '.join(model.get('aliases') or [])
    if algorithm == 'alphazero_lite':
        target = re.search(r'_ep\d+-(gumbel|puct)-', text)  # checkpoint name records the distillation target
        if 'gumbel-targets' in text and target:
            parts.append('Gumbel 目标' if target.group(1) == 'gumbel' else 'PUCT 目标')
        if 'iter2' in text:
            parts.append('第二轮')
        if meta.get('observation_version') == 'dqn_obs_cnn_v2':
            parts.append('距离平面')
    jobs = [r.get('training_job') for r in _records(model) if r.get('training_job')]
    experiments = [r.get('experiment') for r in _records(model) if r.get('experiment')]
    return dict(scheme=' · '.join(parts), detail=alias, created_at=meta.get('created_at'),
                architecture=model.get('architecture'), training_job=jobs[0] if jobs else None,
                experiment=experiments[0] if experiments else None, label='Model-' + model['sha256'][:4])


def parent(model, data_root):
    """The checkpoint a model was initialised (and, for expert iteration, taught) from, as its training Job
    recorded it; None when no Job recorded one."""
    for record in _records(model):
        job = record.get('training_job')
        if not job:
            continue
        run = data_root / 'jobs' / 'runs' / job
        for path, keys in (('experiment/initialization.json', ('parent_sha256',)),
                           ('job-experiment.json', ('alphazero', 'parent_sha256')),
                           ('job-experiment.json', ('research', 'parent_sha256'))):
            try:
                value = json.loads((run / path).read_text())
                for key in keys:
                    value = value[key]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if isinstance(value, str) and len(value) == 64:
                return value
    return None
