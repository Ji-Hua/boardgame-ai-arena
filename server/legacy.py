"""Readers for the old system's files and API snapshots. Read only; everything is returned as plain rows."""
from __future__ import annotations

from datetime import datetime
import gzip
import json
import re

ROWS = 9  # squares per side
PAWN, HORIZONTAL, VERTICAL = 0, 81, 145  # first action id of each kind (dqn_action_v1)


def load(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else open(path)) as f:
        return json.load(f)


def action_id(action):
    """The old wire format {'type', 'target': [x, y]} -> action id 0-208."""
    x, y = action['target']
    return PAWN + x * ROWS + y if action['type'] == 'pawn' else {'horizontal': HORIZONTAL, 'vertical': VERTICAL}[action['type']] + x * 8 + y


def timestamp(text):
    """ISO time -> seconds; the old API reports an unknown time as 1970."""
    value = datetime.fromisoformat(text).timestamp() if text else 0
    return value if value > 86400 else None


# ---- players ---------------------------------------------------------------------------------------------------------

IGNORED = ('checkpoint', 'device', 'sha256', 'simulations', 'depth', 'algorithm', 'backend')  # backend: same search, two implementations


def player(algo, params, policy, sha256=None):
    """One canonical description per behaviour; two entries with the same description are the same player."""
    settings = {k: v for k, v in (params or {}).items() if k not in IGNORED and v not in (None, False)}
    top1 = (policy or {}).get('type') == 'top_k' and policy.get('k') == 1
    if not top1 and algo != 'random':
        settings['policy'] = policy
    model = algo in ('dqn', 'mcts')
    return dict(kind='model' if model else algo, model=(sha256 or params.get('sha256')) if model else None,
                search=(params.get('algorithm') or 'puct') if algo == 'mcts' else None,
                simulations=params.get('simulations') if algo == 'mcts' else None,
                depth=params.get('depth', 2) if algo == 'minimax' else None,
                deterministic=top1, settings=settings)


def arena_player(spec):
    return player(spec['algo']['type'], spec['algo'].get('params') or {}, spec.get('policy') or {})


def player_key(p):
    return json.dumps({k: p[k] for k in ('kind', 'model', 'search', 'simulations', 'depth', 'settings')}, sort_keys=True)


# ---- side experiments ('bn-*' containers and the capacity study), which the old website never showed -------------------

BIG, STUDY = 'bignet-20261213', 'capacity-20261213'
CHAMPION = '518e6df39e98158120b48f6f373f3c21ef67ab491cb0a69d8d70fdcaf8dc422c'
KNOWN = {'518e': CHAMPION, '8bae': '8bae41107ff7774a962774ada30fc9155dd4cde2608255a91c5466061fe09e12',
         'baf8': 'baf85dac554d7cc721c05c5c41611dcf0ad1681e54653542071b13020f0bc055'}


def side_player(rule, weights):
    """A decision rule of the side experiments' game files -> player, or None for one-off experimental rules.

    weights: {name: sha256}. Forms: 'argmax' | 'puct400' (the model 518e), 'net:NAME' (capacity study),
    'NAME/argmax' | 'cap:NAME/puct100', 'POLICY+VALUE/puct100' (two networks)."""
    if re.fullmatch(r'argmax|puct\d+', rule):
        rule = '518e/' + rule
    if rule.startswith('net:'):
        rule = 'cap:' + rule[4:] + '/argmax'
    body, _, how = rule.partition('/')
    if not re.fullmatch(r'argmax|sym|puct\d+', how):
        return None
    names = [n if n in weights else 'cap:' + n for n in body.split('+')]
    if any(n not in weights for n in names):
        return None
    policy, value = weights[names[0]], weights[names[-1]]
    params = {} if value == policy else dict(value_model=value)
    if how == 'sym':
        params['mirror'] = True
    if how.startswith('puct'):
        return player('mcts', dict(params, simulations=int(how[4:])), dict(type='top_k', k=1), policy)
    return player('dqn', params, dict(type='top_k', k=1), policy)


# ---- games -------------------------------------------------------------------------------------------------------------

def arena_block(path):
    """One block file -> [(first player id, second, opening number or None, winner 0/1/2, ending, moves)]."""
    block = load(path)
    out = []
    for g in block['games']:
        winner = 0 if g['winner'] is None else (1 if g['winner'] == g['p1'] else 2)
        # In a self-match both names are equal; the last mover wins by reaching the goal.
        if winner and g['p1'] == g['p2']:
            winner = g['final_state']['winner']
        out.append((g['p1'], g['p2'], None if block['control'] else block['opening_id'], winner, g['termination'],
                    bytes(map(action_id, g['actions']))))
    return out


def side_game(g):
    """-> (the model plays first, opening number, winner 0/1/2, ending, moves)."""
    winner = 0 if g['result'] == 0 else (g['seat'] if g['result'] == 1 else 3 - g['seat'])
    return g['seat'] == 1, g['op'], winner, 'goal' if winner else 'move_limit', bytes(g['moves'])
