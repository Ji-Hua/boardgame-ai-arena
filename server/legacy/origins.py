"""Where the data of an old training came from, how it was trained and how that went, read from the files it left.

Every function returns the same plain records (see ``blank``); server/shapes.py describes the recipes in them.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re

import yaml

from .read import KNOWN, lines, load

VERSION = 6  # raise it after a change here: every old training is then read again


def blank():
    """data: datasets the run produced; uses: {dataset id: weight}; tests: [(model part, dataset, {metric: (value, before)}, positions)]."""
    return dict(recipe={}, cost={}, data=[], uses={}, tests=[], progress=None)


def clean(value):
    """Without the settings the old record does not have."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if v is not None and v != [] and v != {}}
    return [clean(v) for v in value] if isinstance(value, list) else value


def optional(path):
    return load(path) if path.is_file() else {}


def search(config, algorithm='puct', **more):
    return dict(algorithm=algorithm, simulations=config['simulations'], c_puct=config.get('c_puct') if algorithm == 'puct' else None, max_depth=config.get('max_depth'),
                root_noise=config.get('noise_fraction') if algorithm == 'puct' else None, **more)


def opponent(spec):
    """An old opponent setting -> [{name, share}]."""
    if isinstance(spec, str):
        mixed = re.findall(r'([a-z_]+(?:\(d=\d\))?):([\d.]+)', spec)
        return [dict(opponent(name)[0], share=float(share)) for name, share in mixed] or \
            [dict(name={'random_legal': 'Random', 'greedy': 'Greedy', 'pawn_random': 'Random pawn moves', 'dummy': 'Random pawn moves'}.get(spec, re.sub(r'minimax(?:_d|\((?:d|depth)=)(\d)\)?', r'Minimax D\1', spec)))]
    if spec.get('opponents'):
        total = sum(o.get('weight', 1) for o in spec['opponents'])
        return [dict(opponent(o)[0], share=round(o.get('weight', 1) / total, 3)) for o in spec['opponents']]
    kind = spec.get('type') or spec.get('name') or ''
    return [dict(name=f"Minimax D{spec['depth']}")] if kind == 'minimax' and spec.get('depth') else opponent(kind)


# ---- jobs and early runs that keep a training configuration ---------------------------------------------------------------

def alphazero(id, spec, folder):
    """Search-based training: games of a network searching, then a policy or a value fitted to them."""
    az, t, out = spec['alphazero'], spec['training'], blank()
    result, calibration = optional(folder / 'result.json'), optional(folder / 'calibration.json')
    reports = load(folder / 'distillation.json') if (folder / 'distillation.json').is_file() else []
    parent = az.get('parent_sha256') or optional(folder / 'initialization.json').get('parent_sha256')
    totals, phase, sims = result.get('totals', {}), az['phase'], az['search']
    searches = [search(sims)]
    if az.get('targets'):
        g = az['targets'].get('gumbel', {})
        searches.append(search(sims, 'gumbel', considered=g.get('max_considered', 16)))
    stored = {re.search(r'/jobs/runs/([^/]+)/', f)[1] for key in ('calibration_data', 'distillation_data') if isinstance(az.get(key), list) for f in az[key]}
    stored |= {az[key]['job'] for key in ('calibration_data_from', 'distillation_data_from') if isinstance(az.get(key), dict) and az[key].get('job')}
    out['uses'] = {f'{job}/games': 1 for job in sorted(stored)}
    rows = [r for r in lines(folder / 'az-metrics.jsonl') if 'totals' in r] if (folder / 'az-metrics.jsonl').is_file() else []
    seen = totals or (rows[-1]['totals'] if rows else {})
    plays = not (stored and (phase == 'distillation' or not az.get('calibration_search')) or calibration.get('source'))
    searching = phase != 'calibration' or bool(az.get('calibration_search'))
    if plays and seen.get('games'):
        start, players = az.get('start_positions') or {}, [dict(model=parent, searches=searches if searching else None)]
        out['data'].append(dict(
            id=f'{id}/games', games=seen.get('games'), positions=seen.get('training_examples') or seen.get('env_plies'),
            path=str(folder / 'training-data') if (folder / 'training-data').is_dir() else None,
            recipe=dict(kind='self-play', players=players, teachers=players if searching and phase == 'distillation' else None,
                        opponents=[dict(name='itself')] if searching or az.get('calibration_greedy') is False else [dict(name='itself', share=.5), dict(name='Greedy', share=.5)],
                        random_start=az.get('random_prefix_max'), start_share=start.get('fraction'), start_from='recorded evaluation games' if start else None,
                        sampled_moves=az.get('temperature_plies') if searching else None, max_moves=az.get('max_plies'), labels=['outcome'] if phase == 'calibration' else ['visits', 'outcome'] if phase != 'distillation' else ['visits'])))
        out['uses'][f'{id}/games'] = 1
    r = out['recipe'] = dict(start='model', parent=parent, seed=t.get('seed'), reflections=True, weight_decay=az.get('weight_decay'), optimizer='AdamW')
    if phase == 'calibration':
        r |= dict(method='value', trains='value', targets=['outcome'], lr=[az.get('calibration_lr')], batch=t.get('batch_size'), epochs=az.get('calibration_epochs'),
                  updates=calibration.get('gradient_updates'), kept='lowest held-out error', loss='mean squared error')
        if calibration.get('heldout'):
            before = calibration.get('parent_head_heldout') or {}
            out['tests'].append(('', 'held-out games', {'mse': (calibration['heldout']['mse'], before.get('mse')),
                                                        'sign': (calibration['heldout'].get('sign_accuracy_nondraw'), before.get('sign_accuracy_nondraw'))}, calibration.get('validation_examples')))
    elif phase == 'distillation':
        students = az.get('students') or []
        same = lambda key: len({json.dumps(s.get(key)) for s in students}) < 2
        r |= dict(method='distillation', trains='policy', targets=sorted({'gumbel' if s.get('target') == 'gumbel' else 'visits' for s in students}, reverse=True),
                  teacher=dict(model=parent, searches=searches), lr=sorted({s['lr'] for s in students}), batch=t.get('batch_size'), epochs=max((s['epochs'] for s in students), default=None),
                  loss='cross-entropy', kept={'top1': 'highest held-out agreement', 'sym_top1': 'highest held-out agreement over four reflections'}.get(next((s.get('select') for s in students if s.get('select')), None), 'lowest held-out loss'),
                  variants=[dict(name=s['name'], changes={k: v for k, v in s.items() if k not in ('name', 'epochs') and not same(k)}) for s in students] if len(students) > 1 else None)
        for report in reports:
            new, old = report['heldout'], report.get('parent_heldout') or {}
            out['tests'].append((report['student']['name'], 'held-out games', {k: (new[m], old.get(m)) for k, m in (('kl', 'kl'), ('top1', 'top1_agreement'), ('top5', 'top5_agreement'), ('walls', 'wall_top1_agreement')) if m in new},
                                 report.get('validation_examples')))
        r['updates'] = max((x.get('gradient_updates') or 0 for x in reports), default=0) or None
    else:
        r |= dict(method='self-play', trains='both', targets=['visits', 'outcome'], teacher=dict(model=None, searches=searches), lr=[t.get('lr')], batch=t.get('batch_size'),
                  updates=result.get('gradient_updates'), value_weight=az.get('value_weight'), loss='cross-entropy and squared error')
    gpu = result.get('gpu_cuda_event_seconds') or {}
    playing = rows[-1].get('seconds') if plays and rows else None
    total = result.get('total_wall_seconds')
    # Self-play with learning in between has one time for both; otherwise what is left after the games is the fit with its checks.
    out['cost'] = dict(seconds=total - playing if total and playing and phase != 'selfplay' else total, gpu_seconds=round(sum(v for k, v in gpu.items() if not k.startswith('search')), 1) or None,
                       gpu_search_seconds=round(sum(v for k, v in gpu.items() if k.startswith('search')), 1) or None, students=len(az.get('students') or []) or None)
    if out['data']:
        out['data'][0]['seconds'] = playing
        out['progress'] = dict(done=seen['games'], total=t.get('episodes'), unit='games', per_second=seen['games'] / playing if playing else None, updated=(folder / 'az-metrics.jsonl').stat().st_mtime if rows else 0)
    return out


def imitation(id, spec, folder):
    """Copying the moves of Minimax from a stored set of games."""
    t, d, out = spec['training'], spec['distillation'], blank()
    result, held = optional(folder / 'result.json'), optional(folder / 'heldout-d2.json')
    data = result.get('dataset') or optional(folder / 'dataset.json')
    c, key = data.get('config', {}), 'minimax-games-20261020'
    teacher = dict(name=f"Minimax D{d['depth']}")
    out['data'].append(dict(id=key, games=data.get('completed_games'), positions=data.get('training_positions'), seconds=data.get('generation_seconds'), path=d['dataset'],
                            recipe=dict(kind='games', players=[dict(name='Minimax D1'), dict(name='Minimax D2')], opponents=[dict(name='itself')], teachers=[dict(name='Minimax D1'), dict(name='Minimax D2')],
                                        random_start=c.get('random_prefix_max'), random_moves=c.get('exploration'), max_moves=c.get('max_plies'), labels=['move'])))
    out['uses'][key] = 1
    out['recipe'] = dict(method='imitation', start='random', trains='policy', targets=['move'], teacher=teacher, optimizer='AdamW', lr=[t['lr']], batch=t['batch_size'], updates=d['updates'], loss='cross-entropy', reflections=True, seed=t.get('seed'))
    if held.get('strict_action_agreement') is not None:
        out['tests'].append(('', 'new Minimax D2 games', {'top1': (held['strict_action_agreement'], None), 'optimal': (held.get('equivalent_optimal_action_rate'), None)}, held.get('positions')))
    rows = list(lines(folder / 'distillation-metrics.jsonl')) if (folder / 'distillation-metrics.jsonl').is_file() else []
    out['cost'] = dict(seconds=next((r[k] for r in reversed(rows) for k in ('seconds', 'elapsed_seconds', 'training_wall_seconds') if k in r), None))
    return out


METHODS = dict(dagger='dagger', ppo='ppo', ppo_imitation='ppo', selfplay_ppo='ppo', double_dqn='dqn', dqn='dqn')


def warm_start(path):
    """The SHA-256 of the weights a run started from. The name of a catalogued file is its SHA-256."""
    path = Path(path) if path else None
    named = path and re.fullmatch('[0-9a-f]{64}', path.stem)
    return path.stem if named else hashlib.sha256(path.read_bytes()).hexdigest() if path and path.is_file() else None


def reinforcement(id, spec, folder):
    """Learning from the outcome of its own games: DQN and PPO, with or without somebody showing moves."""
    t, out, result = spec.get('training') or spec, blank(), optional(folder / 'result.json')
    research, demo, guide = spec.get('research') or {}, spec.get('demonstrations'), spec.get('teacher')
    start, totals = optional(folder / 'initialization.json'), result.get('totals') or {}
    algorithm, mode = research.get('method') or t.get('algorithm') or 'dqn', start.get('mode') or research.get('initialization')
    warm = warm_start(t.get('warm_start_checkpoint'))
    fresh = mode in ('random', 'fresh') or not (start.get('parent_sha256') or research.get('parent_sha256') or warm)
    parent = None if fresh else start.get('parent_sha256') or research.get('parent_sha256') or warm
    log = folder / 'metrics.jsonl'
    rows = [x for x in lines(log) if 'episode' in x] if log.is_file() else from_log(folder / 'train.log')[1] if (folder / 'train.log').is_file() else []
    last = rows[-1] if rows else {}
    games = totals.get('completed_games') or result.get('total_episodes') or last.get('episode')  # never the number that was only planned
    r = out['recipe'] = dict(method=METHODS.get(algorithm, algorithm), start='random' if fresh else 'convolutions' if mode == 'conv_only' else 'model', parent=parent,
                             trains='policy' if algorithm in ('ppo', 'ppo_imitation', 'selfplay_ppo', 'dagger') else 'q', optimizer='AdamW' if spec.get('training') else 'Adam',
                             lr=[t.get('lr')], batch=t.get('batch_size'), updates=result.get('updates') or totals.get('gradient_updates') or result.get('total_optimizer_steps'),
                             reward={'terminal': 'win or loss', 'distance_delta': 'win or loss, and the change of both shortest paths', 'potential_shaping': 'win or loss, and a path potential'}.get(t.get('reward_mode'), t.get('reward_mode')),
                             discount=t.get('gamma') if algorithm not in ('dagger',) else None, seed=t.get('seed'),
                             targets={'dagger': ['move'], 'ppo': ['outcome'], 'ppo_imitation': ['outcome', 'move'], 'selfplay_ppo': ['outcome']}.get(algorithm, ['td']),
                             loss={'dagger': 'cross-entropy', 'ppo': 'clipped policy gradient', 'selfplay_ppo': 'clipped policy gradient', 'ppo_imitation': 'clipped policy gradient and 0.3 × cross-entropy'}.get(algorithm, 'double DQN' if algorithm == 'double_dqn' else 'DQN'))
    if demo:  # offline: only the recorded games of Greedy are learned from
        data = optional(folder / 'dataset.json')
        r |= dict(teacher=dict(name='Greedy'), targets=['td', 'move'], updates=demo.get('updates'), reward='win or loss, and the change of both shortest paths')
        out['data'].append(dict(id=f'{id}/games', games=data.get('completed_games') or demo.get('episodes'), positions=data.get('training_transitions'), seconds=data.get('generation_seconds'),
                                recipe=dict(kind='games', players=[dict(name='Greedy')], opponents=[dict(name='itself')], teachers=[dict(name='Greedy')], random_start=demo.get('random_prefix_max'),
                                            random_moves=demo.get('exploration'), max_moves=demo.get('max_plies'), labels=['move', 'outcome'])))
    elif games:
        schedule = t.get('train_opponent_schedule')
        rivals = [o for step in schedule for o in opponent(step['opponent'])] if schedule else \
            [dict(name='its own earlier versions')] if algorithm == 'selfplay_ppo' else opponent(t.get('train_opponent_cfg') or t.get('opponent') or 'random_legal')
        if schedule:
            rivals = [dict(name=n) for n in dict.fromkeys(o['name'] for o in rivals)]
        shown = dict(name=f"Minimax D{guide['depth']}") if guide else dict(name='Minimax D2') if algorithm in ('dagger', 'ppo_imitation') else None
        if shown:
            r['teacher'] = shown
        out['data'].append(dict(id=f'{id}/games', games=games, positions=totals.get('learner_steps') or totals.get('learner_transitions') or result.get('total_env_steps') or last.get('step') or last.get('steps'), seconds=totals.get('training_wall_seconds'),
                                recipe=dict(kind='while learning', players=[dict(name='the learner')], opponents=rivals, schedule=bool(schedule) or None, teachers=[shown] if shown else None,
                                            random_start=research.get('random_prefix_max'), random_moves=t.get('epsilon_start') if r['trains'] == 'q' else None, random_moves_end=t.get('epsilon_end') if r['trains'] == 'q' else None,
                                            max_moves=research.get('max_plies') or t.get('max_steps_per_episode'), labels=r['targets'])))
    if out['data']:
        out['uses'][f'{id}/games'] = 1
    seconds = totals.get('training_wall_seconds')
    out['cost'] = dict(seconds=seconds, gpu_seconds=round(sum((result.get('gpu_cuda_event_seconds') or {}).values()), 1) or None)
    if last and t.get('episodes') and log.is_file():
        out['progress'] = dict(done=last['episode'], total=t['episodes'], unit='games', per_second=None, updated=log.stat().st_mtime)
    return out


def from_log(path):
    """The settings the earliest runs only printed at the top of their log, and their progress lines -> (settings, rows)."""
    text = path.read_text(errors='replace')
    head, spec = text[:6000], {}
    for key, pattern, kind in (('episodes', r'Training — (\d+) episodes', int), ('batch_size', r'\bbatch=(\d+)', int), ('lr', r'\blr=([\d.e-]+)', float), ('gamma', r'\bgamma=([\d.]+)', float),
                               ('epsilon_start', r'epsilon: ([\d.]+)→', float), ('epsilon_end', r'epsilon: [\d.]+→([\d.]+)', float), ('algorithm', r'algorithm=(\w+)', str),
                               ('opponent', r'  opponent: (.+)', str), ('reward_mode', r'reward_mode: (\w+)', str)):
        found = re.search(pattern, head)
        if found:
            spec[key] = kind(found[1].strip())
    rows = [dict(episode=int(episode), **{k: float(v) for k, v in re.findall(r'\b(avg_\w+|steps|eps) +([+-]?[\d.]+)', rest)}) for episode, rest in re.findall(r'^ +ep +(\d+)/\d+ \|(.*)$', text, re.M)]
    return spec, rows


def summary(path):
    """The summary the first trainings printed at the end of their log -> (network, [(episode, opponent, games, wins, draws, losses)]),
    or None if there is none. An evaluation of the final model that repeats the last periodic one is not counted again."""
    text = path.read_text(errors='replace')
    start = text.rfind('\n{')
    if start < 0:
        return None
    try:
        found = json.loads(text[start + 1:])
    except ValueError:
        return None
    if not isinstance(found, dict) or 'total_episodes' not in found:
        return None
    arch = found.get('model_arch') or 'mlp'  # the first trainings knew only the MLP and did not say so
    layers = found.get('cnn_channels') if arch == 'cnn' else found.get('hidden_layers') or ([256, 256] if 'obs_size=292' in text[:3000] else None)
    parameters = found.get('parameter_count')
    if parameters is None and arch == 'mlp' and layers:  # 292 inputs, the hidden layers, 209 actions
        widths = [292, *layers, 209]
        parameters = sum(a * b + b for a, b in zip(widths, widths[1:]))
    network = dict(arch=arch, layers=layers, parameters=parameters, observation=found.get('observation_version') or 'dqn_obs_v1')
    checks = {}
    for e in found.get('periodic_evals') or []:
        if e.get('episode') is not None and e.get('num_games'):
            checks[e['episode'], e['opponent_id']] = (e['num_games'], e['wins'], e['draws'], e['losses'])
    final = found.get('evaluation') or {}
    if final.get('num_games') and (found['total_episodes'], final.get('opponent_id')) not in checks:
        checks[found['total_episodes'], final['opponent_id']] = (final['num_games'], final['wins'], final['draws'], final['losses'])
    return network, [(episode, opponent, *counts) for (episode, opponent), counts in sorted(checks.items())]


def recorded(id, folder, text=None):
    """One training from its folder; text: the configuration a job was started with. None if nothing readable is there."""
    inner = folder / 'experiment' if (folder / 'experiment').is_dir() else folder
    spec = None
    for path in (folder / 'job-experiment.json', inner / 'experiment.json'):
        if path.is_file():
            spec = load(path)
            break
    if spec is None:
        path = next((p for p in (inner / 'config.yaml', folder / 'job-config.yaml') if p.is_file()), None)
        text = path.read_text() if path else text
        if not text and (folder / 'train.log').is_file():
            spec, _ = from_log(folder / 'train.log')
            text = json.dumps(spec)
        if not text:
            return None
        try:
            spec = json.loads(text)
        except ValueError:
            spec = yaml.safe_load(text)
    if not isinstance(spec, dict) or not spec.get('training') and not spec.get('episodes'):
        return None
    if spec.get('training') is None and not spec.get('opponent'):  # the first runs knew no other opponent
        spec['opponent'] = 'random_legal'
    out = alphazero(id, spec, inner) if spec.get('alphazero') else imitation(id, spec, inner) if spec.get('distillation') else reinforcement(id, spec, inner)
    return {k: clean(v) if k in ('recipe', 'cost', 'data') else v for k, v in out.items()}


# ---- the two side experiments ---------------------------------------------------------------------------------------------------

JOBS = dict(R0='job-20261209-205650-dfc99a', R1='job-20261210-151742-623179', R2='job-20261211-065554-f8c0c1', R3='job-20261212-040013-2f652e', R4='job-20261212-132756-23bde8')
SETS = {  # gen.sh, n2data.sh, n3data.sh and n4data.sh: name -> (student, teacher's policy, teacher's value, mirrored)
    'N1': ('cap:res15x128-pool', '518e', 'baf8', True), 'N2': ('w1d-hard-best', '518e', 'baf8', True),
    'N3': ('w4a', 'w4a', 'w4a', False), 'N4': ('w5big', 'w4a', 'w4a', False)}
WHOM = {'2': 'Minimax D2', '3': 'Minimax D3', 'self': 'itself'}


def generated(logs, weights):
    """The data sets N1, N2, ... of the big-network experiment -> [dataset]."""
    out = []
    for name, (student, policy, value, mirror) in SETS.items():
        path, shards = logs / f'bn-gen-{name}.log', {}
        if not path.is_file():
            continue
        for whom, games, labels, seconds in re.findall(rf'^DONE {name} (\w+) (\d+) games won \d+ labels (\d+) skipped \d+ (\d+)s', path.read_text(), re.M):
            part = shards.setdefault(whom, [0, 0, 0])
            part[0], part[1], part[2] = part[0] + int(games), part[1] + int(labels), max(part[2], int(seconds))
        if not shards:
            continue
        player = weights.get(student)
        teacher = dict(model=weights.get(policy), value=weights.get(value) if value != policy else None, searches=[dict(algorithm='puct', simulations=400, c_puct=1.5, mirror=mirror or None)])
        games = sum(p[0] for p in shards.values())
        out.append(clean(dict(id=f'bignet/{name}', name=name, games=games, positions=sum(p[1] for p in shards.values()), seconds=sum(p[2] for p in shards.values()), created=path.stat().st_mtime,
                              recipe=dict(kind='games', players=[dict(model=player)], teachers=[teacher], opponents=[dict(name=WHOM[w], share=round(p[0] / games, 3)) for w, p in shards.items()],
                                          random_moves=.1, max_moves=300, labels=['visits', 'search value', 'outcome'], excluded='openings used for evaluation; most positions that were already decided'))))
    return out


def big_logs(logs):
    """{run: {config, train, heldout, steps, rows, done}} from the training logs of the big networks."""
    out = {}
    for path in sorted(logs.glob('bn-w*.log')):
        text = path.read_text()
        for name, config, train, heldout, steps in re.findall(r"^([\w-]+) (\{.*?\}\}?.*?\}?) train (\d+) heldout (\d+) params \d+ steps (\d+)$", text, re.M):
            out[name] = dict(config=ast.literal_eval(config), train=int(train), heldout=int(heldout), steps=int(steps), rows=[], done=f'\nDONE {name}\n' in text, updated=path.stat().st_mtime)
        for row in lines(path):
            if row.get('run') in out and 'epoch' in row:
                out[row['run']]['rows'].append(row)
    return out


def big(name, config, log):
    """One big network: from scratch, on the search results in several data sets at once."""
    out, rows = blank(), (log or {}).get('rows') or []
    c = {**config, **((log or {}).get('config') or {})}
    out['uses'] = {f'{JOBS[s]}/games' if s in JOBS else f'bignet/{s}': w for s, w in c['sets'].items()}
    out['recipe'] = dict(method='distillation', start='random', trains='both' if c.get('value') else 'policy', targets=['visits', 'search value', 'outcome'] if c.get('value') else ['visits'],
                         optimizer='AdamW', lr=[c.get('lr')], schedule='constant' if c.get('sched') == 'const' else 'warm-up, then cosine', batch=c.get('batch'), epochs=c.get('epochs'), updates=(log or {}).get('steps'),
                         weight_decay=c.get('wd'), value_weight=c.get('value') or None, average=c.get('ema') or None, reflections=True, seed=c.get('seed'), loss='cross-entropy and squared error' if c.get('value') else 'cross-entropy',
                         focus='positions where the search changed the move are drawn more often' if c.get('contested') else None, kept='last epoch')
    if rows:
        last = rows[-1]
        out['cost'] = dict(seconds=last['min'] * 60, seconds_per_epoch=last['min'] * 60 / last['epoch'], positions_per_second=log['train'] * last['epoch'] / (last['min'] * 60) if last['min'] else None)
        out['tests'].append(('', 'held-out games', {k: (last[m], None) for k, m in (('kl', 'kl'), ('top1', 'top1'), ('mse', 'vmse')) if last.get(m) and (m != 'vmse' or c.get('value'))}, log['heldout']))
        out['progress'] = dict(done=last['epoch'], total=c.get('epochs'), unit='epochs', per_second=last['epoch'] / (last['min'] * 60) if last['min'] else None, updated=log['updated'])
    return {k: clean(v) if k in ('recipe', 'cost', 'data') else v for k, v in out.items()}


def capacity(path):
    """{variant: record} of the capacity study."""
    out = {}
    for text in re.findall(r'^RESULT (\{.*\})$', path.read_text(), re.M) if path.is_file() else []:
        r, o = json.loads(text), blank()
        start = r['variant'] == 'teacher-init'
        o['uses'] = {f'{JOBS[s]}/games': 1 for s in ('R4', 'R3')}
        o['recipe'] = clean(dict(method='distillation', start='model' if start else 'random', parent=KNOWN['8bae'] if start else None, trains='policy', targets=['visits'], optimizer='AdamW', lr=[1e-4 if start else 1e-3],
                                 schedule='constant', batch=256, epochs=len(r['sym_by_epoch']) - 1, weight_decay=1e-4, reflections=True, seed=42, loss='cross-entropy', kept='highest held-out agreement over four reflections'))
        o['cost'] = dict(seconds=r['minutes'] * 60, seconds_per_epoch=r['minutes'] * 60 / (len(r['sym_by_epoch']) - 1))
        o['tests'] = [('', 'held-out games', {'top1': (r['best_top1'], None), 'reflected': (r['best_sym'], None), 'walls': (r['best_sym_wall'], None)}, None)]
        o['forward_ms'] = r['gpu_ms_per_single_forward']
        out[r['variant']] = o
    return out
