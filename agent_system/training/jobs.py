"""Platform Job entrypoints, executed inside a Job container.

``python -m agent_system.training.jobs /job/job.json`` runs one registered
entrypoint with the Job's source snapshot as the working directory and writes
everything to the Job run directory (``/job/run``):

* ``events.jsonl`` - started / checkpoint / finished / failed events;
* the entrypoint's own artifacts (for training: ``config.yaml``,
  ``metrics.jsonl``, ``eval_results.jsonl``, ``checkpoints/``), which keep the
  existing training artifact contract so the Training workspace reads them;
* ``manifest.json`` - every produced checkpoint with its SHA-256, metadata and
  output semantics, used by the controller to register immutable copies.

On SIGTERM (a cancellation or timeout; ``docker run --init`` forwards ``docker stop``) a training entrypoint stops
its trainer, lists the checkpoints already written in a manifest marked ``interrupted`` (files that cannot be
loaded, e.g. cut off mid-write, are skipped and named) and exits with 143, so the controller can register them.

``ENTRYPOINTS`` is plain metadata and imports nothing heavy, so the controller
can validate submissions without torch.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ENTRYPOINTS = {
    'train_dqn': dict(
        kind='train', gpu=True, format='yaml', title='DQN / CNN-DQN 训练',
        templates='agent_system/training/configs/dqn', template_pattern=r'[^/]+\.ya?ml',
        description='scripts/train_dqn.py with the submitted YAML. checkpoint_dir and device are set by the Job.'),
    'train_cnn_experiment': dict(
        kind='train', gpu=True, format='json', title='CNN 研究实验（蒸馏 / PPO / DAgger / DDQN / AlphaZero-lite）',
        templates='agent_system/training/configs', template_pattern=r'cnn_[^/]+/[^/]+\.json',
        description='scripts/train_cnn_repair.py with the submitted experiment JSON, including per-checkpoint '
                    'diagnosis. output, checkpoint_dir and device are set by the Job; input paths must be under the data root.'),
    'run_arena_matrix': dict(
        kind='evaluate', gpu=False, format='json', title='门槛评测（Arena 评测批次）',
        template={'candidates': [], 'names': {}, 'gate': 'gate-v3', 'workers': 4},
        description='Registered checkpoints against a versioned gate protocol with scripts/run_benchmark_matrix.py. A candidate '
                    'is a full SHA or {"sha256", "name", "search": {"simulations": 100}} for PUCT over a checkpoint with a '
                    'calibrated value head; "search": {..., "algorithm": "gumbel"} searches with Gumbel AlphaZero instead '
                    '(optional max_considered, default 16, gumbel_scale and seed); "backend": "rust" runs either search with its tree in '
                    'the Rust engine (same results, PUCT bit-identical); "search": {..., "value": "path-v1"} keeps the policy priors and uses the fixed '
                    'shortest-path leaf value instead (any policy-logit checkpoint). gate-v3 (default): gate-v2\'s 200 '
                    'paired openings against Random, Greedy, Minimax D2, a tie-randomised D2 and the frozen D2 CNN; '
                    'read wins and decisive_win_rate, not cycle draws. gate-v2: 200 fresh paired openings '
                    '(gate-v1: 25). A complete result is '
                    'published as a new ladder season named by the Job id.'),
    'diagnose_checkpoint': dict(
        kind='evaluate', gpu=False, format='json', title='Checkpoint 诊断（开发对局 + 战术题）',
        template={'checkpoints': [], 'book': '/home/jihua/quoridor-data/arena/cnn-architecture-20261021-213018/manifest.json',
                  'max_plies': 300, 'probe_suites': ['immediate-win/v1', 'must-block/v1']},
        description='agent_system.evaluation.cnn_diagnostics.diagnose_checkpoint on registered checkpoints (full SHA): '
                    'paired development games on a locked book plus versioned probe suites published under '
                    '<data root>/probes. Development results are not holdout.'),
    'evaluate_checkpoints': dict(
        kind='evaluate', gpu=False, format='json', title='Checkpoint 评测',
        template={'checkpoints': [], 'opponents': [{'name': 'greedy', 'type': 'greedy'},
                                                   {'name': 'minimax_d1', 'type': 'minimax', 'depth': 1}],
                  'games_per_opponent': 20, 'max_steps': 3000, 'seed': 42},
        description='Registered checkpoints (full SHA) against fixed opponents; DQN checkpoint agents, argmax.'),
    'collect_holdout': dict(
        kind='collect', gpu=False, format='json', title='Holdout 数据集采集（D2 标注，排除训练局面）',
        template={'training_state_keys': '/home/jihua/quoridor-data/experiments/cnn-distillation-20261020/shared-data/training-state-keys.json',
                  'seed': None, 'episodes': 200, 'workers': 4, 'max_plies': 3000, 'random_prefix_max': 24,
                  'exploration': 0.2, 'random_pawn_probability': 0.7},
        description='agent_system.training.dqn.distillation.collect_heldout_dataset: fresh D2-labelled games of a new '
                    'source-game family (heldout-<seed>), dropping every position whose symmetry group is in the training '
                    'state keys. Choose a seed no Job has used (the controller refuses repeats; 2026102102 was the '
                    'architecture benchmark holdout). Writes heldout/heldout.pt and dataset.json with SHA-256s.'),
    'evaluate_holdout': dict(
        kind='evaluate', gpu=False, format='json', title='D2 留出集评测（动作一致率）',
        template={'checkpoints': [], 'dataset': '', 'dataset_sha256': None},
        description='agent_system.evaluation.holdout on registered CNN checkpoints (full SHA): strict D2 action agreement, '
                    'equivalent-optimal action rate, D1 agreement, immediate wins taken, and cross-entropy for policy logits, '
                    'on a collect_holdout dataset under the data root (dataset_sha256 pins it). For final comparisons only: '
                    'tuning on a holdout makes it no longer independent, and every evaluation of a dataset is counted.'),
    'diagnose_play': dict(
        kind='evaluate', gpu=False, format='json', title='对局诊断（为什么输给参照对手）',
        template={'gate_jobs': [], 'agents': [], 'reference': 'minimax_d2', 'models': {}, 'max_choice_positions': 1500},
        description='agent_system.evaluation.play_diagnosis over the recorded games of finished run_arena_matrix Jobs '
                    '(gate_jobs: Job ids): wall usage and path-race gain per side and game phase, where each policy '
                    'network in models ({"name": full SHA}) ranks the moves the deterministic reference actually played, '
                    'and the reference\'s recomputed choice on a bounded sample of each candidate\'s positions. '
                    'Writes play-diagnosis.json, shown on the Job page.'),
    'evaluate_policy_heldout': dict(
        kind='evaluate', gpu=False, format='json', title='策略留出评测（与老师搜索的一致率）',
        template={'data_job': '', 'models': {}},
        description='agent_system.evaluation.policy_heldout: every model in models ({"name": full SHA}) is scored on '
                    'the held-out games (episode % 5 == 0) recorded by an AlphaZero-lite Job (data_job): KL and '
                    'cross-entropy to the teacher\'s visit distributions, top-1/3/5 agreement with its most visited '
                    'move, and the same on positions where that move is a wall. Writes policy-heldout.json.'),
    'evaluate_search_probe': dict(
        kind='evaluate', gpu=False, format='json', title='搜索探针（低先验关键墙的发现率）',
        template={'gate_jobs': [], 'agents': [], 'reference': 'minimax_d3', 'models': {},
                  'searches': [{'algorithm': 'none'}, {'algorithm': 'puct', 'simulations': 50},
                               {'algorithm': 'gumbel', 'simulations': 50}],
                  'positions': 600, 'min_gain': 2, 'seed': 0, 'workers': 12},
        description='agent_system.evaluation.search_probe: on the deterministic reference opponent\'s own positions in '
                    'finished run_arena_matrix Jobs (gate_jobs, games against agents), every model ({"name": full SHA}, '
                    'policy and value fixed) searches with each setting (none = policy argmax, puct or gumbel with '
                    'simulations; gumbel also max_considered, gumbel_scale, seed). Reports, by the prior rank of the '
                    'reference move, how often the search plays it and visits it, on walls gaining at least min_gain in '
                    'the path race and on all positions. Writes search-probe.json.'),
}
HOLDOUT_KNOBS = dict(episodes=(1, 5000), workers=(1, 12), max_plies=(1, 3000), random_prefix_max=(0, 200))
CHECKPOINT_METADATA = ('checkpoint_id', 'agent_id', 'episode_count', 'training_step', 'observation_version',
                       'action_space_version', 'action_count', 'created_at', 'model_config')


INTERRUPTED_EXIT = 143


class Interrupted(Exception):
    """Raised in the Job process by SIGTERM."""


def _terminate(signum, frame):
    raise Interrupted()


class Events:
    def __init__(self, run: Path):
        self.path = run / 'events.jsonl'

    def emit(self, event: str, **fields):
        with self.path.open('a') as stream:
            stream.write(json.dumps(dict(time=time.time(), event=event, **fields)) + '\n')


def sha256(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def infer_semantics(metadata: dict) -> str | None:
    algorithm = str((metadata.get('model_config') or {}).get('algorithm') or '')
    if not algorithm:
        return None
    return 'q_values' if 'dqn' in algorithm else 'policy_logits'


def write_manifest(run: Path, semantics: str | None, directory: Path | None = None, known: dict | None = None,
                   interrupted: bool = False) -> list[dict]:
    """List checkpoints; semantics come from the caller, a diagnosis of the same SHA, or the recorded algorithm.
    After an interruption a checkpoint that cannot be loaded is skipped (and named) instead of failing."""
    import torch
    rows, skipped = [], []
    for path in sorted((directory or run / 'checkpoints').glob('*.pt')):
        try:
            raw = torch.load(path, map_location='cpu', weights_only=True)
        except Exception:
            if not interrupted:
                raise
            skipped.append(str(path.relative_to(run)))
            continue
        metadata = {k: raw.get(k) for k in CHECKPOINT_METADATA}
        digest = sha256(path)
        rows.append(dict(file=str(path.relative_to(run)), sha256=digest, metadata=metadata,
                         output_semantics=semantics or (known or {}).get(digest) or infer_semantics(metadata)))
    manifest = dict(checkpoints=rows)
    if interrupted:
        manifest.update(interrupted=True, skipped=skipped)
    (run / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return rows


def dqn_manifest(job: dict, run: Path, interrupted: bool = False) -> list[dict]:
    import yaml
    algorithm = str((yaml.safe_load(job['config']) or {}).get('algorithm', 'dqn'))
    return write_manifest(run, 'q_values' if 'dqn' in algorithm else None, interrupted=interrupted)


def cnn_manifest(job: dict, run: Path, interrupted: bool = False) -> list[dict]:
    output = run / 'experiment'
    diagnoses = output / 'diagnoses.json'
    try:
        known = {d['sha256']: d.get('output_semantics') for d in json.loads(diagnoses.read_text())} if diagnoses.exists() else {}
    except ValueError:  # rewritten after every checkpoint; may be cut off by the interruption
        known = {}
    return write_manifest(run, None, output / 'checkpoints', known, interrupted=interrupted)


def train_dqn(job: dict, run: Path, events: Events):
    import yaml
    config = yaml.safe_load(job['config'])
    if not isinstance(config, dict):
        raise ValueError('train_dqn config must be a YAML mapping')
    device = 'cuda' if job['resources'].get('gpu') else 'cpu'
    config.update(checkpoint_dir=str(run / 'checkpoints'), device=device)
    # The replay writer records agent_id as the run id, and the research API only serves replays whose
    # run id is the run directory, i.e. the Job id. A template agent_id is kept in the events.
    template_agent = config.get('agent_id')
    config['agent_id'] = job['id']
    path = run / 'job-config.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    events.emit('process', command='scripts/train_dqn.py', device=device, template_agent_id=template_agent)
    subprocess.run([sys.executable, '-u', 'scripts/train_dqn.py', '--config', str(path),
                    '--checkpoint-dir', config['checkpoint_dir'], '--device', device], check=True)
    return dqn_manifest(job, run)


def registered_checkpoint(data_root, ref):
    """Full SHA of the checkpoint an earlier Job registered: ``{"job": <id>, "student": <name>?}``. A distillation
    Job registers one checkpoint per student (catalog id ``..._ep<N>-<student>``); other Jobs register one."""
    if not isinstance(ref, dict) or not isinstance(ref.get('job'), str) or set(ref) - {'job', 'student'}:
        raise ValueError('parent_from must be {"job": <Job id>, "student"?: <student name>}')
    catalog = json.loads((Path(data_root) / 'catalog-jobs.json').read_text())
    rows = [m for m in (catalog['models'] if isinstance(catalog, dict) else catalog) if m.get('training_job') == ref['job']]
    if ref.get('student') is not None:
        rows = [m for m in rows if m['id'].endswith('-' + ref['student'])]
    if len(rows) != 1:
        raise ValueError(f'parent_from {ref} matches {len(rows)} registered checkpoints, not one')
    return rows[0]['sha256']


def stored_games(data_root, ref):
    """The training-data batch files (game rows with outcomes) an earlier AlphaZero-lite Job saved: ``{"job": <id>}``."""
    if not isinstance(ref, dict) or not isinstance(ref.get('job'), str) or set(ref) != {'job'} \
            or not re.fullmatch(r'job-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}', ref['job']):
        raise ValueError('calibration_data_from must be {"job": <Job id>}')
    files = sorted((Path(data_root) / 'jobs' / 'runs' / ref['job'] / 'experiment' / 'training-data').glob('games*.pt'))
    if not files:
        raise ValueError(f'Job {ref["job"]} saved no training-data games')
    return [str(f) for f in files]


def train_cnn_experiment(job: dict, run: Path, events: Events):
    experiment = json.loads(job['config']) if isinstance(job['config'], str) else dict(job['config'])
    if not isinstance(experiment.get('training'), dict):
        raise ValueError('CNN experiment config needs a training object')
    output = run / 'experiment'
    experiment['output'] = str(output)
    experiment['training'].update(checkpoint_dir=str(output / 'checkpoints'), device='cuda')
    az = experiment.get('alphazero')
    if isinstance(az, dict) and az.get('parent_from') is not None:
        sha = registered_checkpoint(job['data_root'], az.pop('parent_from'))
        az.update(parent_checkpoint=str(Path(job['data_root']) / 'models' / f'{sha}.pt'), parent_sha256=sha)
        events.emit('parent', sha256=sha)
    if isinstance(az, dict) and az.get('calibration_data_from') is not None:
        az['calibration_data'] = stored_games(job['data_root'], az.pop('calibration_data_from'))
        events.emit('calibration_data', files=len(az['calibration_data']))
    experiment['training'].setdefault('agent_id', job['id'])
    path = run / 'job-experiment.json'
    path.write_text(json.dumps(experiment, indent=2))
    events.emit('process', command='scripts/train_cnn_repair.py', method=next(
        (k for k in ('alphazero', 'research', 'distillation', 'teacher') if k in experiment), 'cnn_dqn'))
    subprocess.run([sys.executable, '-u', 'scripts/train_cnn_repair.py', '--config', str(path)], check=True)
    return cnn_manifest(job, run)


SEARCH_LIMITS = dict(simulations=(1, 2000), c_puct=(0.01, 20.0), max_depth=(1, 512),
                     max_considered=(1, 209), gumbel_scale=(0.0, 10.0), seed=(0, 2 ** 31 - 1))
SEARCH_FLOATS = ('c_puct', 'gumbel_scale')
SEARCH_ALGORITHMS = ('puct', 'gumbel')  # PUCT, or Gumbel AlphaZero (runtime/search/gumbel.py)
GUMBEL_ONLY = ('max_considered', 'gumbel_scale', 'seed')
SEARCH_VALUES = ('network', 'path-v1')  # leaf values: the value head, or a fixed PATH_VALUES formula
SEARCH_BACKENDS = ('python', 'rust')  # tree in Python (runtime/search/puct.py, gumbel.py) or in the Rust engine (rust.py)


def _candidate(item, names):
    """(sha, search, name) from a full SHA string or {"sha256", "name"?, "search"?: {"simulations", "c_puct"?,
    "max_depth"?, "value"?, "algorithm"?, "backend"?}}; "algorithm": "gumbel" also takes max_considered, gumbel_scale
    and seed. "backend": "rust" runs the same search with its tree in the Rust engine (PUCT identical, Gumbel up to
    floating-point rounding); the default, python, is left out of the search key."""
    if isinstance(item, str):
        item = dict(sha256=item)
    if not isinstance(item, dict) or not isinstance(item.get('sha256'), str) or len(item['sha256']) != 64 \
            or set(item) - {'sha256', 'name', 'search'}:
        raise ValueError('candidates must be full SHA-256 identities or {sha256, name?, search?} objects')
    search = item.get('search')
    if search is not None:
        if not isinstance(search, dict) or 'simulations' not in search or set(search) - set(SEARCH_LIMITS) - {'value', 'algorithm', 'backend', 'mirror'}:
            raise ValueError('search needs simulations (and optionally c_puct, max_depth, value, algorithm, backend, mirror)')
        mirror = search.get('mirror', False)
        if not isinstance(mirror, bool) or (mirror and search.get('value', 'network') != 'network'):
            raise ValueError('search mirror must be a boolean, and applies to network values only')
        backend = search.get('backend', 'python')
        if backend not in SEARCH_BACKENDS:
            raise ValueError(f'search backend must be one of {SEARCH_BACKENDS}')
        algorithm = search.get('algorithm', 'puct')
        if algorithm not in SEARCH_ALGORITHMS:
            raise ValueError(f'search algorithm must be one of {SEARCH_ALGORITHMS}')
        if algorithm == 'puct' and set(search) & set(GUMBEL_ONLY):
            raise ValueError(f'{GUMBEL_ONLY} apply only to the gumbel search algorithm')
        if algorithm == 'gumbel' and 'c_puct' in search:
            raise ValueError('Gumbel search has no c_puct')
        if search.get('value', 'network') not in SEARCH_VALUES:
            raise ValueError(f'search value must be one of {SEARCH_VALUES}')
        leaf = search.get('value')
        search = {k: v for k, v in search.items() if k not in ('value', 'algorithm', 'backend', 'mirror')}
        for key, value in search.items():
            low, high = SEARCH_LIMITS[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high \
                    or (key not in SEARCH_FLOATS and value != int(value)):
                raise ValueError(f'search {key} must be within [{low}, {high}]')
        search = {k: (float(v) if k in SEARCH_FLOATS else int(v)) for k, v in sorted(search.items())}
        if leaf not in (None, 'network'):
            search['value'] = leaf
        if algorithm != 'puct':
            search['algorithm'] = algorithm
        if backend != 'python':
            search['backend'] = backend
        if mirror:  # left-right mirror averaging of every leaf evaluation; absent when off, so old keys are unchanged
            search['mirror'] = True
    sha = item['sha256']
    name = item.get('name') or (names.get(sha) if search is None else None) or \
        f"cand-{sha[:12]}" + (f"-{'gumbel' if search.get('algorithm') == 'gumbel' else 'mcts'}{search['simulations']}"
                              + (f"-{search['value']}" if 'value' in search else '')
                              + ('-rust' if search.get('backend') == 'rust' else '')
                              + ('-mirror' if search.get('mirror') else '') if search else '')
    return sha, search, name


CALIBRATION_SEARCHES = (100, 400)


def _behaviour(spec: dict) -> tuple:
    """What an Agent plays: checkpoint, algorithm and search parameters (not its name, path, device or backend)."""
    params = {k: v for k, v in (spec['algo'].get('params') or {}).items() if k not in ('checkpoint', 'device', 'backend')}
    return spec['algo']['type'], json.dumps(params, sort_keys=True)


def calibrated(data_root: str) -> set:
    """Behaviours of the candidates of every complete calibration season (gate calib-*) under <data root>/arena."""
    seen = set()
    for path in sorted(Path(data_root, 'arena').glob('*/manifest.json')):
        try:
            roster = json.loads(path.read_text())['roster']
            if not str(roster.get('gate') or '').startswith('calib-') \
                    or json.loads((path.parent / 'report.json').read_text()).get('status') != 'complete':
                continue
            seen.update(_behaviour(a) for a in roster['agents'] if (a['algo'].get('params') or {}).get('sha256'))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return seen


def _searchable(path: str, sha: str) -> bool:
    """Whether PUCT over this network is meaningful: its value head was outcome-calibrated or trained."""
    try:
        from agent_system.runtime.inference.dqn import DQNInference
        return DQNInference(path, sha, 'cpu').metadata['eval_summary'].get('value_head_status') in {'calibrated', 'trained'}
    except Exception:
        return False


def _calibration_items(items: list, names: dict, data_root: str) -> list:
    """Each checkpoint as argmax and, with a usable value head, PUCT100 and PUCT400 (Rust search)."""
    out = []
    for item in items:
        sha = item if isinstance(item, str) else item.get('sha256') if isinstance(item, dict) else None
        if not isinstance(sha, str) or len(sha) != 64 or (isinstance(item, dict) and item.get('search')):
            raise ValueError('calibration candidates are checkpoint SHA-256 identities; the configurations are fixed')
        base = (item.get('name') if isinstance(item, dict) else None) or names.get(sha) or f'cand-{sha[:12]}'
        out.append(dict(sha256=sha, name=f'{base}-argmax'))
        if _searchable(f'{data_root}/models/{sha}.pt', sha):
            out += [dict(sha256=sha, name=f'{base}-puct{n}', search=dict(simulations=n, backend='rust')) for n in CALIBRATION_SEARCHES]
    return out


def gate_roster(config: dict, data_root: str) -> tuple[dict, dict]:
    """Candidate AgentSpecs plus the gate opponents, restricted to candidate-versus-gate matchups.
    A candidate with ``search`` plays PUCT over its network (checkpoints with a calibrated or trained value head).
    With ``calibrate`` the configurations are fixed (see ``_calibration_items``) and any already in a complete
    calibration season is left out (``roster['skipped']``); the roster may then have no candidates."""
    from agent_system.evaluation.arena.books import load_gate
    gate = load_gate(config.get('gate', 'gate-v1'))
    items = config.get('candidates') or []
    if not items:
        raise ValueError('candidates must be a non-empty list of full SHA-256 identities')
    names = config.get('names') or {}
    calibrate = bool(config.get('calibrate'))
    if calibrate:
        if not str(gate['id']).startswith('calib-'):
            raise ValueError('calibrate needs a calibration protocol (calib-*)')
        items = _calibration_items(items, names, data_root)
    rated, skipped = calibrated(data_root) if calibrate else set(), []
    taken = {a['id'] for a in gate['agents']}
    candidates, seen = [], set()
    for item in items:
        sha, search, identifier = _candidate(item, names)
        key = (sha, json.dumps(search, sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        if identifier in taken:
            raise ValueError(f'Candidate name collides with another agent: {identifier}')
        taken.add(identifier)
        params = dict(checkpoint=f'{data_root}/models/{sha}.pt', sha256=sha, device='cpu')
        spec = dict(id=identifier, display_name=identifier, deterministic=True, policy=dict(type='top_k', k=1),
                    algo=dict(type='mcts', params=dict(params, **search)) if search else dict(type='dqn', params=params))
        if _behaviour(spec) in rated:
            skipped.append(identifier)
            continue
        candidates.append(spec)
    matchups = [[c['id'], g['id']] for c in candidates for g in gate['agents']]
    roster = dict(agents=candidates + gate['agents'], matchups=matchups, gate=gate['id'])
    if calibrate:
        roster['skipped'] = skipped
    return roster, gate


def run_arena_matrix(job: dict, run: Path, events: Events):
    config = json.loads(job['config']) if isinstance(job['config'], str) else job['config']
    roster, gate = gate_roster(config, job['data_root'])
    skipped = roster.pop('skipped', None)
    if skipped:
        events.emit('calibration', skipped=skipped, reason='already in a complete calibration season')
    if len(roster['agents']) == len(gate['agents']):
        events.emit('arena', status='skipped', reason='every configuration is already calibrated')
        return []
    if gate.get('book_sha256') and sha256(Path(gate['book'])) != gate['book_sha256']:
        raise ValueError(f"The {gate['id']} book does not match its protocol SHA-256 (published by the release hook)")
    path = run / 'arena-roster.json'
    path.write_text(json.dumps(roster, indent=2))
    workers = max(1, min(int(config.get('workers', 4)), int(job['resources'].get('cpus', 4))))
    games = config.get('games_per_worker', 1)
    if isinstance(games, bool) or not isinstance(games, int) or not 1 <= games <= 32:
        raise ValueError('games_per_worker must be an integer in [1, 32]')
    if games > 1 and any(a['algo']['type'] == 'mcts' and a['algo']['params'].get('backend') != 'rust' for a in roster['agents']):
        raise ValueError('games_per_worker above 1 (cross-game batching) needs the Rust search backend for every MCTS candidate')
    events.emit('process', command='scripts/run_benchmark_matrix.py', gate=gate['id'],
                candidates=[a['id'] for a in roster['agents'][:len(roster['agents']) - len(gate['agents'])]])
    subprocess.run([sys.executable, '-u', 'scripts/run_benchmark_matrix.py', '--roster', str(path), '--output', str(run / 'arena'),
                    '--pairs', str(gate['pairs']), '--seed', str(gate['seed']), '--max-plies', str(gate['max_plies']),
                    '--workers', str(workers), '--book', gate['book'], '--games-per-worker', str(games)], check=True)
    report = json.loads((run / 'arena' / 'report.json').read_text())
    names = [a['id'] for a in roster['agents'][:len(roster['agents']) - len(gate['agents'])]]
    cells = [dict(candidate=c, opponent=o['id'], **{k: cell.get(k) for k in (
                 'wins', 'draws', 'losses', 'cycle_draws', 'decisive_games', 'decisive_win_rate', 'score')})
             for c in names for o in gate['agents'] if (cell := (report.get('matrix', {}).get(c) or {}).get(o['id']))]
    events.emit('arena', status=report.get('status'), ranking=[(r.get('id'), r.get('rank'), r.get('elo')) for r in report.get('ranking', [])],
                cells=cells)
    if config.get('calibrate'):
        value_probes(roster['agents'][:len(names)], job['data_root'], run, events)
    return []


VALUE_PROBE_SUITES = ('human-barrier/v1',)


def value_probes(agents: list, data_root: str, run: Path, events: Events):
    """Value suites on every searched candidate network of a calibration, at the candidates' PUCT budgets, into
    ``value-probe.json``. Evidence beside the season: a failure is reported as an event and never fails the Job."""
    from agent_system.evaluation import value_probe
    networks = {}
    for agent in agents:
        params = agent['algo']['params']
        if (agent['algo']['type'] == 'mcts' and params.get('algorithm', 'puct') == 'puct' and not params.get('mirror')
                and params.get('value', 'network') == 'network'):
            networks.setdefault(params['sha256'], dict(path=params['checkpoint'], searches=set()))['searches'].add(int(params['simulations']))
    if not networks:
        return
    try:
        reports = {}
        for item in VALUE_PROBE_SUITES:
            suite, origin = value_probe.load_suite(data_root, *item.split('/', 1))
            for sha, network in networks.items():
                report = value_probe.evaluate_checkpoint(network['path'], suite, sorted(network['searches']))
                reports.setdefault(item, dict(origin=origin, models={}))['models'][sha] = report
                events.emit('value_probe', suite=item, sha256=sha, summary=report['summary'])
        (run / 'value-probe.json').write_text(json.dumps(reports, ensure_ascii=False))
    except Exception as exc:  # the season stands without its probe
        events.emit('value_probe', error=f'{type(exc).__name__}: {exc}')


def diagnose_checkpoints(job: dict, run: Path, events: Events):
    from agent_system.evaluation.cnn_diagnostics import diagnose_checkpoint
    config = json.loads(job['config']) if isinstance(job['config'], str) else job['config']
    shas = config.get('checkpoints') or []
    if not shas or any(not isinstance(s, str) or len(s) != 64 for s in shas):
        raise ValueError('checkpoints must be a non-empty list of full SHA-256 identities')
    book_path = Path(config.get('book') or ENTRYPOINTS['diagnose_checkpoint']['template']['book'])
    if not book_path.resolve().is_relative_to(Path(job['data_root'])):
        raise ValueError('The book must be under the data root')
    loaded = json.loads(book_path.read_text())
    book = loaded if isinstance(loaded, list) else loaded['book']
    from agent_system.evaluation import probes
    names = config.get('probe_suites') or [f'{n}/{v}' for n, v in probes.DEFAULT]
    suites = [probes.load(job['data_root'], *item.split('/', 1)) for item in names]
    events.emit('probes', suites=[f"{s['name']}/{s['version']}@{s['sha256'][:12]}" for s in suites])
    rows = []
    for sha in dict.fromkeys(shas):
        path = Path(job['data_root']) / 'models' / f'{sha}.pt'
        if not path.is_file() or sha256(path) != sha:
            raise ValueError(f'Checkpoint {sha} is not a verified registered model')
        rows.append(diagnose_checkpoint(path, f'diag-{sha[:12]}', book, run / 'diagnostics' / sha[:12],
                                        max_plies=int(config.get('max_plies', 300)), probe_suites=suites))
        (run / 'diagnoses.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False))
        events.emit('diagnosis', sha256=sha, wins=rows[-1]['counts']['wins'], games=rows[-1]['games'])
    return []


def holdout_config(config: dict, data_root: str) -> tuple[dict, Path]:
    """Validated collection settings; the source-game family and episode offset follow from the seed."""
    seed = config.get('seed')
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError('seed must be an integer (choose one no other holdout used)')
    keys = Path(str(config.get('training_state_keys') or ''))
    if not keys.is_file() or not keys.resolve().is_relative_to(Path(data_root)):
        raise ValueError('training_state_keys must be an existing file under the data root')
    template = ENTRYPOINTS['collect_holdout']['template']
    settings = dict(seed=seed, episode_start=1_000_000, source_game_family=f'heldout-{seed}')
    for key, (low, high) in HOLDOUT_KNOBS.items():
        value = config.get(key, template[key])
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f'{key} must be an integer within [{low}, {high}]')
        settings[key] = value
    for key in ('exploration', 'random_pawn_probability'):
        value = config.get(key, template[key])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f'{key} must be within [0, 1]')
        settings[key] = float(value)
    return settings, keys


def collect_holdout(job: dict, run: Path, events: Events):
    from agent_system.training.dqn.distillation import collect_heldout_dataset
    config = json.loads(job['config']) if isinstance(job['config'], str) else job['config']
    settings, keys = holdout_config(config, job['data_root'])
    settings['workers'] = min(settings['workers'], max(1, int(job['resources'].get('cpus', 4))))
    events.emit('process', command='collect_heldout_dataset', family=settings['source_game_family'],
                episodes=settings['episodes'], workers=settings['workers'])
    folder = run / 'heldout'
    metadata = collect_heldout_dataset(settings, folder, keys)
    # Files are relative to the run directory (mounted elsewhere in the container); the controller resolves them.
    record = dict(file='heldout/heldout.pt', sha256=sha256(folder / 'heldout.pt'), metadata=metadata,
                  games=dict(file='heldout/games.jsonl.gz', sha256=sha256(folder / 'games.jsonl.gz')),
                  training_state_keys=dict(path=str(keys), sha256=sha256(keys)), settings=settings,
                  source_commit=job['source']['commit'])
    (run / 'dataset.json').write_text(json.dumps(record, indent=2))
    events.emit('dataset', sha256=record['sha256'], positions=metadata['validation_positions'],
                groups=metadata['validation_symmetry_groups'])
    return []


def evaluate_holdout(job: dict, run: Path, events: Events):
    from agent_system.evaluation import holdout
    config = json.loads(job['config']) if isinstance(job['config'], str) else job['config']
    shas = config.get('checkpoints') or []
    if not shas or any(not isinstance(s, str) or len(s) != 64 for s in shas):
        raise ValueError('checkpoints must be a non-empty list of full SHA-256 identities')
    dataset = Path(str(config.get('dataset') or ''))
    if not dataset.is_file() or not dataset.resolve().is_relative_to(Path(job['data_root'])):
        raise ValueError('dataset must be an existing collect_holdout file under the data root')
    digest = sha256(dataset)
    if config.get('dataset_sha256') and config['dataset_sha256'] != digest:
        raise ValueError(f"dataset SHA-256 is {digest}, not the pinned {config['dataset_sha256']}")
    data, metadata = holdout.load_dataset(dataset)
    events.emit('holdout_dataset', sha256=digest, family=metadata.get('source_game_family'), positions=len(data['obs']))
    rows = []
    for sha in dict.fromkeys(shas):
        path = Path(job['data_root']) / 'models' / f'{sha}.pt'
        if not path.is_file() or sha256(path) != sha:
            raise ValueError(f'Checkpoint {sha} is not a verified registered model')
        rows.append(dict(sha256=sha, dataset=str(dataset), dataset_sha256=digest, **holdout.score(path, data, metadata)))
        (run / 'holdout.json').write_text(json.dumps(rows, indent=2))
        events.emit('holdout', sha256=sha, strict=rows[-1]['strict_action_agreement'],
                    equivalent=rows[-1]['equivalent_optimal_action_rate'])
    return []


def diagnose_play(job: dict, run: Path, events: Events):
    from agent_system.evaluation.play_diagnosis import diagnose
    config = json.loads(job['config']) if isinstance(job['config'], str) else job['config']
    root = Path(job['data_root'])
    gates = config.get('gate_jobs') or []
    if not gates or any(not isinstance(g, str) or not re.fullmatch(r'job-[0-9a-z-]+', g) for g in gates):
        raise ValueError('gate_jobs must be a non-empty list of Job ids')
    runs = [root / 'jobs' / 'runs' / g for g in dict.fromkeys(gates)]
    for path in runs:
        if not (path / 'arena' / 'manifest.json').is_file():
            raise ValueError(f'{path.name} has no recorded gate games')
    agents = config.get('agents') or []
    if not agents or any(not isinstance(a, str) for a in agents):
        raise ValueError('agents must be a non-empty list of gate agent ids')
    models = {}
    for name, sha in (config.get('models') or {}).items():
        path = root / 'models' / f'{sha}.pt'
        if not isinstance(sha, str) or len(sha) != 64 or not path.is_file() or sha256(path) != sha:
            raise ValueError(f'Model {name} is not a verified registered checkpoint')
        models[name] = path
    limit = config.get('max_choice_positions', 1500)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20000:
        raise ValueError('max_choice_positions must be an integer in [1, 20000]')
    report = diagnose(runs, agents, config.get('reference', 'minimax_d2'), models, limit,
                      progress=lambda message: events.emit('progress', message=message))
    report['model_sha256'] = {name: path.stem for name, path in models.items()}
    (run / 'play-diagnosis.json').write_text(json.dumps(report, ensure_ascii=False))
    events.emit('play_diagnosis', positions=report['positions'], agents=len(report['choices']))
    return []


def evaluate_policy_heldout(job: dict, run: Path, events: Events):
    from agent_system.evaluation.policy_heldout import evaluate
    config = json.loads(job['config']) if isinstance(job['config'], str) else job['config']
    root = Path(job['data_root'])
    source = config.get('data_job')
    if not isinstance(source, str) or not re.fullmatch(r'job-[0-9a-z-]+', source):
        raise ValueError('data_job must be the id of a finished AlphaZero-lite Job')
    models = {}
    for name, sha in (config.get('models') or {}).items():
        path = root / 'models' / f'{sha}.pt'
        if not isinstance(sha, str) or len(sha) != 64 or not path.is_file() or sha256(path) != sha:
            raise ValueError(f'Model {name} is not a verified registered checkpoint')
        models[name] = path
    if not models:
        raise ValueError('models must name at least one registered checkpoint')
    target = config.get('target', 'puct')
    if target not in ('puct', 'gumbel'):
        raise ValueError('target must be puct (visit distributions) or gumbel (improved policy)')
    report = evaluate(root / 'jobs' / 'runs' / source, models,
                      progress=lambda message: events.emit('progress', message=message), target=target)
    (run / 'policy-heldout.json').write_text(json.dumps(report, ensure_ascii=False))
    events.emit('policy_heldout', positions=report['positions'], models=len(report['models']))
    return []


def evaluate_search_probe(job: dict, run: Path, events: Events):
    from agent_system.evaluation.search_probe import evaluate
    config = json.loads(job['config']) if isinstance(job['config'], str) else job['config']
    root = Path(job['data_root'])
    gates = config.get('gate_jobs') or []
    if not gates or any(not isinstance(g, str) or not re.fullmatch(r'job-[0-9a-z-]+', g) for g in gates):
        raise ValueError('gate_jobs must be a non-empty list of Job ids')
    runs = [root / 'jobs' / 'runs' / g for g in dict.fromkeys(gates)]
    for path in runs:
        if not (path / 'arena' / 'manifest.json').is_file():
            raise ValueError(f'{path.name} has no recorded gate games')
    agents = config.get('agents') or []
    if not agents or any(not isinstance(a, str) for a in agents):
        raise ValueError('agents must be a non-empty list of gate agent ids')
    models = {}
    for name, sha in (config.get('models') or {}).items():
        path = root / 'models' / f'{sha}.pt'
        if not isinstance(sha, str) or len(sha) != 64 or not path.is_file() or sha256(path) != sha:
            raise ValueError(f'Model {name} is not a verified registered checkpoint')
        models[name] = path
    if not models:
        raise ValueError('models must name at least one registered checkpoint')
    searches = config.get('searches') or []
    if not searches or not all(isinstance(s, dict) for s in searches) or len({json.dumps(s, sort_keys=True) for s in searches}) != len(searches):
        raise ValueError('searches must be a non-empty list of distinct search settings')
    for search in searches:
        if search.get('algorithm') == 'none':
            if set(search) != {'algorithm'}:
                raise ValueError('The none setting (policy argmax) takes no parameters')
        else:
            _candidate({'sha256': '0' * 64, 'search': search}, {})  # same validation as Arena candidates
    knobs = {}
    for key, low, high in (('positions', 1, 5000), ('min_gain', 1, 20), ('seed', 0, 2 ** 31 - 1), ('workers', 1, 12)):
        value = config.get(key, ENTRYPOINTS['evaluate_search_probe']['template'][key])
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f'{key} must be an integer in [{low}, {high}]')
        knobs[key] = value
    workers = min(knobs.pop('workers'), int(job['resources'].get('cpus', 4)))
    report = evaluate(runs, agents, models, searches, config.get('reference', 'minimax_d3'), workers=workers,
                      progress=lambda message: events.emit('progress', message=message), **knobs)
    report['model_sha256'] = {name: path.stem for name, path in models.items()}
    (run / 'search-probe.json').write_text(json.dumps(report, ensure_ascii=False))
    events.emit('search_probe', positions=report['positions'], rows=len(report['rows']))
    return []


def load_train_script(path='scripts/train_dqn.py'):
    """Import scripts/train_dqn.py as a module (it is a script, not a package member)."""
    spec = importlib.util.spec_from_file_location('train_dqn_script', path)
    script = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = script  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(script)
    return script


def evaluate_checkpoints(job: dict, run: Path, events: Events):
    config = json.loads(job['config']) if isinstance(job['config'], str) else job['config']
    shas = config.get('checkpoints') or []
    if not shas or any(not isinstance(s, str) or len(s) != 64 for s in shas):
        raise ValueError('checkpoints must be a non-empty list of full SHA-256 identities')
    script = load_train_script()
    from agent_system.training.dqn.observation import encode_observation
    from agent_system.training.dqn.observation_cnn import encode_observation_cnn
    import torch
    models = Path(job['data_root']) / 'models'
    cfg = script.TrainConfig(eval_games=int(config.get('games_per_opponent', 20)),
                             eval_max_steps=int(config.get('max_steps', 3000)), seed=int(config.get('seed', 42)))
    rows = []
    with (run / 'eval_results.jsonl').open('a') as out:
        for sha in shas:
            path = models / f'{sha}.pt'
            if not path.is_file() or sha256(path) != sha:
                raise ValueError(f'Checkpoint {sha} is not a verified registered model')
            version = torch.load(path, map_location='cpu', weights_only=True).get('observation_version')
            if version == 'dqn_obs_cnn_v1':
                encoder = encode_observation_cnn
            elif version == 'dqn_obs_v2':
                from agent_system.training.dqn.observation_v2 import encode_observation_v2 as encoder
            else:
                encoder = encode_observation
            for opponent in config.get('opponents', []):
                result = script.run_evaluation(str(path), cfg, encoder=encoder, eval_opp_cfg=opponent)
                row = dict(checkpoint_sha=sha, opponent=opponent.get('name') or opponent.get('type'),
                           opponent_depth=opponent.get('depth'), games=result['num_games'], wins=result['wins'],
                           draws=result['draws'], losses=result['losses'], win_rate=result['win_rate'],
                           avg_game_length=result['avg_game_length'],
                           illegal_action_count=result['illegal_action_count'], seed=cfg.seed)
                out.write(json.dumps(row) + '\n'); out.flush()
                rows.append(row)
                events.emit('evaluation', **row)
    (run / 'evaluation.json').write_text(json.dumps(dict(config=config, results=rows), indent=2))
    return []


RUNNERS = {'train_dqn': train_dqn, 'train_cnn_experiment': train_cnn_experiment, 'run_arena_matrix': run_arena_matrix,
           'diagnose_checkpoint': diagnose_checkpoints, 'evaluate_checkpoints': evaluate_checkpoints,
           'collect_holdout': collect_holdout, 'evaluate_holdout': evaluate_holdout, 'diagnose_play': diagnose_play,
           'evaluate_policy_heldout': evaluate_policy_heldout, 'evaluate_search_probe': evaluate_search_probe}
# How each training entrypoint lists what it saved when it is interrupted.
MANIFESTS = {'train_dqn': dqn_manifest, 'train_cnn_experiment': cnn_manifest}


def main(path: str) -> int:
    job = json.loads(Path(path).read_text())
    run = Path(job['run_dir'])
    run.mkdir(parents=True, exist_ok=True)
    events = Events(run)
    events.emit('started', entrypoint=job['entrypoint'], source_commit=job['source']['commit'])
    signal.signal(signal.SIGTERM, _terminate)
    try:
        checkpoints = RUNNERS[job['entrypoint']](job, run, events)
    except Interrupted:
        # subprocess.run has killed the trainer; a second signal must not cut the manifest short.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        rows = MANIFESTS[job['entrypoint']](job, run, interrupted=True) if job['entrypoint'] in MANIFESTS else []
        events.emit('interrupted', checkpoints=[c['sha256'] for c in rows])
        return INTERRUPTED_EXIT
    except Exception as exc:
        events.emit('failed', error=f'{type(exc).__name__}: {exc}')
        raise
    events.emit('finished', checkpoints=[c['sha256'] for c in checkpoints])
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
