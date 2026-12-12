"""Decision Lab / Arena share the search, checkpoint and outcome perspective."""
import hashlib
import json
import math

import pytest
import torch
from fastapi.testclient import TestClient

from agent_system.analysis import neural
from agent_system.analysis.app import app
from agent_system.analysis.state import Position, build_state
from agent_system.evaluation.arena.agents.mcts_scorer import MCTSScorer
from agent_system.evaluation.arena.matrix import play_block, standard_opening, summarize
from agent_system.training.dqn.checkpoint import save_checkpoint
from agent_system.training.dqn.model import CNNQNetwork
from backend.adapters.engine_adapter import _serialize_state


@pytest.fixture
def model(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    network = CNNQNetwork(cnn_channels=[2], dense_width=8, value_head=True)
    with torch.no_grad():
        network.value_head.bias.fill_(.3)
    path = tmp_path / 'model.pt'
    save_checkpoint(path, network, model_arch='cnn', algorithm='value_calibration',
        eval_summary={'output_semantics': 'policy_logits', 'value_head_status': 'calibrated'})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    entry = {'id': 'test_az', 'checkpoint': str(path), 'sha256': digest, 'metadata': {}}
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps({'models': [entry]}))
    monkeypatch.setenv('LAB_MODEL_CATALOG', str(catalog))
    neural.cached_runner.cache_clear()
    yield entry, network
    neural.cached_runner.cache_clear()


@pytest.mark.parametrize('seat', [1, 2])
def test_search_api_matches_arena_and_exposes_value_head(model, seat):
    entry, network = model
    position = Position(turn=seat)
    client = TestClient(app)
    base = {'position': position.model_dump(), 'model_id': entry['id']}
    analysis = client.post('/api/analyze', json={**base, 'algorithm': 'dqn'}).json()
    assert analysis['neural']['value'] == pytest.approx(torch.tanh(torch.tensor(.3)).item())
    assert any(l['name'] == 'value_head' for l in analysis['neural']['layers'])
    response = client.post('/api/neural/search', json={**base, 'simulations': 9})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data['perspective'] == seat and sum(a['visits'] for a in data['actions']) == 9
    scorer = MCTSScorer(entry['checkpoint'], entry['sha256'], simulations=9)
    candidates = scorer.score(_serialize_state(build_state(position)))
    chosen = max(candidates, key=lambda v: v[1])[0]
    assert chosen == next(r['action'] for r in data['actions'] if r['action_index'] == data['selected_action_index'])
    tensor = client.post('/api/neural/tensor', json={**base, 'kind': 'activation', 'layer': 'value_head'})
    assert tensor.status_code == 200, tensor.text
    assert client.post('/api/neural/search', json={**base, 'simulations': 201}).status_code == 422
    assert hashlib.sha256(open(entry['checkpoint'], 'rb').read()).hexdigest() == entry['sha256']


def test_uncalibrated_checkpoint_rejected_and_arena_cost_counts(model, tmp_path):
    entry, network = model
    path = tmp_path / 'uncalibrated.pt'
    save_checkpoint(path, network, model_arch='cnn', algorithm='alphazero_lite')
    with pytest.raises(ValueError, match='calibration'):
        MCTSScorer(str(path), hashlib.sha256(path.read_bytes()).hexdigest())
    spec = {'id': entry['id'], 'algo': {'type': 'mcts', 'params': {
        'checkpoint': entry['checkpoint'], 'sha256': entry['sha256'], 'simulations': 4}},
        'policy': {'type': 'top_k', 'k': 1}, 'deterministic': True}
    greedy = {'id': 'greedy', 'algo': {'type': 'greedy', 'params': {}}, 'policy': {'type': 'top_k', 'k': 1}}
    opening = standard_opening()
    opening['id'] = 0
    block = play_block(spec, greedy, opening, max_plies=6)
    for game in block['games']:
        assert game['error'] is None
        assert game['decision_diagnostics']['test_az']['simulations'] == 4 * game['decisions']['test_az']
        assert len(game['decision_milliseconds']['test_az']) == game['decisions']['test_az']
    report = summarize([spec, greedy], [block], 1)
    assert report['status'] == 'complete'
    assert report['matrix']['test_az']['greedy']['decision_diagnostics']['simulations'] == 24
    json.dumps(report, allow_nan=False)


def _policy_checkpoint(tmp_path, algorithm='policy_distillation', semantics='policy_logits'):
    torch.manual_seed(0)
    network = CNNQNetwork(cnn_channels=[2], dense_width=8)
    path = tmp_path / f'{algorithm}.pt'
    summary = {'output_semantics': semantics} if semantics else {}
    save_checkpoint(path, network, model_arch='cnn', algorithm=algorithm, eval_summary=summary)
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest(), network


@pytest.mark.parametrize('seat', [1, 2])
def test_path_value_uses_rust_distances_from_the_player_to_move(seat):
    from quoridor_engine import RuleEngine
    from agent_system.runtime.search.puct import PATH_VALUES, path_value
    a, b, c = weights = PATH_VALUES['path-v1']
    topology = RuleEngine.standard().topology
    # P1 two steps from its goal row, P2 eight; P1 has placed two walls.
    state = build_state(Position(pawns=((4, 6), (4, 8)), walls_remaining=(8, 10), turn=seat,
                                 walls=[{'x': 0, 'y': 3, 'orientation': 'horizontal'},
                                        {'x': 6, 'y': 3, 'orientation': 'horizontal'}]))
    expected = math.tanh(a * 6 - b * 2 + c) if seat == 1 else math.tanh(-a * 6 + b * 2 + c)
    assert path_value(state, weights, topology) == pytest.approx(expected)
    start = build_state(Position(turn=seat))
    assert path_value(start, weights, topology) == pytest.approx(math.tanh(c))


def test_path_value_search_keeps_network_priors_without_a_value_head(tmp_path):
    from agent_system.runtime.search.puct import PathValueEvaluator, Node
    from quoridor_engine import RuleEngine
    checkpoint, digest, network = _policy_checkpoint(tmp_path)
    scorer = MCTSScorer(checkpoint, digest, simulations=9, value='path-v1')
    assert isinstance(scorer.evaluator, PathValueEvaluator)
    position = Position(pawns=((4, 6), (4, 8)), walls_remaining=(10, 10))
    candidates = scorer.score(_serialize_state(build_state(position)))
    assert sum(v for _, v in candidates) == 9
    assert scorer.last_stats['simulations'] == 9 and scorer.last_stats['forward_batches'] >= 1
    root = Node(build_state(position), RuleEngine.standard())
    (prior, value), = scorer.evaluator([root])
    with torch.inference_mode():
        logits = network(torch.from_numpy(root.obs)[None])[0]
    expected = logits.masked_fill(~torch.from_numpy(root.legal), -torch.inf).softmax(-1).numpy()
    assert prior == pytest.approx(expected, abs=1e-6) and value > 0
    with pytest.raises(ValueError, match='Unknown path value'):
        MCTSScorer(checkpoint, digest, value='path-v0')


def test_path_value_search_rejects_action_value_checkpoints(tmp_path):
    checkpoint, digest, _ = _policy_checkpoint(tmp_path, algorithm='dqn', semantics=None)
    with pytest.raises(ValueError, match='policy logits'):
        MCTSScorer(checkpoint, digest, value='path-v1')
    with pytest.raises(ValueError, match='calibration'):
        MCTSScorer(checkpoint, digest)


def test_gumbel_scorer_is_deterministic_and_reports_root_coverage(model):
    entry, _ = model
    state = _serialize_state(build_state(Position(pawns=((4, 6), (4, 2)), walls_remaining=(10, 10))))
    scorers = [MCTSScorer(entry['checkpoint'], entry['sha256'], simulations=12, algorithm='gumbel', max_considered=4)
               for _ in range(2)]
    first, second = (s.score(state) for s in scorers)
    assert first == second and scorers[0].score(state) == first  # same position, same Gumbel noise
    scores = [v for _, v in first]
    assert scores == sorted(scores, reverse=True) and len(set(scores)) == len(scores)
    result, stats = scorers[0].last_result, scorers[0].last_stats
    assert result.root.visits.sum() == stats['simulations'] == 12
    assert stats['root_searches'] == 1 and stats['root_visited_actions'] == 4
    assert stats['root_legal_actions'] == len(result.root.ids)
    puct = MCTSScorer(entry['checkpoint'], entry['sha256'], simulations=12)
    puct.score(state)
    assert puct.last_stats['root_visited_actions'] == (puct.last_result.root.visits > 0).sum()
    with pytest.raises(ValueError, match='algorithm'):
        MCTSScorer(entry['checkpoint'], entry['sha256'], algorithm='alphago')


def test_gumbel_agent_plays_arena_games(model):
    entry, _ = model
    spec = {'id': entry['id'], 'algo': {'type': 'mcts', 'params': {
        'checkpoint': entry['checkpoint'], 'sha256': entry['sha256'], 'simulations': 6, 'algorithm': 'gumbel'}},
        'policy': {'type': 'top_k', 'k': 1}, 'deterministic': True}
    greedy = {'id': 'greedy', 'algo': {'type': 'greedy', 'params': {}}, 'policy': {'type': 'top_k', 'k': 1}}
    opening = standard_opening()
    opening['id'] = 0
    block = play_block(spec, greedy, opening, max_plies=8)
    again = play_block(spec, greedy, opening, max_plies=8)
    for game, repeat in zip(block['games'], again['games']):
        assert game['error'] is None and game['actions'] == repeat['actions']
        stats = game['decision_diagnostics']['test_az']
        assert stats['root_searches'] == game['decisions']['test_az']
        assert stats['simulations'] == 6 * game['decisions']['test_az']


def test_search_probe_scores_reference_positions_for_each_search(model, tmp_path):
    import gzip
    from agent_system.evaluation.search_probe import evaluate
    entry, _ = model
    greedy = {'id': 'greedy', 'algo': {'type': 'greedy', 'params': {}}, 'policy': {'type': 'top_k', 'k': 1},
              'deterministic': True}
    rnd = {'id': 'rnd', 'algo': {'type': 'random', 'params': {}}, 'policy': {'type': 'top_k', 'k': 209},
           'deterministic': False}
    opening = standard_opening()
    opening['id'] = 0
    block = play_block(rnd, greedy, opening, max_plies=30)
    arena = tmp_path / 'run' / 'arena'
    (arena / 'blocks').mkdir(parents=True)
    (arena / 'manifest.json').write_text(json.dumps({'book': [opening], 'roster': {'agents': [greedy, rnd]}}))
    with gzip.open(arena / 'blocks' / '0.json.gz', 'wt') as stream:
        json.dump(block, stream)
    searches = [{'algorithm': 'none'}, {'algorithm': 'puct', 'simulations': 3},
                {'algorithm': 'gumbel', 'simulations': 3, 'max_considered': 2}]
    report = evaluate([tmp_path / 'run'], ['rnd'], {'m': entry['checkpoint']}, searches, reference='greedy',
                      positions=8, min_gain=1, workers=1, batch=4, progress=lambda *_: None)
    assert 0 < report['positions']['all'] <= 8
    assert [(r['search'], r['set']) for r in report['rows']] == [
        (s, k) for s in ('argmax', 'puct3', 'gumbel3') for k in ('key_walls', 'all')]
    rows = {(r['search'], r['set']): r for r in report['rows'] if r['positions']}
    argmax = rows[('argmax', 'all')]
    assert argmax['visited'] == argmax['match']
    # The argmax plays the reference move exactly when the prior ranks it first.
    assert all(b['match'] == (label == '1') for label, b in argmax['by_prior_rank'].items() if b['positions'])
    assert rows[('gumbel3', 'all')]['visited_actions_mean'] <= 2
    assert argmax['discovered'] == 0 and argmax['q_competitive'] is None  # no search, no Q
    for key in (('puct3', 'all'), ('gumbel3', 'all')):
        row = rows[key]
        if row['discovered']:
            assert 0 <= row['q_best'] <= row['q_competitive'] <= 1 and row['q_gap_median'] >= 0
        assert row['match'] <= row['visited'] and row['discovered'] == round(row['visited'] * row['positions'])
    assert rows[('puct3', 'all')]['visited_actions_mean'] <= 3
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('seat', [1, 2])
def test_analyze_mcts_ranks_as_the_rust_puct_agent_plays(model, seat):
    entry, network = model
    position = Position(turn=seat)
    client = TestClient(app)
    base = {'position': position.model_dump(), 'model_id': entry['id'], 'algorithm': 'mcts'}
    response = client.post('/api/analyze', json={**base, 'simulations': 9})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data['algorithm'] == 'mcts' and data['search']['simulations'] == 9 and data['search']['backend'] == 'rust'
    rows = data['candidates']
    assert sum(r['visits'] for r in rows) == 9 and all(r['value'] == r['visits'] for r in rows)
    assert [r['order'] for r in rows] == list(range(len(rows)))
    assert all((a['visits'], a['prior']) >= (b['visits'], b['prior']) for a, b in zip(rows, rows[1:]))
    assert data['selected_id'] == rows[0]['id'] and 'network_output' in rows[0]
    assert data['search']['network_value'] == pytest.approx(data['neural']['value'])
    scorer = MCTSScorer(entry['checkpoint'], entry['sha256'], simulations=9, backend='rust')
    chosen = max(scorer.score(_serialize_state(build_state(position))), key=lambda v: v[1])[0]
    assert chosen == rows[0]['action']
    branch = client.post('/api/branch', json={**base, 'simulations': 9, 'action': rows[1]['action']})
    assert branch.status_code == 200, branch.text
    assert client.post('/api/analyze', json={**base, 'simulations': 1601}).status_code == 422
    assert client.post('/api/analyze', json={'position': position.model_dump(), 'algorithm': 'mcts'}).status_code == 422
