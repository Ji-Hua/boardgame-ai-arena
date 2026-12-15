"""The model tree, the numbers behind the scatter plot, and what the website says about where a model came from."""
import json

from fastapi.testclient import TestClient
import pytest

from server import db as database, networks
from server.app import create_app
from server.record import Recorder
from server.views import tree

A, B, C = 'a' * 64, 'b' * 64, 'c' * 64


@pytest.fixture
def lab2(lab):
    """The small database with the way its models were made: b keeps the weights of a; c learned from scratch what a, searching, had played."""
    db = database.writer(lab)
    record = Recorder(db)
    record.run('job-2', experiment_id='e', name='distil', kind='training', status='succeeded', created=4.0)
    db.execute('UPDATE models SET run_id = ?, trained = 3 WHERE sha256 = ?', ('job-2', C))
    teacher = dict(model=A, searches=[dict(algorithm='puct', simulations=200, c_puct=1.5)])
    record.dataset('games', dict(kind='self-play', players=[teacher], teachers=[teacher], labels=['visits']), run_id='job-2', experiment_id='e', name='games', games=10, positions=400, seconds=20.0, created=3.0)
    record.training('job-2', dict(method='distillation', start='random', trains='policy', targets=['visits']), dict(seconds=60.0, students=2), {'games': 2})
    record.training('side/w1', dict(method='ppo', start='model', parent=A, trains='policy'), {}, {})
    record.test(C, 'held-out games', dict(top1=(0.7, None), kl=(None, None)), 100)
    db.close()
    return lab


@pytest.fixture
def client(lab2, tmp_path):
    with TestClient(create_app(lab2, 0, tmp_path / 'dist'), headers={'Origin': 'http://testserver'}) as client:
        yield client


def cards(answer):
    return {c['id'][0]: c for c in answer['cards']}


def test_the_tree_follows_weights_first_and_teachers_otherwise(client):
    t = client.get('/api/tree').json()
    by = cards(t)
    assert [c['id'][0] for c in t['cards']] == ['a', 'b', 'c']  # in the order of time
    assert (by['b']['parent'], by['b']['relation']) == (A, 'weights') and (by['c']['parent'], by['c']['relation']) == (A, 'teacher')
    assert (by['a']['fate'], by['c']['fate']) == ('kept', 'untested') and by['a']['parent'] is None
    assert [r['search'] for r in by['b']['results']] == [None, 'puct']


def test_a_model_is_dropped_when_it_is_not_better_than_where_it_came_from(lab2):
    db = database.writer(lab2)
    db.execute('DELETE FROM trainings')
    db.execute('UPDATE models SET parent = NULL')
    db.execute('UPDATE models SET parent = ? WHERE sha256 = ?', (B, A))  # now the weak one comes from the strong one
    by = {c.id: c for c in tree.tree(db).cards}
    assert by[A].fate == 'dropped' and (by[A].reason.kind, by[A].reason.against) == ('parent', B) and by[A].reason.difference < 0
    assert by[B].fate == 'kept' and by[C].fate == 'untested'
    db.execute("INSERT INTO cards (id, fate) VALUES (?, 'kept')", (A,))  # a person knows better
    again = {c.id: c for c in tree.tree(db).cards}[A]
    assert again.fate == 'kept' and again.reason is None


def test_in_a_comparison_the_clearly_weaker_one_is_dropped(lab2):
    db = database.writer(lab2)
    db.execute('DELETE FROM trainings')
    db.execute('UPDATE models SET parent = NULL')
    db.executemany("INSERT INTO cards (id, comparison) VALUES (?, 'lr')", [(A,), (B,)])
    by = {c.id: c for c in tree.tree(db).cards}
    assert (by[A].fate, by[A].reason.kind, by[A].reason.against) == ('dropped', 'sibling', B) and by[B].fate != 'dropped'


def test_checkpoints_of_one_training_share_a_box(lab2):
    db = database.writer(lab2)
    record = Recorder(db)
    for i, step in enumerate((100, 200)):
        record.model(f'{i}' * 64, [f'net_ep{step}'], run_id='job-1', path='/x', trained=10.0 + i)
    boxes, _ = tree.boxes(db)
    assert boxes['0' * 64] == boxes['1' * 64] == '1' * 64 and boxes[A] == A


def test_a_card_can_be_changed_and_an_empty_text_takes_the_change_back(client):
    changed = cards(client.patch(f'/api/tree/{B}', json={'title': 'My model', 'fate': 'dropped', 'mark': 'look'}).json())['b']
    assert (changed['title'], changed['fate'], changed['mark']) == ('My model', 'dropped', 'look')
    back = cards(client.patch(f'/api/tree/{B}', json={'title': '', 'fate': None}).json())['b']
    assert (back['title'], back['mark']) == ('new', 'look') and back['fate'] != 'dropped'
    assert client.patch('/api/tree/nobody', json={'title': 'x'}).status_code == 404
    assert client.patch(f'/api/tree/{B}', json={'title': 'x'}, headers={'Origin': 'http://evil.example'}).status_code == 403


def test_the_import_renews_its_own_texts_but_not_what_a_person_wrote(lab2, client):
    db = database.writer(lab2)
    record = Recorder(db)
    for card in (A, B):
        record.card(card, title='imported', note='first text')
    client.patch(f'/api/tree/{B}', json={'note': 'by hand'})
    for card in (A, B):
        record.card(card, title='imported again', note='second text')
    texts = {row['id']: (row['title'], row['note']) for row in db.execute('SELECT id, title, note FROM cards')}
    assert texts[A] == ('imported again', 'second text') and texts[B] == ('imported', 'by hand')
    db.close()


def test_branches_and_experiments_are_linked_through_models_and_runs(lab2):
    db = database.writer(lab2)
    record = Recorder(db)
    record.experiment('f', 'Another one')
    db.execute("UPDATE runs SET experiment_id = 'f' WHERE id = 'side/w1'")  # trained b, a model of experiment e
    db.executemany("INSERT INTO cards (id, comparison) VALUES (?, 'pair')", [(A,), (B,)])
    branches = {b.id: b for b in tree.tree(db).branches}
    assert set(branches) == {'pair', C} and branches['pair'].cards == [A, B]
    assert {e.id for e in branches['pair'].experiments} == {'e', 'f'} and [e.id for e in branches[C].experiments] == ['e']


def test_a_branch_is_judged_by_the_games_and_the_decision_is_another_question(lab2, client):
    branches = lambda: {b['id'][0]: b for b in client.get('/api/tree').json()['branches']}
    b = branches()
    assert (b['b']['verdict'], b['b']['decision'], b['b']['decided']) == ('improved', 'stopped', False)  # better, but the next model learned from a
    (proof,) = b['b']['evidence']
    assert (proof['card'], proof['against'], proof['opponent'], proof['verdict'], proof['openings'], proof['paired'], proof['sets']) == (B, A, 'D2', 'better', 60, True, ['daily'])
    assert proof['changes'] is None  # how a was trained is not recorded
    assert (b['c']['verdict'], b['c']['decision'], b['c']['evidence']) == ('untested', 'open', [])
    db = database.writer(lab2)
    Recorder(db).branch(A, baseline=B, conclusion='weaker')
    db.close()
    a = branches()['a']
    assert (a['verdict'], a['decision'], a['conclusion'], a['stated']) == ('degraded', 'adopted', 'weaker', False)  # worse, and still what the others learned from
    said = client.patch(f'/api/branches/{A}', json={'verdict': 'improved', 'decision': 'stopped'})
    assert said.status_code == 200 and [branches()['a'][k] for k in ('verdict', 'stated', 'decision', 'decided')] == ['improved', True, 'stopped', True]
    db = database.writer(lab2)
    Recorder(db).branch(A, baseline=B, verdict=None, conclusion='imported again')
    db.close()
    assert (branches()['a']['verdict'], branches()['a']['conclusion']) == ('improved', 'weaker')
    assert client.patch('/api/branches/nothing', json={'verdict': None}).status_code == 404


def test_evidence_names_what_was_changed(lab2, client):
    db = database.writer(lab2)
    record = Recorder(db)
    recipe = dict(method='distillation', start='random', trains='policy', lr=[0.001], epochs=20, updates=100, seed=1)
    record.training('job-1', recipe, {}, {'games': 1})
    record.dataset('more', dict(kind='self-play', labels=['visits']), run_id='job-2', experiment_id='e', name='more', games=10, positions=400, seconds=20.0, created=3.0)
    record.training('side/w1', recipe | dict(lr=[0.01], updates=200, trains='both'), {}, {'games': 1, 'more': 3})
    db.close()
    (proof,) = next(b for b in client.get('/api/tree').json()['branches'] if b['id'] == B)['evidence']
    assert {c['what']: (c['before'], c['after']) for c in proof['changes']} == {'data': (None, 'more ×3'), 'trains': (None, None), 'lr': ('0.001', '0.01')}  # the number of updates follows from the data


def test_models_are_compared_under_the_same_way_of_playing(client):
    c = client.get('/api/compare', params={'model': [A[:16], B, C], 'base': A[:16]}).json()
    assert [m['sha256'] for m in c['models']] == [A, B, C] and c['base'] == A
    ways = {(p['search'], p['opponent']): p['cells'] for p in c['protocols']}
    assert set(ways) == {(None, 'D2'), (None, 'D3'), ('puct', 'D2'), ('puct', 'D3')}
    a, b, never = ways[None, 'D2']
    assert a['difference'] is None and b['difference']['verdict'] == 'better' and b['difference']['difference'] == pytest.approx(0.5) and never['rate'] is None
    assert [(s['opponent'], s['purpose'], s['value']['openings'], s['value']['played']) for s in b['sets']] == [('D2', 'daily', 60, 120)]
    assert ways['puct', 'D2'][1]['rate'] and ways['puct', 'D2'][1]['difference'] is None  # the baseline never played with search
    assert client.get('/api/compare', params={'model': [A, 'nobody']}).status_code == 404 and client.get('/api/compare', params={'model': [A] * 6}).status_code == 422


def test_trainings_that_differ_only_in_the_seed_show_how_much_is_luck(lab2, client, monkeypatch):
    monkeypatch.setattr(networks, 'describe', lambda model: dict(key='n', title='net', family='cnn', planes=11, inputs=None, parameters=1, layers=[]))
    db = database.writer(lab2)
    record = Recorder(db)
    recipe = dict(method='distillation', start='random', trains='policy')
    record.training('job-1', recipe | dict(seed=1), {}, {'games': 1})
    record.training('side/w1', recipe | dict(seed=2), {}, {'games': 1})
    db.close()
    (group,) = client.get('/api/tree').json()['seeds']
    assert [(m['model']['id'], m['seed'], m['rate']['rate']) for m in group['models']] == [(A, 1, 0.25), (B, 2, 0.75)]


def test_points_know_what_they_can_be_drawn_against(lab2, client):
    db = database.writer(lab2)
    Recorder(db).timing('Minimax D2', None, None, 50.0, 'one thread')
    db.close()
    answer = client.get('/api/points').json()
    assert {(p['model']['name'], p['search'], p['simulations']) for p in answer['points']} == {('old', None, None), ('new', None, None), ('new', 'puct', 100)}
    assert next(o for o in answer['opponents'] if o['name'] == 'Minimax D2')['ms'] == 50 and answer['setup'] == 'one thread'


def test_a_run_says_where_its_data_came_from_and_names_the_models(client):
    run = client.get('/api/runs/job-2').json()
    [data] = run['training']['data']
    assert (data['games'], data['weight'], data['recipe']['players'][0]['model']) == (10, 2, {'id': A, 'name': 'old'})
    assert [(t['metric'], t['value']) for t in run['tests']] == [('top1', 0.7)]  # a missing number is not a result
    assert client.get('/api/runs/side/w1').json()['training']['recipe']['parent']['name'] == 'old'


def test_progress_is_shown_only_while_a_run_is_going_on(lab2, client):
    db = database.writer(lab2)
    record = Recorder(db)
    for id, status in (('now', 'running'), ('past', 'succeeded')):
        record.run(id, experiment_id='e', name=id, kind='training', status=status, created=9.0)
        record.progress(id, done=30, total=40, unit='epochs', per_second=0.5, updated=10.0)
    db.close()
    assert client.get('/api/runs/past').json()['progress'] is None
    assert client.get('/api/status').json()['active'][0]['progress'] == dict(done=30, total=40, unit='epochs', per_second=0.5, updated=10)


@pytest.mark.parametrize('row, title, layers', [
    (dict(architecture='mlp', parameters=80977, details={'model_config.model_arch': 'mlp', 'model_config.obs_size': 292, 'model_config.hidden_layers': [128, 128]}), 'MLP 128×128', 3),
    (dict(architecture='res15x128', parameters=5700114, input='dqn_obs_cnn_v2', details={'config': {'arch': 'res15x128'}}), 'ResNet 15×128', 7)])
def test_the_layers_of_a_network_add_up_to_its_parameters(row, title, layers):
    """A description that does not explain every parameter is not shown."""
    row = dict(dict(input=None, output=None, name='x', source='old'), **row)
    row['details'] = json.dumps(row['details'])
    d = networks.describe(row)
    assert (d['title'], len(d['layers']), sum(p for *_, p in d['layers'])) == (title, layers, row['parameters'])
    assert networks.describe(dict(row, parameters=row['parameters'] + 1)) is None


def test_a_recipe_with_an_unknown_word_is_an_error(lab2, client):
    db = database.writer(lab2)
    db.execute("UPDATE trainings SET recipe = json_set(recipe, '$.surprise', 1) WHERE run_id = 'job-2'")
    db.close()
    with pytest.raises(Exception, match='surprise'):
        client.get('/api/runs/job-2')
