from fastapi.testclient import TestClient
import pytest

from server import db as database
from server.app import create_app

SAME_SITE = {'Origin': 'http://testserver'}


@pytest.fixture
def client(lab, tmp_path):
    (tmp_path / 'dist/assets').mkdir(parents=True)
    (tmp_path / 'dist/index.html').write_text('<title>lab</title>')
    (tmp_path / 'dist/assets/a.js').write_text('1')
    with TestClient(create_app(lab, 0, tmp_path / 'dist')) as client:
        yield client


def test_ranking_separates_playing_directly_from_search(client):
    r = client.get('/api/models').json()
    assert [(p['name'], p['d2']['games']) for p in r['direct']] == [('new', 120), ('old', 120)]
    assert not any(p['enough'] or p['leading'] for p in r['direct'])  # 60 openings leave about 11 points of error
    assert [p['name'] for p in r['search']] == ['new · PUCT 100'] and [m['name'] for m in r['untested']] == ['never played']


def test_a_model_is_found_by_sha_prefix_or_any_name_and_compared_with_its_parent(client):
    for key in ('b' * 64, 'bbbb', 'new', 'w1'):
        m = client.get(f'/api/models/{key}').json()
        assert m['name'] == 'new' and m['parent']['name'] == 'old'
    [d2, d3] = m['change']['differences']
    assert (d2['opponent'], d2['search'], d2['verdict'], d2['paired'], d2['openings']) == ('D2', None, 'better', True, 60)
    assert d2['difference'] == pytest.approx(0.5) and m['seats'][0]['first'] == pytest.approx(0.75)
    assert client.get('/api/models/zzzz').status_code == client.get('/api/models/unknown').status_code == 404


def test_experiment_shows_runs_with_their_models_and_errors(client):
    e = client.get('/api/experiments/e').json()
    assert (e['runs'], e['failed'], e['models'], e['question']) == (2, 1, 3, 'Does it help?')
    assert [(r['name'], r['error'], [m['name'] for m in r['models']]) for r in e['training']] == [('w1', 'out of memory', ['new']), ('train', None, ['old'])]
    assert client.get('/api/experiments/none').status_code == 404


def test_run_ids_may_contain_a_slash_and_curves_come_separately(client):
    assert client.get('/api/runs/side/w1').json()['error'] == 'out of memory'
    run = client.get('/api/runs/job-1').json()
    assert run['curves'] == [{'id': 'loss', 'name': ''}] and {r['opponent'] for r in run['evaluation']['results']} == {'Minimax D2', 'Minimax D3'}
    assert client.get('/api/curves', params={'run': ['job-1', 'side/w1']}).json() == {
        'job-1': [{'part': '', 'metric': 'loss', 'axis': 'epoch', 'points': [[1, 0.5], [2, 0.25]]}], 'side/w1': []}


def test_a_conclusion_can_be_written_only_from_the_website_itself(client):
    assert client.patch('/api/experiments/e', json={'conclusion': 'x'}).status_code == 403
    assert client.patch('/api/experiments/e', json={'conclusion': 'x'}, headers={'Origin': 'http://evil.example'}).status_code == 403
    done = client.patch('/api/experiments/e', json={'conclusion': 'It helped.'}, headers=SAME_SITE).json()
    assert (done['conclusion'], done['question']) == ('It helped.', 'Does it help?')
    assert client.patch('/api/experiments/e', json={'baseline': 'nope'}, headers=SAME_SITE).status_code == 422
    assert client.patch('/api/experiments/e', json={'title': ''}, headers=SAME_SITE).status_code == 422
    assert client.patch('/api/experiments/none', json={'title': 'x'}, headers=SAME_SITE).status_code == 404


def test_website_addresses_fall_back_to_the_start_page_but_api_and_files_outside_do_not(client):
    assert '<title>lab' in client.get('/models/abc').text and client.get('/assets/a.js').text == '1'
    assert client.get('/api/nothing').status_code == 404
    assert '<title>lab' in client.get('/..%2f..%2flab.sqlite').text


def test_migrations_run_once(lab):
    db = database.writer(lab)
    assert db.execute('PRAGMA user_version').fetchone()[0] >= 1 and db.execute('SELECT count(*) FROM models').fetchone()[0] == 3
    with pytest.raises(RuntimeError), database.transaction(db):
        db.execute("UPDATE models SET name = 'x'")
        raise RuntimeError
    assert db.execute("SELECT count(*) FROM models WHERE name = 'x'").fetchone()[0] == 0


def test_the_published_api_description_is_current():
    """If this fails, run ``python -m server.openapi`` and ``npm run api-types --workspace web``."""
    from server import openapi
    assert openapi.TARGET.read_text() == openapi.text()


def test_one_snapshot_a_day_and_only_the_last_ones_are_kept(lab, tmp_path):
    db, folder = database.writer(lab), tmp_path / 'snapshots'
    folder.mkdir()
    for day in range(1, 9):
        (folder / f'lab-2020010{day}.sqlite').write_text('old')
    made = database.snapshot(db, folder, keep=3)
    assert database.snapshot(db, folder, keep=3) is None
    assert sorted(p.name for p in folder.iterdir()) == ['lab-20200107.sqlite', 'lab-20200108.sqlite', made.name]
    assert database.reader(made).execute('SELECT count(*) FROM models').fetchone()[0] == 3
