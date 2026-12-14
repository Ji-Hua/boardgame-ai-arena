"""The same answers in Chinese and in English: only the texts differ."""
from fastapi.testclient import TestClient
import pytest

from server import db as database
from server.app import create_app
from server.record import Recorder

SAME_SITE = {'Origin': 'http://testserver'}
ENGLISH = {'X-Lang': 'en'}


@pytest.fixture
def client(lab, tmp_path):
    db = database.writer(lab)
    record = Recorder(db)
    record.describe_experiment('e', '一个实验', '有用吗？', None, english=('An experiment', 'Does it help?', None))
    record.card('b' * 64, title='新模型', note='更大', comparison='对照', title_en='New model', note_en=None, comparison_en='The comparison')
    record.card('a' * 64, title='旧模型', comparison='对照', title_en='Old model', comparison_en='The comparison')
    db.close()
    with TestClient(create_app(lab, 0, tmp_path / 'dist')) as client:
        yield client


def test_texts_of_the_records_come_in_the_language_asked_for_and_fall_back_to_chinese(client):
    zh, en = client.get('/api/experiments/e').json(), client.get('/api/experiments/e', headers=ENGLISH).json()
    assert (zh['title'], zh['question'], en['title'], en['question']) == ('一个实验', '有用吗？', 'An experiment', 'Does it help?')
    assert zh['texts'] == en['texts'] == dict(title='一个实验', title_en='An experiment', question='有用吗？', question_en='Does it help?', conclusion=None, conclusion_en=None)
    assert [r['experiment']['name'] for r in en['training']] == ['An experiment'] * 2 and len(zh['training']) == 2  # in every part of the answer
    assert {k: v for k, v in zh.items() if k not in ('title', 'question', 'training')} == {k: v for k, v in en.items() if k not in ('title', 'question', 'training')}
    cards = {c['id'][0]: c for c in client.get('/api/tree', headers=ENGLISH).json()['cards']}
    assert (cards['b']['title'], cards['b']['note'], cards['b']['comparison'], cards['b']['comparison_title']) == ('New model', '更大', '对照', 'The comparison')
    branch, = [b for b in client.get('/api/tree', headers=ENGLISH).json()['branches'] if b['id'] == '对照']
    assert branch['title'] == 'The comparison'
    assert [r['title'] for r in client.get('/api/tree').json()['routes']] != [r['title'] for r in client.get('/api/tree', headers=ENGLISH).json()['routes']]


def test_an_edit_keeps_both_languages(client):
    done = client.patch('/api/experiments/e', json={'conclusion': '有用', 'conclusion_en': 'It helped'}, headers=SAME_SITE | ENGLISH).json()
    assert done['conclusion'] == 'It helped' and done['texts']['conclusion'] == '有用'
    assert client.get('/api/experiments/e').json()['conclusion'] == '有用'
    tree = client.patch(f"/api/tree/{'b' * 64}", json={'note': '大', 'note_en': 'Big'}, headers=SAME_SITE | ENGLISH).json()
    assert next(c for c in tree['cards'] if c['id'] == 'b' * 64)['note'] == 'Big'
