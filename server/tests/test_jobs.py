"""Starting and stopping runs through the old Job controller, which is played here by a small web server."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

from fastapi.testclient import TestClient
import pytest

from server.app import create_app
from server.jobs import Jobs

SAME_SITE = {'Origin': 'http://testserver'}
ENTRIES = dict(
    train_dqn=dict(kind='train', gpu=True, format='yaml', title='DQN', templates=['smoke.yaml']),
    run_arena_matrix=dict(kind='evaluate', gpu=False, format='json', title='Arena', description='Checkpoints against a gate.',
                          template=dict(candidates=[], names={}, gate='gate-v3', workers=4)))
JOB = dict(id='job-1', name='train', entrypoint='train_dqn', experiment='e', priority=2,
           spec=dict(config='lr: 0.1\n', resources=dict(cpus=6.0, memory_gb=24.0, timeout_h=3.0, gpu=True), on_success=['arena:calib-v1']))


class Controller(BaseHTTPRequestHandler):
    seen = []

    def answer(self, status, body, kind='application/json'):
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.removeprefix('/api/v1/jobs')
        if path == '/system':
            return self.answer(200, dict(gpu=dict(gpus=[dict(name='RTX')]), max_cpu_jobs=2, writes_enabled=True))
        if path == '/entrypoints':
            return self.answer(200, dict(source_commit='c' * 40, entrypoints=ENTRIES))
        if path == '/templates/train_dqn/smoke.yaml':
            return self.answer(200, 'episodes: 5\n', 'text/plain')
        if path == '/job-1':
            return self.answer(200, JOB)
        if path.startswith('/job-1/log'):
            return self.answer(200, 'line 1\nline 2\n', 'text/plain')
        self.answer(404, dict(detail='Job, entrypoint or template not found'))

    def do_POST(self):
        path, body = self.path.removeprefix('/api/v1/jobs'), self.rfile.read(int(self.headers.get('Content-Length') or 0))
        if self.headers.get('X-Platform-Token') != 'secret':
            return self.answer(401, dict(detail='Invalid platform token'))
        self.seen.append((path, json.loads(body) if body else None))
        if path == '' and json.loads(body)['name'] == 'bad name':
            return self.answer(422, dict(detail="Invalid name: 'bad name'"))
        self.answer(200, dict(id='job-2' if path == '' else 'job-1'))

    def log_message(self, *args):
        pass


@pytest.fixture
def client(lab, tmp_path):
    server = ThreadingHTTPServer(('127.0.0.1', 0), Controller)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Controller.seen.clear()
    (tmp_path / 'dist').mkdir()
    (tmp_path / 'dist/index.html').write_text('<title>lab</title>')
    with TestClient(create_app(lab, 0, tmp_path / 'dist', jobs=Jobs(f'http://127.0.0.1:{server.server_port}/api/v1/jobs'))) as client:
        yield client
    server.shutdown()


def test_the_kinds_of_runs_come_from_the_controller(client):
    o = client.get('/api/jobs/options').json()
    assert (o['writes'], o['gpu'], o['cpu_runs'], o['source']) == (True, 'RTX', 2, 'c' * 40)
    assert [(e['id'], e['gpu'], e['format'], e['templates'], e['follow_ups'], e['cpus']) for e in o['entries']] == [
        ('train_dqn', True, 'yaml', ['smoke.yaml'], True, 6), ('run_arena_matrix', False, 'json', [], False, 4)]


def test_a_draft_starts_from_an_example_a_file_an_earlier_run_or_a_model(client):
    blank = client.get('/api/jobs/draft?entry=run_arena_matrix').json()
    assert json.loads(blank['config'])['gate'] == 'gate-v3' and (blank['cpus'], blank['format']) == (4, 'json')
    assert client.get('/api/jobs/draft?entry=train_dqn&template=smoke.yaml').json()['config'] == 'episodes: 5\n'
    again = client.get('/api/jobs/draft?run=job-1').json()
    assert (again['entry'], again['name'], again['experiment'], again['config'], again['timeout_h'], again['on_success'], again['priority']) == (
        'train_dqn', 'train', 'e', 'lr: 0.1\n', 3, ['arena:calib-v1'], 2)
    rating = client.get('/api/jobs/draft?model=new').json()
    assert json.loads(rating['config']) == dict(candidates=['b' * 64], names={'b' * 64: 'new-argmax'}, gate='calib-v1', workers=8)
    assert (rating['entry'], rating['name'], rating['cpus']) == ('run_arena_matrix', 'new-calib', 8)
    for missing in ('entry=none', 'run=job-9', 'model=unknown', 'entry=train_dqn&template=none.yaml'):
        assert client.get(f'/api/jobs/draft?{missing}').status_code == 404
    assert client.get('/api/jobs/draft').status_code == 422


def test_a_run_is_started_with_the_token_and_the_controller_s_refusal_is_passed_on(client):
    draft = client.get('/api/jobs/draft?run=job-1').json()
    assert client.post('/api/jobs', json=dict(draft, token='secret')).status_code == 403  # not from this website
    wrong = client.post('/api/jobs', json=dict(draft, token='guess'), headers=SAME_SITE)
    assert (wrong.status_code, wrong.json()['detail']) == (401, 'Invalid platform token') and not Controller.seen
    refused = client.post('/api/jobs', json=dict(draft, name='bad name', token='secret'), headers=SAME_SITE)
    assert (refused.status_code, refused.json()['detail']) == (422, "Invalid name: 'bad name'")
    started = client.post('/api/jobs', json=dict(draft, name='again', token='secret'), headers=SAME_SITE)
    assert started.json() == dict(id='job-2', known=False)
    assert Controller.seen[-1] == ('', dict(entrypoint='train_dqn', config='lr: 0.1\n', name='again', experiment='e', priority=2,
                                            resources=dict(cpus=6.0, memory_gb=24.0, timeout_h=3.0), on_success=['arena:calib-v1']))


def test_a_run_is_stopped_and_its_output_read(client):
    assert client.post('/api/jobs/job-1/cancel', json=dict(token='guess'), headers=SAME_SITE).status_code == 401
    assert client.post('/api/jobs/job-1/cancel', json=dict(token='secret'), headers=SAME_SITE).json() == dict(id='job-1', known=True)
    assert Controller.seen[-1] == ('/job-1/cancel', None)
    assert client.get('/api/jobs/job-1/log').json() == dict(text='line 1\nline 2\n')
    assert client.get('/api/jobs/job-9/log').status_code == 404


def test_a_controller_that_is_down_is_said_so(lab, tmp_path):
    with TestClient(create_app(lab, 0, tmp_path, jobs=Jobs('http://127.0.0.1:9/api/v1/jobs', timeout=2))) as client:
        answer = client.get('/api/jobs/options')
        assert answer.status_code == 503 and 'did not answer' in answer.json()['detail']
