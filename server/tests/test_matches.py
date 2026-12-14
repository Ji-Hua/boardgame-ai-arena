"""The play page: a person against a recorded player, move by move."""
from fastapi.testclient import TestClient
import pytest

from server.app import create_app
from server.play import rules

SAME_SITE = {'Origin': 'http://testserver'}


@pytest.fixture
def client(lab, tmp_path):
    with TestClient(create_app(lab, 0, tmp_path / 'dist')) as client:
        yield client


def post(client, address, body=None):
    return client.post(f'/api/play{address}', json=body, headers=SAME_SITE)


def d1(client):
    return next(o['id'] for o in client.get('/api/play/opponents').json() if o['name'] == 'Minimax D1')


def test_only_players_whose_moves_can_be_repeated_here_are_offered(client):
    offered = client.get('/api/play/opponents').json()
    assert {o['name'] for o in offered} == {'Minimax D1', 'Minimax D2', 'Minimax D3'}  # the models' files are not on this machine
    assert post(client, '', {'opponent': 9999, 'seat': 1}).status_code == 404


def test_a_move_is_answered_and_refused_when_it_is_not_the_newest(client):
    game = post(client, '', {'opponent': d1(client), 'seat': 1}).json()
    assert (game['moves'], game['position']['turn'], len(game['legal']), game['ending']) == ([], 1, 131, None)
    assert client.post(f"/api/play/{game['id']}/moves", json={'ply': 0, 'move': 37}).status_code == 403  # from another website
    after = post(client, f"/{game['id']}/moves", {'ply': 0, 'move': 37}).json()
    assert after['moves'][0] == 37 and len(after['moves']) == 2 and after['position']['turn'] == 1 and after['before']['turn'] == 2
    assert post(client, f"/{game['id']}/moves", {'ply': 0, 'move': 38}).status_code == 409
    assert post(client, f"/{game['id']}/moves", {'ply': 2, 'move': 40}).status_code == 422  # three squares at once
    back = post(client, f"/{game['id']}/takeback").json()
    assert (back['moves'], back['takebacks'], len(back['legal'])) == ([], 1, 131)
    assert post(client, f"/{game['id']}/takeback").status_code == 409


def test_the_opponent_opens_when_the_person_plays_second_and_resigning_ends_the_game(client):
    game = post(client, '', {'opponent': d1(client), 'seat': 2}).json()
    assert len(game['moves']) == 1 and game['position']['turn'] == 2 and game['legal']
    over = post(client, f"/{game['id']}/resign").json()
    assert (over['ending'], over['winner'], over['legal']) == ('resigned', 1, [])
    assert post(client, f"/{game['id']}/moves", {'ply': 1, 'move': 43}).status_code == 409
    assert post(client, f"/{game['id']}/takeback").status_code == 409
    assert client.get('/api/play/nothing').status_code == 404


def test_a_finished_game_is_listed_with_the_others_and_can_be_reviewed(client):
    game = post(client, '', {'opponent': d1(client), 'seat': 1}).json()
    while game['ending'] is None:
        state = rules.states(game['moves'])[-1]
        closer = min((m for m in game['legal'] if m < 81), key=lambda m: rules.paths(rules.ENGINE.apply_action(state, rules.action(m, state.current_player)))[0])
        game = post(client, f"/{game['id']}/moves", {'ply': len(game['moves']), 'move': closer}).json()
    assert game['ending'] == 'goal' and game['winner'] in (1, 2)
    listed = client.get('/api/games', params={'people': True}).json()['games']
    assert [(g['id'], [p['name'] for p in g['players']], g['winner']) for g in listed] == [(f"play-{game['id']}", ['玩家', 'Minimax D1'], game['winner'])]
    shown = client.get(f"/api/games/play-{game['id']}").json()
    assert shown['moves'] == game['moves'] and shown['players'][1]['id'] == d1(client) and shown['ending'] == 'goal'
