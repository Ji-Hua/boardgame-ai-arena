import sqlite3

import pytest

from server import db as database, rating
from server.record import Recorder, describe_player


@pytest.fixture
def lab(tmp_path):
    """A small database: two models (the second trained from the first), Minimax D1-D3 and 60 openings."""
    path = tmp_path / 'lab.sqlite'
    db = database.writer(path)
    record = Recorder(db)
    record.experiment('e', 'An experiment', 'Does it help?')
    record.run('job-1', experiment_id='e', name='train', kind='training', status='succeeded', created=1.0, finished=2.0, config='{"lr": 1}')
    record.run('side/w1', experiment_id='e', name='w1', kind='training', status='failed', error='out of memory', created=3.0)
    record.curve('job-1', 'loss', [(1, 0.5), (2, 0.25)], 'epoch')
    record.model('a' * 64, ['old'], run_id='job-1', experiment_id='e', path='/a.pt', trained=1.0, output='policy_logits')
    record.model('b' * 64, ['new', 'w1'], run_id='side/w1', experiment_id='e', path='/b.pt', parent='a' * 64, trained=2.0)
    record.model('c' * 64, ['never played'], experiment_id='e', path='/c.pt')
    _, openings = record.book('daily', 'daily', [dict(number=i, position=f'p{i}', state={}) for i in range(60)])
    d1, d2, d3 = (record.player(describe_player('minimax', depth=d)) for d in (1, 2, 3))
    players = {name: record.player(describe_player('model', model=name[0] * 64, **how)) for name, how in
               (('a', {}), ('b', {}), ('b100', dict(search='puct', simulations=100)))}
    record.evaluation('job-1', run_id='job-1', title='match', book_id='daily', finished=2.0)
    wins = dict(a=0.25, b=0.75, b100=0.9)
    for name, player in players.items():
        for i, o in openings.items():
            for opponent in (d2, d3):
                first = 1 if i < wins[name] * 60 else 2
                record.games('job-1', [(player, opponent, o, first, 'goal', bytes([i, 1])), (opponent, player, o, 3 - first, 'goal', bytes([i, 2]))])
    record.games('job-1', [(d1, d2, openings[0], 2, 'goal', b'x')])
    rating.compute(db)
    db.close()
    return path
