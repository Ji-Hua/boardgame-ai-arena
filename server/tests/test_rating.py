import sqlite3

import pytest

from server import db as database, rating


@pytest.fixture
def db():
    db = sqlite3.connect(':memory:', isolation_level=None)
    database.migrate(db)
    db.execute("INSERT INTO books VALUES ('b', 'daily', 2)")
    for i in (1, 2):
        db.execute("INSERT INTO openings (id, book_id, number, position, state) VALUES (?, 'b', ?, ?, '{}')", (i, i, f'p{i}'))
    db.execute("INSERT INTO books VALUES ('copy', 'retired', 1)")
    db.execute("INSERT INTO openings (id, book_id, number, position, state) VALUES (3, 'copy', 1, 'p1', '{}')")
    for i, depth in ((1, 1), (2, 2)):
        db.execute("INSERT INTO players (id, key, name, kind, depth, deterministic, settings) VALUES (?, ?, ?, 'minimax', ?, 1, '{}')", (i, str(i), f'D{depth}', depth))
    for e in ('first', 'second'):
        db.execute("INSERT INTO evaluations (id, title, source) VALUES (?, ?, 'test')", (e, e))
    return db


def play(db, evaluation, opening, p1, p2, winner, moves):
    db.execute("INSERT INTO games (evaluation_id, opening_id, p1, p2, winner, ending, moves) VALUES (?, ?, ?, ?, ?, 'goal', ?)",
               (evaluation, opening, p1, p2, winner, moves))


def result(db, player, opponent, scope='all'):
    return db.execute('SELECT games, openings, wins, draws, losses, rate FROM results WHERE (player, opponent, scope) = (?, ?, ?)', (player, opponent, scope)).fetchone()


def test_an_identical_game_counts_once_but_stays_in_its_evaluation(db):
    play(db, 'first', 1, 2, 1, 1, b'ab')
    play(db, 'first', 1, 1, 2, 2, b'cd')
    play(db, 'second', 3, 2, 1, 1, b'ab')  # the same position under another book, the same moves
    play(db, 'second', 3, 2, 1, 2, b'xy')  # the same position, another game
    rating.compute(db)
    assert result(db, 2, 1) == (3, 1, 3, 0, 1, pytest.approx(2 / 3))  # three different games of four; the wins, draws and losses are of all four
    assert result(db, 2, 1, 'second') == (2, 1, 1, 0, 1, 0.5)
    assert db.execute("SELECT scope, games, played FROM results WHERE (player, opponent) = (2, 1) ORDER BY scope").fetchall() == [('all', 3, 4), ('first', 2, 2), ('second', 2, 2), ('set:daily', 2, 2), ('set:retired', 2, 2)]
    assert db.execute('SELECT count(*) FROM games WHERE repeat_of IS NOT NULL').fetchone() == (1,)


def test_control_games_from_the_standard_position_are_not_rated(db):
    play(db, 'first', None, 2, 1, 1, b'ab')
    play(db, 'first', 1, 2, 1, 0, b'ab')
    rating.compute(db)
    assert result(db, 2, 1)[:5] == (1, 1, 0, 1, 0)


def test_both_directions_agree(db):
    for k, (opening, winner) in enumerate(((1, 1), (1, 2), (2, 1), (2, 0))):
        play(db, 'first', opening, 2, 1, winner, bytes([k]))
    rating.compute(db)
    a, b = result(db, 2, 1), result(db, 1, 2)
    assert (a[2], a[3], a[4]) == (b[4], b[3], b[2]) and a[5] + b[5] == 1


def test_error_is_computed_over_openings():
    # Each opening is always split 1:1, so the rate is known exactly even though single games vary.
    assert rating.summarize({i: [1, 0] for i in range(50)}) == (0.5, pytest.approx(3 / 50))
    rate, error = rating.summarize({i: [i % 2] * 2 for i in range(100)})
    assert rate == 0.5 and error == pytest.approx(1.96 * 0.5025 / 10, rel=1e-3)
    assert rating.summarize({1: [1, 1]}) == (1, None)


def test_rating_order_anchor_and_unconnected_players():
    elo = rating.fit({(1, 2): (30, 100), (2, 3): (40, 100), (8, 9): (5, 10)}, anchor=1)
    assert elo[1] == (1500.0, 0.0) and 1500 < elo[2][0] < elo[3][0]
    assert set(elo) == {1, 2, 3}
