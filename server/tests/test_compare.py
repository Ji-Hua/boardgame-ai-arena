import pytest

from server.compare import difference


def test_shared_openings_are_used_when_they_say_more():
    # Luck of the opening dominates, but a is better by one point in ten on each: only the opening-by-opening view sees it.
    b = {i: (i % 2) * 0.8 for i in range(100)}
    a = {i: v + 0.1 for i, v in b.items()}
    d = difference(a, b)
    assert d['paired'] and d['verdict'] == 'better' and d['difference'] == pytest.approx(0.1) and d['openings'] == 100


def test_few_shared_openings_do_not_replace_many_games():
    a = {i: 1.0 if i % 10 else 0.0 for i in range(1000)}
    b = {i: 1.0 if i % 2 else 0.0 for i in range(950, 1950)}
    d = difference(a, b)
    assert not d['paired'] and d['verdict'] == 'better' and d['difference'] == pytest.approx(0.4)


def test_no_games_no_verdict():
    assert difference({}, {1: 1.0}) is None and difference(None, {1: 1.0}) is None
