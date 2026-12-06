from agent_system.training.dqn.behaviour import window_rates


def test_rates_use_games_and_decisions_as_denominators():
    rates = window_rates(games=4, wins=1, losses=2, truncated=1, decisions=10, repeated=3, wall_decisions=4,
                         lengths=[3, 5, 10, 6])
    assert rates == dict(win_rate=.25, loss_rate=.5, truncation_rate=.25, repeat_rate=.3, wall_ratio=.4,
                         avg_episode_length=6.0, max_episode_length=10)


def test_unmeasured_counts_and_empty_windows_are_left_out():
    assert window_rates(games=2, truncated=0, decisions=6, repeated=0) == dict(truncation_rate=0., repeat_rate=0.)
    assert window_rates(games=0, wins=0, losses=0, truncated=0, decisions=0, repeated=0) == {}
