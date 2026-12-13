"""AlphaZero-lite self-play with the search tree in Rust (``alphazero.search_backend``) plays the same games."""
import numpy as np
import pytest
import torch

from agent_system.training.dqn.alphazero_lite import collect, search_backend
from agent_system.training.dqn.model import CNNQNetwork
from agent_system.training.dqn.policy_research import ComputeMeter

# Distillation-style teacher: PUCT with root noise and Gumbel targets, alternating behaviour.
CONFIG = {"phase": "distillation", "batch_seed": 42, "rollout_seed": 911, "random_prefix_max": 8, "max_plies": 14,
          "search": {"simulations": 16, "c_puct": 1.5, "max_depth": 128, "dirichlet_alpha": .15, "noise_fraction": .25},
          "targets": {"behavior": "alternate", "gumbel": {"max_considered": 8}}, "temperature_plies": 4}
TIMING = ("seconds",)


def network(value_arch=None):
    torch.manual_seed(5)
    kwargs = {"value_arch": value_arch} if value_arch else {}
    return CNNQNetwork(cnn_channels=[4], dense_width=16, value_head=True, **kwargs).eval()


def play(net, backend):
    rows, totals, traces, keys = collect(net, dict(CONFIG, search_backend=backend), 0, 6, "cpu", ComputeMeter("cpu"))
    return rows, {k: v for k, v in totals.items() if not any(t in k for t in TIMING)}, traces, keys


@pytest.mark.parametrize("value_arch", [None, {"source": "hidden", "width": 8, "path": True}])
def test_rust_backend_plays_the_python_games(value_arch):
    net = network(value_arch)
    py_rows, py_totals, py_traces, py_keys = play(net, "python")
    rs_rows, rs_totals, rs_traces, rs_keys = play(net, "rust")
    assert rs_traces == py_traces and rs_keys == py_keys
    assert rs_totals == py_totals
    assert len(rs_rows) == len(py_rows)
    for a, b in zip(py_rows, rs_rows):
        assert a.keys() == b.keys()
        for key in a:
            x, y = a[key], b[key]
            if key == "pi_gumbel":  # Gumbel: equal up to exp/log rounding in the last bit.
                np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=0, atol=1e-9)
            elif isinstance(x, np.ndarray):
                np.testing.assert_array_equal(x, y)
            else:
                assert x == y, key


def test_unknown_search_backend_is_refused():
    with pytest.raises(ValueError, match="search_backend"):
        search_backend({"search_backend": "cuda"})
    assert search_backend({}) == "python"
