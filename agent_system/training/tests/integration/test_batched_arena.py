"""Cross-game batching (runtime/search/batching.py): padded passes, waiting rules, errors, and Arena games whose
results do not depend on how many games share a worker."""
import hashlib
import threading

import numpy as np
import pytest
import torch

from agent_system.evaluation.arena import matrix
from agent_system.runtime.search import batching
from agent_system.training.dqn.action_space import ACTION_COUNT
from agent_system.training.dqn.checkpoint import save_checkpoint
from agent_system.training.dqn.model import CNNQNetwork


class RowEvaluator:
    """Row-wise outputs (value = first input of the row); records the size of every pass."""
    path_input = "raw"

    def __init__(self, depends_on_batch=False):
        self.passes, self.depends = [], depends_on_batch

    def evaluate(self, inputs, count):
        obs, legal, path = inputs()
        assert len(obs) == len(legal) == count and (path is None or len(path) == count)
        self.passes.append(count)
        values = obs[:, 0].astype(np.float64) + (count if self.depends else 0)
        probs = np.where(legal, 1.0, 0.0) / legal.sum(axis=1, keepdims=True)
        return probs, values


def request(value, rows=1, path=None):
    obs = np.full((rows, 2), value, dtype=np.float32)
    legal = np.zeros((rows, ACTION_COUNT), dtype=bool)
    legal[:, 0] = True
    return lambda: (obs, legal, path)


def run_threads(batcher, jobs):
    """jobs: callables run as participants, started together; returns their results in order."""
    results, gate = [None] * len(jobs), threading.Barrier(len(jobs))

    def run(i):
        with batcher.participant():
            gate.wait()
            results[i] = jobs[i]()
    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(jobs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
        assert not t.is_alive(), "batching deadlocked"
    return results


def test_waiting_games_share_one_padded_pass_and_get_their_own_rows():
    batcher, ev = batching.Batcher(), RowEvaluator()
    jobs = [lambda v=v: batcher.evaluate(ev, request(v, rows=2), 2) for v in range(5)]
    results = run_threads(batcher, jobs)
    for v, (probs, values) in enumerate(results):
        np.testing.assert_array_equal(values, [v, v])
        assert probs.shape == (2, ACTION_COUNT)
    # the one-time reproducibility check (2 passes) and then one pass for all ten rows, padded to 16
    assert ev.passes[-1] == batching.MIN_ROWS and batcher.stats["passes"] == 1 and batcher.stats["rows"] == 10


def test_a_game_that_finishes_without_asking_does_not_block_the_others():
    batcher, ev = batching.Batcher(), RowEvaluator()
    results = run_threads(batcher, [lambda: batcher.evaluate(ev, request(3), 1), lambda: "done"])
    assert results[1] == "done" and results[0][1][0] == 3


def test_errors_reach_every_waiting_game_and_batch_dependence_is_refused():
    class Broken(RowEvaluator):
        def evaluate(self, inputs, count):
            raise ValueError("Non-finite policy/value output")
    batcher = batching.Batcher()
    for ev, error in ((Broken(), ValueError), (RowEvaluator(depends_on_batch=True), RuntimeError)):
        def ask(ev=ev, error=error):
            with pytest.raises(error):
                batcher.evaluate(ev, request(1), 1)
            return True
        assert run_threads(batcher, [ask, ask]) == [True, True]
    with pytest.raises(RuntimeError):
        batching.Batcher().evaluate(RowEvaluator(), request(1), 1)  # outside a game thread


def test_padding_keeps_raw_path_inputs_and_path_features_aligned():
    raws = [("a",), ("b",)]
    obs, legal, path = batching._pad([request(1, 2, raws)(), request(2, 1, [("c",)])()], 16)
    assert len(obs) == len(legal) == len(path) == 16 and path[:3] == [("a",), ("b",), ("c",)] and legal[3:].all()
    features = np.arange(6, dtype=np.float32).reshape(3, 2)
    _, _, path = batching._pad([request(1, 3, features)()], 16)
    assert path.shape == (16, 2) and (path[3:] == features[-1]).all()


@pytest.fixture
def batched_worker(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(3)
    network = CNNQNetwork(cnn_channels=[4], dense_width=16, value_head=True)
    path = tmp_path / "model.pt"
    save_checkpoint(path, network, model_arch="cnn", algorithm="value_calibration",
                    eval_summary={"output_semantics": "policy_logits", "value_head_status": "calibrated"})
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    matrix._materialized.cache_clear()
    matrix.worker_init(batched=True)
    yield {"id": "net", "deterministic": True, "policy": {"type": "top_k", "k": 1},
           "algo": {"type": "mcts", "params": {"checkpoint": str(path), "sha256": sha, "simulations": 12, "backend": "rust"}}}
    batching._active = None
    matrix._materialized.cache_clear()


def test_arena_results_do_not_depend_on_how_many_games_share_a_worker(batched_worker):
    greedy = {"id": "greedy", "algo": {"type": "greedy", "params": {}}, "policy": {"type": "top_k", "k": 1}}
    openings = matrix.make_openings(6, 5)
    tasks = [(batched_worker, greedy, o) for o in openings]
    one = matrix.play_blocks(tasks, 40, 1, games=1)
    many = matrix.play_blocks(tasks, 40, 1, games=6)
    for a, b in zip(one, many):
        for x, y in zip(a["games"], b["games"]):
            assert x["error"] is None and x["trajectory_hash"] == y["trajectory_hash"]
            assert x["decision_diagnostics"]["net"] == y["decision_diagnostics"]["net"]  # per-game statistics
    assert batching.active().stats["rows"] > batching.active().stats["passes"]  # games really shared passes
    with pytest.raises(ValueError):  # the Python search cannot batch across games
        spec = dict(batched_worker, algo=dict(batched_worker["algo"], params=dict(batched_worker["algo"]["params"], backend="python")))
        matrix._materialized.cache_clear()
        matrix._materialized(__import__("json").dumps(spec, sort_keys=True))
