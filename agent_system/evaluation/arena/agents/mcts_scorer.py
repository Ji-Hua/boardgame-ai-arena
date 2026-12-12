"""Checkpoint-pinned search adapter (PUCT or Gumbel AlphaZero); evaluation is deterministic and memoryless."""
import hashlib
import threading

import numpy as np

from agent_system.evaluation.arena.agents.core import Scorer
from agent_system.runtime.inference.dqn import DQNInference
from agent_system.runtime.search import batching
from agent_system.runtime.search.gumbel import GumbelConfig, gumbel_search_batch
from agent_system.runtime.search.puct import PathValueEvaluator, SearchConfig, TorchEvaluator, search_batch
from agent_system.runtime.service.agents.greedy_agent import _build_state, _engine_action_to_wire
from agent_system.training.dqn.action_space import PAWN_ID_END
from agent_system.training.dqn.observation_cnn import encode_observation_cnn

ALGORITHMS = ("puct", "gumbel")
BACKENDS = ("python", "rust")


def root_coverage(root, chosen_index):
    """Per-decision root statistics; summed over decisions by the Arena (divide by ``root_searches``).

    Prior rank 1 is the policy's first choice. A "low-prior wall" is a chosen wall the prior ranks below 5th.
    """
    if root.terminal:
        return {}
    order = np.lexsort((root.ids, -root.prior))
    rank = int(np.nonzero(order == chosen_index)[0][0]) + 1
    visited = root.visits > 0
    wall = int(root.ids[chosen_index]) >= PAWN_ID_END
    return {"root_searches": 1, "root_legal_actions": len(root.ids), "root_visited_actions": int(visited.sum()),
            "root_visited_walls": int((visited & (root.ids >= PAWN_ID_END)).sum()),
            "selected_prior_rank_sum": rank, "selected_wall": int(wall),
            "selected_wall_prior_rank_gt5": int(wall and rank > 5)}


def decision_rng(state, seed):
    """Gumbel noise generator from the position (its search key, the v1 planes) and the agent's seed:
    the same position always gets the same noise, so the agent stays deterministic and memoryless."""
    key = np.asarray(encode_observation_cnn(state), dtype=np.float32).tobytes()
    digest = hashlib.sha256(key + int(seed).to_bytes(8, "little", signed=True)).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


class MCTSScorer(Scorer):
    # Definitions are shared by the games a worker plays at once (cross-game batching): per-decision results
    # belong to the thread that made the decision.
    last_stats = property(lambda self: getattr(self._local, "stats", {}), lambda self, v: setattr(self._local, "stats", v))
    last_result = property(lambda self: getattr(self._local, "result", None), lambda self, v: setattr(self._local, "result", v))

    def __init__(self, checkpoint, sha256, device="cpu", simulations=50, c_puct=1.5, max_depth=128, value="network",
                 algorithm="puct", max_considered=16, gumbel_scale=1.0, seed=0, backend="python", mirror=False):
        """``value="network"`` uses the checkpoint's value head. A ``PATH_VALUES`` key keeps the network's
        policy priors and replaces leaf values with that fixed shortest-path formula (no value head needed).
        ``algorithm="gumbel"`` searches with Gumbel AlphaZero (``max_considered``, ``gumbel_scale``; c_puct is
        unused); its Gumbel noise is a function of the position and ``seed``. ``backend="rust"`` runs the same
        search with its tree in the Rust engine (``runtime/search/rust.py``). ``mirror=True`` averages every leaf
        evaluation with its left-right mirror image (network values only)."""
        if algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}")
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        if backend == "rust":
            from agent_system.runtime.search import rust
            self._puct, self._gumbel = rust.search_batch, rust.gumbel_search_batch
        else:
            self._puct, self._gumbel = search_batch, gumbel_search_batch
        self._local = threading.local()
        self.inference = DQNInference(checkpoint, sha256, device)
        self.algorithm, self.seed = algorithm, int(seed)
        if algorithm == "puct":
            self.config = SearchConfig(simulations=simulations, c_puct=c_puct, max_depth=max_depth)
        else:
            self.config = GumbelConfig(simulations=simulations, max_considered=max_considered,
                                       gumbel_scale=gumbel_scale, max_depth=max_depth)
        if value == "network":
            if self.inference.metadata["eval_summary"].get("value_head_status") not in {"calibrated", "trained"}:
                raise ValueError("MCTS requires outcome calibration; random value heads are not supported")
            self.evaluator = TorchEvaluator(self.inference.network, device, mirror=mirror)
        else:
            if mirror:
                raise ValueError("mirror averaging applies to network values only")
            if self.inference.metadata["output_semantics"] != "policy_logits":
                raise ValueError("Path-value MCTS needs policy logits for its priors, not action values")
            self.evaluator = PathValueEvaluator(self.inference.network, value, device)
        if batching.active() is not None:
            if backend != "rust":
                raise ValueError("Cross-game batching needs the Rust search backend")
            self.evaluator = batching.BatchedEvaluator(self.evaluator, batching.active())
        self.last_stats, self.last_result = {}, None

    def score(self, state):
        before = self.evaluator.stats.copy()
        engine_state = _build_state(state)
        if self.algorithm == "puct":
            result = self._puct([engine_state], self.evaluator, self.config)[0]
        else:
            result = self._gumbel([engine_state], self.evaluator, self.config, rngs=[decision_rng(engine_state, self.seed)])[0]
        self.last_result = result
        self.last_stats = {**result.stats, "forward_batches": self.evaluator.stats["forward_batches"] - before["forward_batches"]}
        root = result.root
        ranked = result.ranked_indices
        self.last_stats["search_changed_policy_argmax"] = int(result.action_id != int(root.ids[root.prior.argmax()]))
        self.last_stats.update(root_coverage(root, ranked[0]))
        if self.algorithm == "puct":
            # TopKPolicy is stable: visit ties resolve by prior, then action index.
            return [(_engine_action_to_wire(root.actions[i], state["current_player"]), float(root.visits[i])) for i in ranked]
        # Gumbel: the Sequential Halving winner first, then by improved policy; scores are strictly decreasing.
        return [(_engine_action_to_wire(root.actions[i], state["current_player"]), float(len(ranked) - n))
                for n, i in enumerate(ranked)]
