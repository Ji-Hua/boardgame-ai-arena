"""Online realization of a checkpoint-pinned search Agent: PUCT or Gumbel AlphaZero over a network.

The Arena's ``MCTSScorer`` does the search, so a season Agent plays the same moves here as in its
evaluation games. ``backend="rust"`` (the gameplay default) keeps the tree in the Rust engine.
"""
import random

from agent_system.runtime.service.base_agent import BaseAgent


class MCTSAgent(BaseAgent):
    type_id = "mcts"
    display_name = "MCTS Checkpoint"
    category = "ai"

    def __init__(self, policy=None, seed=None, **params):
        from agent_system.evaluation.arena.agents.mcts_scorer import MCTSScorer
        self.scorer = MCTSScorer(**params)
        self.inference = self.scorer.inference
        self.policy = policy
        self.rng = random.Random(seed)

    def make_action(self, game_state, legal_actions):
        scores = self.scorer.score(game_state)
        if self.policy is not None:
            return self.policy.select(scores, self.rng)
        # Scores are ranked: search order (visits, then prior, then id); max keeps the first.
        return max(scores, key=lambda item: item[1])[0]
