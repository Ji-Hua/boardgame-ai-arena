//! Minimax with a fixed depth: the value of every legal move, judged by shortest paths.
//!
//! The same player as `agent_system/runtime/service/agents/minimax_agent.py`: a leaf is worth the opponent's shortest
//! path minus one's own, a finished game plus or minus infinity, always seen from the player to move at the root. Every
//! move gets its exact value (a full window), so the first move with the highest value, in the engine's order, is the one
//! the agent plays.

use crate::calculation;
use crate::model::{Player, RawState};
use crate::rule::RuleEngine;
use crate::search::action_id;

fn leaf(state: &RawState, root: Player, engine: &RuleEngine) -> f64 {
    if let Some(winner) = engine.winner(state) {
        return if winner == root { f64::INFINITY } else { f64::NEG_INFINITY };
    }
    let steps = |p: Player| calculation::shortest_path_len(state, p, &engine.topology).map_or(999_999.0, f64::from);
    steps(root.opponent()) - steps(root)
}

fn value(state: &RawState, depth: u32, mut alpha: f64, mut beta: f64, root: Player, engine: &RuleEngine) -> f64 {
    if depth == 0 || engine.is_game_over(state) {
        return leaf(state, root, engine);
    }
    let maximizing = state.current_player == root;
    let mut best = if maximizing { f64::NEG_INFINITY } else { f64::INFINITY };
    for action in engine.legal_actions(state) {
        let Ok(next) = engine.apply_action(state, &action) else { continue };
        let v = value(&next, depth - 1, alpha, beta, root, engine);
        if maximizing {
            best = best.max(v);
            alpha = alpha.max(best);
        } else {
            best = best.min(v);
            beta = beta.min(best);
        }
        if alpha >= beta {
            break;
        }
    }
    best
}

/// Every legal move (`dqn_action_v1` number) with its value for the player to move, in the engine's order.
pub fn move_values(state: &RawState, depth: u32, engine: &RuleEngine) -> Vec<(usize, f64)> {
    if depth == 0 || engine.is_game_over(state) {
        return Vec::new();
    }
    engine
        .legal_actions(state)
        .iter()
        .filter_map(|a| engine.apply_action(state, a).ok().map(|next| (action_id(a), next)))
        .map(|(id, next)| (id, value(&next, depth - 1, f64::NEG_INFINITY, f64::INFINITY, state.current_player, engine)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Action;

    #[test]
    fn a_move_is_worth_the_difference_of_the_paths() {
        let engine = RuleEngine::standard();
        let values = move_values(&engine.initial_state(), 1, &engine);
        assert_eq!(values.len(), 3 + 128);
        let of = |id: usize| values.iter().find(|(i, _)| *i == id).unwrap().1;
        assert_eq!(of(4 * 9 + 1), 1.0); // one step forward
        assert_eq!(of(3 * 9), 0.0); // one step aside
        assert_eq!(of(81 + 4 * 8 + 7), 0.0); // both walk on the same file: this wall costs each of them a step
    }

    #[test]
    fn a_win_and_a_loss_are_seen() {
        let engine = RuleEngine::standard();
        let mut state = engine.initial_state();
        // Both walk towards each other's side on different files; the first player is one step ahead.
        for (p1, p2) in [((3, 0), (5, 8)), ((3, 1), (5, 7)), ((3, 2), (5, 6)), ((3, 3), (5, 5)), ((3, 4), (5, 4)), ((3, 5), (5, 3)), ((3, 6), (5, 2)), ((3, 7), (5, 1))] {
            state = engine.apply_action(&state, &Action::move_pawn(Player::P1, p1.0, p1.1)).unwrap();
            state = engine.apply_action(&state, &Action::move_pawn(Player::P2, p2.0, p2.1)).unwrap();
        }
        let values = move_values(&state, 2, &engine);
        assert_eq!(values.iter().find(|(i, _)| *i == 3 * 9 + 8).unwrap().1, f64::INFINITY);
        assert_eq!(values.iter().find(|(i, _)| *i == 2 * 9 + 7).unwrap().1, f64::NEG_INFINITY); // then the opponent arrives
    }
}
