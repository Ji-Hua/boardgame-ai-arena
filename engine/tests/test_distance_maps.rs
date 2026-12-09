/// Distance maps against the engine's own shortest paths over many random legal games.
///
/// Invariants checked at every position, for both players:
/// - goal map at the pawn equals `shortest_path_len`; goal row squares are 0;
/// - every reachable non-goal square has an open neighbour exactly one step closer, and open
///   neighbours never differ by more than one (a BFS distance field);
/// - pawn map is 0 at the pawn, and the minimum over the goal row equals `shortest_path_len`;
/// - the two maps agree on reachability (one connected component holds the pawn).

use quoridor_engine::calculation::{goal_distance_map, is_movement_blocked, pawn_distance_map, shortest_path_len};
use quoridor_engine::model::*;
use quoridor_engine::rule::RuleEngine;
use quoridor_engine::topology::Topology;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const STEPS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

fn check(state: &RawState, topo: &Topology) {
    let n = topo.n();
    for player in [Player::P1, Player::P2] {
        let goal = goal_distance_map(state, player, topo);
        let pawn = pawn_distance_map(state, player, topo);
        let (px, py) = state.pawn_pos(player);
        let best = shortest_path_len(state, player, topo);
        assert_eq!(goal[py * n + px], best);
        assert_eq!(pawn[py * n + px], Some(0));
        let gy = topo.goal_y(player);
        assert_eq!((0..n).filter_map(|x| pawn[gy * n + x]).min(), best);
        for y in 0..n {
            for x in 0..n {
                let d = goal[y * n + x];
                if y == gy {
                    assert_eq!(d, Some(0));
                }
                let mut closer = false;
                for &(dx, dy) in &STEPS {
                    if is_movement_blocked(state, x, y, dx, dy, topo) {
                        continue;
                    }
                    let other = goal[(y as i32 + dy) as usize * n + (x as i32 + dx) as usize];
                    assert_eq!(d.is_some(), other.is_some(), "open neighbours share reachability");
                    if let (Some(a), Some(b)) = (d, other) {
                        assert!(a.abs_diff(b) <= 1);
                        closer |= b + 1 == a;
                    }
                }
                if let Some(a) = d {
                    assert!(a == 0 || closer, "square ({x}, {y}) at {a} has no neighbour one step closer");
                }
                if pawn[y * n + x].is_some() {
                    assert!(d.is_some(), "the pawn's component reaches the goal row");
                }
            }
        }
    }
}

#[test]
fn distance_maps_agree_with_shortest_paths_in_random_games() {
    let engine = RuleEngine::standard();
    let topo = Topology::standard();
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut positions = 0;
    let mut walled = 0;
    for _ in 0..200 {
        let mut state = engine.initial_state();
        for _ in 0..120 {
            if engine.is_game_over(&state) {
                break;
            }
            check(&state, &topo);
            positions += 1;
            let actions = engine.legal_actions(&state);
            let walls: Vec<&Action> = actions.iter().filter(|a| a.kind != ActionKind::MovePawn).collect();
            let pawns: Vec<&Action> = actions.iter().filter(|a| a.kind == ActionKind::MovePawn).collect();
            let action = if !walls.is_empty() && (pawns.is_empty() || rng.below(10) < 5) {
                walls[rng.below(walls.len())]
            } else {
                pawns[rng.below(pawns.len())]
            };
            state = engine.apply_action(&state, action).expect("legal action");
            walled = walled.max(20 - state.remaining_walls[0] as usize - state.remaining_walls[1] as usize);
        }
    }
    assert!(positions > 5000, "{positions} positions");
    assert!(walled >= 15, "games must reach heavily walled boards, got {walled}");
}
