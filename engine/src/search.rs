//! Tree search for AlphaZero-style agents: PUCT and Gumbel AlphaZero, without a neural network.
//!
//! The search owns the trees, the engine calls and the network inputs; the caller owns the network.
//! A batch of independent roots advances one simulation per root at a time. Whenever leaves need a
//! network evaluation, `request` returns them (encoded network inputs) and `respond` takes the
//! priors and values back. This mirrors `agent_system/runtime/search/puct.py` and `gumbel.py`
//! operation by operation, so PUCT trees match the Python search bit for bit; Gumbel trees match up
//! to the last bit of `exp`/`log` (numpy and the system math library may round differently).
//!
//! Conventions shared with the Python search:
//! * Edge Q is from the parent player's perspective; backups flip the sign across each player change.
//! * A leaf is adjudicated, without the network, when it is terminal (the player to move has lost, value
//!   from the winner rule), repeats a state on the current search path (value 0), or reaches `max_depth`
//!   edges (value 0).
//! * A node's actions are the engine's legal actions sorted by action id (`dqn_action_v1`).

use crate::calculation;
use crate::model::*;
use crate::rule::RuleEngine;

pub const ACTION_COUNT: usize = 209;
pub const BOARD: usize = 9;
pub const SQUARES: usize = BOARD * BOARD;
/// `dqn_obs_cnn_v1` planes: [7][x][y].
pub const OBS_V1_LEN: usize = 7 * SQUARES;
/// The four `dqn_obs_cnn_v2` distance planes: [4][x][y].
pub const DISTANCE_LEN: usize = 4 * SQUARES;
pub const PATH_FEATURES: usize = 6;
const LOW_LOGIT: f64 = -1e9;
const NO_CHILD: u32 = u32::MAX;

// ---------------------------------------------------------------------------
// Encodings (identical to agent_system/training/dqn/{action_space,observation_cnn}.py)
// ---------------------------------------------------------------------------

/// `dqn_action_v1` id: pawn x*9+y, horizontal wall 81+x*8+y, vertical wall 145+x*8+y.
pub fn action_id(action: &Action) -> usize {
    let (x, y) = (action.target.x, action.target.y);
    match action.target.kind {
        CoordinateKind::Square => x * BOARD + y,
        CoordinateKind::Horizontal => 81 + x * 8 + y,
        CoordinateKind::Vertical => 145 + x * 8 + y,
    }
}

/// `dqn_obs_cnn_v1` (`encode_observation_cnn`), planes indexed [plane][x][y].
pub fn encode_observation_v1(state: &RawState, out: &mut [f32]) {
    assert_eq!(out.len(), OBS_V1_LEN);
    out.fill(0.0);
    let me = state.current_player;
    let them = me.opponent();
    let (cx, cy) = state.pawn_pos(me);
    out[cx * BOARD + cy] = 1.0;
    let (ox, oy) = state.pawn_pos(them);
    out[SQUARES + ox * BOARD + oy] = 1.0;
    for bit in 0..64 {
        let (wx, wy) = (bit / 8, bit % 8);
        if (state.horizontal_heads >> bit) & 1 == 1 {
            out[2 * SQUARES + wx * BOARD + wy] = 1.0;
        }
        if (state.vertical_heads >> bit) & 1 == 1 {
            out[3 * SQUARES + wx * BOARD + wy] = 1.0;
        }
    }
    let own = (state.walls_remaining(me) as f64 / 10.0) as f32;
    let other = (state.walls_remaining(them) as f64 / 10.0) as f32;
    out[4 * SQUARES..5 * SQUARES].fill(own);
    out[5 * SQUARES..6 * SQUARES].fill(other);
    let goal_y = if me == Player::P1 { 8 } else { 0 };
    for x in 0..BOARD {
        out[6 * SQUARES + x * BOARD + goal_y] = 1.0;
    }
}

/// The `dqn_obs_cnn_v2` distance planes (`distance_planes`), indexed [plane][x][y]: goal distance / 16 for
/// the player to move and the opponent (-1 where the goal row is unreachable), then their shortest-path
/// squares (pawn distance + goal distance == shortest path length).
pub fn encode_distance_planes(state: &RawState, engine: &RuleEngine, out: &mut [f32]) {
    assert_eq!(out.len(), DISTANCE_LEN);
    let me = state.current_player;
    for (k, player) in [me, me.opponent()].into_iter().enumerate() {
        let goal = calculation::goal_distance_map(state, player, &engine.topology);
        let pawn = calculation::pawn_distance_map(state, player, &engine.topology);
        let (px, py) = state.pawn_pos(player);
        let best = goal[py * BOARD + px];
        for x in 0..BOARD {
            for y in 0..BOARD {
                let g = goal[y * BOARD + x];
                out[k * SQUARES + x * BOARD + y] = match g {
                    None => -1.0,
                    Some(d) => (d as f64 / 16.0) as f32,
                };
                let on_path = matches!((pawn[y * BOARD + x], g, best), (Some(a), Some(b), Some(c)) if a + b == c);
                out[(2 + k) * SQUARES + x * BOARD + y] = if on_path { 1.0 } else { 0.0 };
            }
        }
    }
}

/// Shortest-path inputs from the player to move: (own distance, opponent distance, own walls, opponent walls).
pub fn path_raw(state: &RawState, engine: &RuleEngine) -> Result<[i64; 4], String> {
    let me = state.current_player;
    let them = me.opponent();
    let own = calculation::shortest_path_len(state, me, &engine.topology);
    let other = calculation::shortest_path_len(state, them, &engine.topology);
    match (own, other) {
        (Some(a), Some(b)) => Ok([a as i64, b as i64, state.walls_remaining(me) as i64, state.walls_remaining(them) as i64]),
        _ => Err("Path features need a path to goal for both players".into()),
    }
}

/// `path_features`: [own, opponent, opponent - own] / 8 and [own walls, opponent walls, own - opponent] / 10.
pub fn path_features(raw: &[i64; 4]) -> [f32; PATH_FEATURES] {
    let [own, other, wo, wt] = *raw;
    [
        (own as f64 / 8.0) as f32,
        (other as f64 / 8.0) as f32,
        ((other - own) as f64 / 8.0) as f32,
        (wo as f64 / 10.0) as f32,
        (wt as f64 / 10.0) as f32,
        ((wo - wt) as f64 / 10.0) as f32,
    ]
}

// ---------------------------------------------------------------------------
// numpy-compatible reductions
// ---------------------------------------------------------------------------

/// numpy's pairwise summation for contiguous float64 (`np.sum`): 8 accumulators per block of at most
/// 128 values, halving larger arrays at a multiple of 8.
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// `np.argmax`: the first maximal index.
fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..values.len() {
        if values[i] > values[best] {
            best = i;
        }
    }
    best
}

fn max_of(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

fn min_of(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::INFINITY, f64::min)
}

// ---------------------------------------------------------------------------
// Tree
// ---------------------------------------------------------------------------

/// Everything the v1 planes encode: two states with equal keys have identical observations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StateKey {
    pawns: [(usize, usize); 2],
    horizontal_heads: u128,
    vertical_heads: u128,
    walls: [u8; 2],
    player: Player,
}

impl StateKey {
    fn of(s: &RawState) -> Self {
        StateKey { pawns: s.pawn_positions, horizontal_heads: s.horizontal_heads, vertical_heads: s.vertical_heads,
                   walls: s.remaining_walls, player: s.current_player }
    }
}

#[derive(Debug, Clone)]
pub struct Node {
    pub state: RawState,
    pub player: Player,
    pub terminal: bool,
    pub terminal_value: f64,
    key: StateKey,
    /// Legal action ids, ascending; `actions[i]` has id `ids[i]`.
    pub ids: Vec<u16>,
    actions: Vec<Action>,
    pub expanded: bool,
    /// Normalised prior over `ids` (empty until expanded).
    pub prior: Vec<f64>,
    pub visits: Vec<i64>,
    pub value_sum: Vec<f64>,
    children: Vec<u32>,
    /// Network value once expanded; the terminal value for terminal nodes.
    pub value: f64,
}

impl Node {
    fn new(state: RawState, engine: &RuleEngine) -> Self {
        let player = state.current_player;
        let winner = engine.winner(&state);
        let terminal = winner.is_some();
        let terminal_value = if winner == Some(player) { 1.0 } else { -1.0 };
        let (ids, actions) = if terminal {
            (Vec::new(), Vec::new())
        } else {
            let mut pairs: Vec<(u16, Action)> =
                engine.legal_actions(&state).into_iter().map(|a| (action_id(&a) as u16, a)).collect();
            pairs.sort_by_key(|p| p.0);
            pairs.into_iter().unzip()
        };
        let n = ids.len();
        Node { key: StateKey::of(&state), state, player, terminal, terminal_value: if terminal { terminal_value } else { 0.0 },
               ids, actions, expanded: false, prior: Vec::new(), visits: vec![0; n], value_sum: vec![0.0; n],
               children: vec![NO_CHILD; n], value: if terminal { terminal_value } else { f64::NAN } }
    }

    pub fn total_visits(&self) -> i64 {
        self.visits.iter().sum()
    }

    pub fn q(&self, i: usize) -> f64 {
        if self.visits[i] > 0 { self.value_sum[i] / self.visits[i] as f64 } else { 0.0 }
    }

    /// `Node.expand`: the policy restricted to legal ids, renormalised.
    fn expand(&mut self, probabilities: &[f64], value: f64) -> Result<(), String> {
        if probabilities.len() != ACTION_COUNT || probabilities.iter().any(|p| !p.is_finite() || *p < 0.0) {
            return Err("Invalid policy probabilities".into());
        }
        if !value.is_finite() || value.abs() > 1.000001 {
            return Err("Leaf outcome must be finite and in [-1,1]".into());
        }
        let prior: Vec<f64> = self.ids.iter().map(|&i| probabilities[i as usize]).collect();
        let total = pairwise_sum(&prior);
        if !(total > 0.0) {
            return Err("Policy has no mass on legal actions".into());
        }
        self.prior = prior.iter().map(|p| p / total).collect();
        self.value = value;
        self.expanded = true;
        Ok(())
    }

    fn mixed_value(&self) -> f64 {
        let total = self.total_visits();
        if total == 0 {
            return self.value;
        }
        let (mut weighted, mut mass) = (Vec::new(), Vec::new());
        for i in 0..self.ids.len() {
            if self.visits[i] > 0 {
                let p = self.prior[i].max(f64::MIN_POSITIVE);
                weighted.push(p * self.q(i));
                mass.push(p);
            }
        }
        let w = pairwise_sum(&weighted) / pairwise_sum(&mass);
        (self.value + total as f64 * w) / (total + 1) as f64
    }

    /// sigma(completed Q) over the legal actions, from this node's player's perspective.
    fn completed_q(&self, c: &GumbelParams) -> Vec<f64> {
        let mixed = self.mixed_value();
        let mut q: Vec<f64> = (0..self.ids.len()).map(|i| if self.visits[i] > 0 { self.q(i) } else { mixed }).collect();
        let (low, high) = (min_of(&q), max_of(&q));
        let span = if 1e-8 > high - low { 1e-8 } else { high - low };
        let max_visits = self.visits.iter().copied().max().unwrap_or(0);
        let scale = (c.c_visit + max_visits as f64) * c.c_scale;
        for v in q.iter_mut() {
            *v = scale * ((*v - low) / span);
        }
        q
    }

    fn logits(&self) -> Vec<f64> {
        self.prior.iter().map(|p| p.max(f64::MIN_POSITIVE).ln()).collect()
    }

    /// pi' = softmax(logits + sigma(completed Q)).
    pub fn improved_policy(&self, c: &GumbelParams) -> Vec<f64> {
        let cq = self.completed_q(c);
        let z: Vec<f64> = self.logits().iter().zip(&cq).map(|(l, q)| l + q).collect();
        let top = max_of(&z);
        let e: Vec<f64> = z.iter().map(|v| (v - top).exp()).collect();
        let total = pairwise_sum(&e);
        e.iter().map(|v| v / total).collect()
    }

    fn puct_index(&self, c_puct: f64) -> usize {
        let root = ((1 + self.total_visits()) as f64).sqrt();
        let scores: Vec<f64> = (0..self.ids.len())
            .map(|i| self.q(i) + c_puct * self.prior[i] * root / (1 + self.visits[i]) as f64)
            .collect();
        argmax(&scores)
    }

    fn interior_index(&self, c: &GumbelParams) -> usize {
        let policy = self.improved_policy(c);
        let denom = (1 + self.total_visits()) as f64;
        let scores: Vec<f64> = policy.iter().zip(&self.visits).map(|(p, &n)| p - n as f64 / denom).collect();
        argmax(&scores)
    }

    /// g + logits - max logits + sigma(completed Q) for actions holding exactly `considered_visit` visits.
    fn root_scores(&self, gumbel: &[f64], c: &GumbelParams, considered_visit: i64) -> Vec<f64> {
        let logits = self.logits();
        let top = max_of(&logits);
        let cq = self.completed_q(c);
        (0..self.ids.len())
            .map(|i| {
                if self.visits[i] == considered_visit {
                    let s = gumbel[i] + logits[i] - top + cq[i];
                    if s.is_nan() { s } else { s.max(LOW_LOGIT) }
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GumbelParams {
    pub max_considered: usize,
    pub c_visit: f64,
    pub c_scale: f64,
}

#[derive(Debug, Clone, Copy)]
pub enum Algorithm {
    Puct { c_puct: f64 },
    Gumbel(GumbelParams),
}

#[derive(Debug, Clone, Copy)]
pub struct SearchParams {
    pub algorithm: Algorithm,
    pub simulations: usize,
    pub max_depth: usize,
}

/// Sequential Halving schedule (`considered_visits`, mctx `get_sequence_of_considered_visits`).
pub fn considered_visits(max_considered: usize, simulations: usize) -> Vec<i64> {
    if max_considered <= 1 {
        return (0..simulations as i64).collect();
    }
    let mut log2max = 0usize;
    while (1usize << log2max) < max_considered {
        log2max += 1;
    }
    let (mut sequence, mut visits, mut considered) = (Vec::new(), vec![0i64; max_considered], max_considered);
    while sequence.len() < simulations {
        let extra = std::cmp::max(1, (simulations as f64 / (log2max * considered) as f64) as usize);
        for _ in 0..extra {
            sequence.extend_from_slice(&visits[..considered]);
            for v in visits[..considered].iter_mut() {
                *v += 1;
            }
        }
        considered = std::cmp::max(2, considered / 2);
    }
    sequence.truncate(simulations);
    sequence
}

/// Leaf-adjudication and depth counters, as in the Python search's per-root `stats`.
#[derive(Debug, Clone, Default)]
pub struct Counts {
    pub simulations: u64,
    pub model_evaluations: u64,
    pub terminal_leaves: u64,
    pub repetition_leaves: u64,
    pub depth_limit_leaves: u64,
    pub depth_sum: u64,
    pub max_depth: u64,
}

pub struct Tree {
    pub nodes: Vec<Node>,
    pub counts: Counts,
    pub gumbel: Vec<f64>,
    schedule: Vec<i64>,
}

impl Tree {
    pub fn root(&self) -> &Node {
        &self.nodes[0]
    }

    fn backup(&mut self, path: &[(u32, usize)], leaf_player: Player, value: f64) {
        let (mut player, mut value) = (leaf_player, value);
        for &(id, index) in path.iter().rev() {
            let node = &mut self.nodes[id as usize];
            if node.player != player {
                value = -value;
            }
            node.visits[index] += 1;
            node.value_sum[index] += value;
            player = node.player;
        }
    }
}

struct Pending {
    tree: usize,
    node: u32,
    path: Vec<(u32, usize)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Roots,
    Simulation(usize),
    Done,
}

/// Network inputs for the leaves of one `request`, row-major and concatenated over leaves.
pub struct LeafBatch {
    pub count: usize,
    pub observation: Vec<f32>,
    pub legal: Vec<u8>,
    pub distance: Option<Vec<f32>>,
    pub path_raw: Option<Vec<[i64; 4]>>,
}

pub struct SearchBatch {
    pub params: SearchParams,
    pub engine: RuleEngine,
    pub trees: Vec<Tree>,
    pending: Vec<Pending>,
    phase: Phase,
    distance: bool,
    path: bool,
    root_noise: Vec<Option<(f64, Vec<f64>)>>,
}

impl SearchBatch {
    /// `distance` adds the v2 distance planes and `path` the shortest-path inputs to every leaf request.
    pub fn new(states: Vec<RawState>, params: SearchParams, engine: RuleEngine, distance: bool, path: bool) -> Result<Self, String> {
        if params.simulations < 1 || params.max_depth < 1 {
            return Err("Positive search budget and depth required".into());
        }
        if engine.topology.n() != BOARD {
            return Err("Search encodings assume the standard 9x9 board".into());
        }
        if let Algorithm::Gumbel(g) = params.algorithm {
            if g.max_considered < 1 {
                return Err("Positive number of considered actions required".into());
            }
        }
        let trees: Vec<Tree> = states
            .into_iter()
            .map(|s| Tree { nodes: vec![Node::new(s, &engine)], counts: Counts::default(), gumbel: Vec::new(), schedule: Vec::new() })
            .collect();
        let n = trees.len();
        Ok(SearchBatch { params, engine, trees, pending: Vec::new(), phase: Phase::Roots, distance, path, root_noise: vec![None; n] })
    }

    /// The weight the finished search gives every root action, and the actions ordered as the player prefers them: the first
    /// one is played. PUCT: the share of visits, then prior, then id. Gumbel: the winner of Sequential Halving, then the
    /// improved policy. The same order as `ranked_indices` in puct.py and gumbel.py.
    pub fn decision(&self, tree: usize) -> (Vec<f64>, Vec<usize>) {
        let root = self.trees[tree].root();
        let mut order: Vec<usize> = (0..root.ids.len()).collect();
        if root.terminal || !root.expanded {
            return (Vec::new(), Vec::new());
        }
        let by = |weight: &[f64], a: usize, b: usize| {
            weight[b].total_cmp(&weight[a]).then(root.prior[b].total_cmp(&root.prior[a])).then(root.ids[a].cmp(&root.ids[b]))
        };
        let weight = match self.params.algorithm {
            Algorithm::Puct { .. } => {
                let total = root.total_visits().max(1) as f64;
                let weight: Vec<f64> = root.visits.iter().map(|&n| n as f64 / total).collect();
                order.sort_by(|&a, &b| by(&weight, a, b));
                weight
            }
            Algorithm::Gumbel(c) => {
                let none = vec![0.0; root.ids.len()];
                let gumbel = if self.trees[tree].gumbel.is_empty() { &none } else { &self.trees[tree].gumbel };
                let most = root.visits.iter().copied().max().unwrap_or(0);
                let played = argmax(&root.root_scores(gumbel, &c, most));
                let weight = root.improved_policy(&c);
                order.sort_by(|&a, &b| (b == played).cmp(&(a == played)).then(by(&weight, a, b)));
                weight
            }
        };
        (weight, order)
    }

    pub fn root_action_counts(&self) -> Vec<usize> {
        self.trees.iter().map(|t| t.root().ids.len()).collect()
    }

    /// PUCT root noise: prior = (1 - fraction) * prior + fraction * noise, applied when the root is expanded.
    pub fn set_root_noise(&mut self, tree: usize, fraction: f64, noise: Vec<f64>) -> Result<(), String> {
        self.check_before_start(tree, noise.len())?;
        self.root_noise[tree] = Some((fraction, noise));
        Ok(())
    }

    /// Gumbel noise g(a) for the root's legal actions (already scaled).
    pub fn set_gumbel(&mut self, tree: usize, gumbel: Vec<f64>) -> Result<(), String> {
        self.check_before_start(tree, gumbel.len())?;
        self.trees[tree].gumbel = gumbel;
        Ok(())
    }

    fn check_before_start(&self, tree: usize, len: usize) -> Result<(), String> {
        if self.phase != Phase::Roots || !self.pending.is_empty() {
            return Err("Root noise must be set before the search starts".into());
        }
        let t = self.trees.get(tree).ok_or("Root index out of range")?;
        if len != t.root().ids.len() {
            return Err("Noise length must equal the root's legal action count".into());
        }
        Ok(())
    }

    fn active(&self, tree: usize) -> bool {
        !self.trees[tree].root().terminal
    }

    /// Advance until leaves need the network; `None` once every simulation has run.
    pub fn request(&mut self) -> Result<Option<LeafBatch>, String> {
        if !self.pending.is_empty() {
            return Err("respond() must answer the previous request first".into());
        }
        loop {
            match self.phase {
                Phase::Done => return Ok(None),
                Phase::Roots => {
                    for t in 0..self.trees.len() {
                        if self.active(t) {
                            if let Algorithm::Gumbel(g) = self.params.algorithm {
                                let tree = &mut self.trees[t];
                                if tree.gumbel.is_empty() {
                                    tree.gumbel = vec![0.0; tree.root().ids.len()];
                                }
                                let m = std::cmp::min(g.max_considered, tree.root().ids.len());
                                tree.schedule = considered_visits(m, self.params.simulations);
                            }
                            self.pending.push(Pending { tree: t, node: 0, path: Vec::new() });
                        }
                    }
                    if self.pending.is_empty() {
                        self.phase = Phase::Simulation(0);
                        continue;
                    }
                }
                Phase::Simulation(k) => {
                    if k >= self.params.simulations {
                        self.phase = Phase::Done;
                        continue;
                    }
                    for t in 0..self.trees.len() {
                        if self.active(t) {
                            if let Some(p) = self.simulate(t, k) {
                                self.pending.push(p);
                            }
                        }
                    }
                    if self.pending.is_empty() {
                        self.phase = Phase::Simulation(k + 1);
                        continue;
                    }
                }
            }
            return self.encode_pending().map(Some);
        }
    }

    fn encode_pending(&self) -> Result<LeafBatch, String> {
        let count = self.pending.len();
        let mut observation = vec![0f32; count * OBS_V1_LEN];
        let mut legal = vec![0u8; count * ACTION_COUNT];
        let mut distance = if self.distance { Some(vec![0f32; count * DISTANCE_LEN]) } else { None };
        let mut raws = if self.path { Some(Vec::with_capacity(count)) } else { None };
        for (r, p) in self.pending.iter().enumerate() {
            let node = &self.trees[p.tree].nodes[p.node as usize];
            encode_observation_v1(&node.state, &mut observation[r * OBS_V1_LEN..(r + 1) * OBS_V1_LEN]);
            for &id in &node.ids {
                legal[r * ACTION_COUNT + id as usize] = 1;
            }
            if let Some(d) = distance.as_mut() {
                encode_distance_planes(&node.state, &self.engine, &mut d[r * DISTANCE_LEN..(r + 1) * DISTANCE_LEN]);
            }
            if let Some(v) = raws.as_mut() {
                v.push(path_raw(&node.state, &self.engine)?);
            }
        }
        Ok(LeafBatch { count, observation, legal, distance, path_raw: raws })
    }

    /// Network outputs for the last request: `probabilities` is [count][209], `values` [count].
    pub fn respond(&mut self, probabilities: &[f64], values: &[f64]) -> Result<(), String> {
        let count = self.pending.len();
        if count == 0 {
            return Err("No pending request".into());
        }
        if probabilities.len() != count * ACTION_COUNT || values.len() != count {
            return Err("Evaluator batch size mismatch".into());
        }
        let pending = std::mem::take(&mut self.pending);
        for (r, p) in pending.into_iter().enumerate() {
            let value = values[r];
            let tree = &mut self.trees[p.tree];
            let node = &mut tree.nodes[p.node as usize];
            node.expand(&probabilities[r * ACTION_COUNT..(r + 1) * ACTION_COUNT], value)?;
            tree.counts.model_evaluations += 1;
            if p.path.is_empty() {
                if let Some((fraction, noise)) = &self.root_noise[p.tree] {
                    let f = *fraction;
                    for (prior, n) in node.prior.iter_mut().zip(noise) {
                        *prior = (1.0 - f) * *prior + f * n;
                    }
                }
            } else {
                let player = node.player;
                tree.backup(&p.path, player, value);
            }
        }
        self.phase = match self.phase {
            Phase::Roots => Phase::Simulation(0),
            Phase::Simulation(k) => Phase::Simulation(k + 1),
            Phase::Done => Phase::Done,
        };
        Ok(())
    }

    /// One simulation from root `t`: descend, adjudicate or stop at an unexpanded leaf.
    fn simulate(&mut self, t: usize, k: usize) -> Option<Pending> {
        let params = self.params;
        let engine = &self.engine;
        let tree = &mut self.trees[t];
        let mut node_id: u32 = 0;
        let mut path: Vec<(u32, usize)> = Vec::new();
        let mut seen = vec![tree.nodes[0].key];
        let mut result = None;
        loop {
            let node = &tree.nodes[node_id as usize];
            let index = match params.algorithm {
                Algorithm::Puct { c_puct } => node.puct_index(c_puct),
                Algorithm::Gumbel(g) => {
                    if node_id == 0 {
                        argmax(&node.root_scores(&tree.gumbel, &g, tree.schedule[k]))
                    } else {
                        node.interior_index(&g)
                    }
                }
            };
            path.push((node_id, index));
            let mut child = node.children[index];
            if child == NO_CHILD {
                let next = engine.apply_action(&node.state, &node.actions[index]).expect("legal action must apply");
                child = tree.nodes.len() as u32;
                tree.nodes.push(Node::new(next, engine));
                tree.nodes[node_id as usize].children[index] = child;
            }
            node_id = child;
            let leaf = &tree.nodes[node_id as usize];
            let (leaf_player, leaf_terminal, leaf_value, leaf_key) = (leaf.player, leaf.terminal, leaf.terminal_value, leaf.key);
            let adjudicated = if leaf_terminal {
                tree.counts.terminal_leaves += 1;
                true
            } else if seen.contains(&leaf_key) {
                tree.counts.repetition_leaves += 1;
                true
            } else if path.len() >= params.max_depth {
                tree.counts.depth_limit_leaves += 1;
                true
            } else {
                false
            };
            if adjudicated {
                tree.backup(&path, leaf_player, if leaf_terminal { leaf_value } else { 0.0 });
                break;
            }
            seen.push(leaf_key);
            if !tree.nodes[node_id as usize].expanded {
                result = Some((node_id, path.clone()));
                break;
            }
        }
        let c = &mut tree.counts;
        c.simulations += 1;
        c.depth_sum += path.len() as u64;
        c.max_depth = c.max_depth.max(path.len() as u64);
        result.map(|(node, path)| Pending { tree: t, node, path })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform(batch: &LeafBatch) -> (Vec<f64>, Vec<f64>) {
        let mut probs = vec![0f64; batch.count * ACTION_COUNT];
        for r in 0..batch.count {
            let legal = &batch.legal[r * ACTION_COUNT..(r + 1) * ACTION_COUNT];
            let n = legal.iter().filter(|&&l| l == 1).count() as f64;
            for (i, &l) in legal.iter().enumerate() {
                if l == 1 {
                    probs[r * ACTION_COUNT + i] = 1.0 / n;
                }
            }
        }
        (probs, vec![0.0; batch.count])
    }

    fn run(params: SearchParams, states: Vec<RawState>) -> SearchBatch {
        let mut batch = SearchBatch::new(states, params, RuleEngine::standard(), true, true).unwrap();
        while let Some(leaves) = batch.request().unwrap() {
            let (p, v) = uniform(&leaves);
            batch.respond(&p, &v).unwrap();
        }
        batch
    }

    #[test]
    fn schedule_matches_mctx() {
        // Same values as Python considered_visits(1, 4) and considered_visits(4, 10).
        assert_eq!(considered_visits(1, 4), vec![0, 1, 2, 3]);
        assert_eq!(considered_visits(4, 10), vec![0, 0, 0, 0, 1, 1, 2, 2, 3, 3]);
    }

    #[test]
    fn puct_visits_sum_to_simulations() {
        let engine = RuleEngine::standard();
        let params = SearchParams { algorithm: Algorithm::Puct { c_puct: 1.5 }, simulations: 40, max_depth: 128 };
        let batch = run(params, vec![engine.initial_state(), engine.initial_state()]);
        for t in &batch.trees {
            assert_eq!(t.root().total_visits(), 40);
            assert_eq!(t.counts.simulations, 40);
        }
        assert_eq!(batch.trees[0].root().visits, batch.trees[1].root().visits);
    }

    #[test]
    fn gumbel_considers_at_most_m_actions() {
        let engine = RuleEngine::standard();
        let g = GumbelParams { max_considered: 4, c_visit: 50.0, c_scale: 0.1 };
        let params = SearchParams { algorithm: Algorithm::Gumbel(g), simulations: 32, max_depth: 128 };
        let batch = run(params, vec![engine.initial_state()]);
        let root = batch.trees[0].root();
        assert_eq!(root.total_visits(), 32);
        assert!(root.visits.iter().filter(|&&v| v > 0).count() <= 4);
    }

    #[test]
    fn pairwise_sum_is_exact_for_small_integers() {
        let a: Vec<f64> = (0..300).map(|i| i as f64).collect();
        assert_eq!(pairwise_sum(&a), 44850.0);
    }

    #[test]
    fn terminal_root_needs_no_network() {
        let engine = RuleEngine::standard();
        let mut s = engine.initial_state();
        s.pawn_positions[0].1 = 8;
        let params = SearchParams { algorithm: Algorithm::Puct { c_puct: 1.5 }, simulations: 5, max_depth: 128 };
        let mut batch = SearchBatch::new(vec![s], params, engine, false, false).unwrap();
        assert!(batch.request().unwrap().is_none());
    }
}
