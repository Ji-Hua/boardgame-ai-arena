/// PyO3 bindings for the Quoridor engine.
///
/// Exposes the Rule Engine, state, action, and player types to Python.
/// This module wraps the existing Rust API without modifying it.

use pyo3::prelude::*;
use pyo3::exceptions::PyValueError;
use pyo3::types::{PyBytes, PyDict};

use crate::model::{
    Action as RustAction, ActionKind, CoordinateKind,
    Orientation as RustOrientation, Player as RustPlayer, RawState as RustRawState,
};
use crate::rule::RuleEngine as RustRuleEngine;
use crate::topology::Topology as RustTopology;
use crate::calculation;
use crate::minimax;
use crate::search;
use crate::error::RuleError as RustRuleError;

// ---------------------------------------------------------------------------
// Player
// ---------------------------------------------------------------------------

#[pyclass(eq, frozen, name = "Player")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyPlayer {
    inner: RustPlayer,
}

#[pymethods]
impl PyPlayer {
    #[classattr]
    const P1: PyPlayer = PyPlayer { inner: RustPlayer::P1 };

    #[classattr]
    const P2: PyPlayer = PyPlayer { inner: RustPlayer::P2 };

    fn __repr__(&self) -> String {
        match self.inner {
            RustPlayer::P1 => "Player.P1".to_string(),
            RustPlayer::P2 => "Player.P2".to_string(),
        }
    }

    fn __str__(&self) -> String {
        match self.inner {
            RustPlayer::P1 => "P1".to_string(),
            RustPlayer::P2 => "P2".to_string(),
        }
    }

    fn opponent(&self) -> PyPlayer {
        PyPlayer { inner: self.inner.opponent() }
    }
}

// ---------------------------------------------------------------------------
// Orientation
// ---------------------------------------------------------------------------

#[pyclass(eq, frozen, name = "Orientation")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyOrientation {
    inner: RustOrientation,
}

#[pymethods]
#[allow(non_upper_case_globals)]
impl PyOrientation {
    #[classattr]
    const Horizontal: PyOrientation = PyOrientation { inner: RustOrientation::Horizontal };

    #[classattr]
    const Vertical: PyOrientation = PyOrientation { inner: RustOrientation::Vertical };

    fn __repr__(&self) -> String {
        match self.inner {
            RustOrientation::Horizontal => "Orientation.Horizontal".to_string(),
            RustOrientation::Vertical => "Orientation.Vertical".to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// Action
// ---------------------------------------------------------------------------

#[pyclass(frozen, name = "Action")]
#[derive(Clone)]
pub struct PyAction {
    inner: RustAction,
}

#[pymethods]
impl PyAction {
    #[staticmethod]
    fn move_pawn(player: PyPlayer, x: usize, y: usize) -> Self {
        PyAction { inner: RustAction::move_pawn(player.inner, x, y) }
    }

    #[staticmethod]
    fn place_wall(player: PyPlayer, x: usize, y: usize, orientation: PyOrientation) -> Self {
        PyAction { inner: RustAction::place_wall(player.inner, x, y, orientation.inner) }
    }

    #[getter]
    fn player(&self) -> PyPlayer {
        PyPlayer { inner: self.inner.player }
    }

    #[getter]
    fn kind(&self) -> String {
        match self.inner.kind {
            ActionKind::MovePawn => "MovePawn".to_string(),
            ActionKind::PlaceWall => "PlaceWall".to_string(),
        }
    }

    #[getter]
    fn target_x(&self) -> usize {
        self.inner.target.x
    }

    #[getter]
    fn target_y(&self) -> usize {
        self.inner.target.y
    }

    #[getter]
    fn coordinate_kind(&self) -> String {
        match self.inner.target.kind {
            CoordinateKind::Square => "Square".to_string(),
            CoordinateKind::Horizontal => "Horizontal".to_string(),
            CoordinateKind::Vertical => "Vertical".to_string(),
        }
    }

    fn __repr__(&self) -> String {
        let kind = match self.inner.kind {
            ActionKind::MovePawn => "MovePawn",
            ActionKind::PlaceWall => "PlaceWall",
        };
        let coord_kind = match self.inner.target.kind {
            CoordinateKind::Square => "Square",
            CoordinateKind::Horizontal => "Horizontal",
            CoordinateKind::Vertical => "Vertical",
        };
        format!(
            "Action({}, {}, ({}, {}, {}))",
            self.inner.player.index() + 1,
            kind,
            self.inner.target.x,
            self.inner.target.y,
            coord_kind,
        )
    }
}

// ---------------------------------------------------------------------------
// RawState
// ---------------------------------------------------------------------------

#[pyclass(frozen, name = "RawState")]
#[derive(Clone)]
pub struct PyRawState {
    inner: RustRawState,
}

#[pymethods]
impl PyRawState {
    #[new]
    #[pyo3(signature = (p1_x, p1_y, p2_x, p2_y, walls_p1, walls_p2, h_edges, v_edges, h_heads, v_heads, current_player))]
    fn new(
        p1_x: usize, p1_y: usize,
        p2_x: usize, p2_y: usize,
        walls_p1: u8, walls_p2: u8,
        h_edges: u128, v_edges: u128,
        h_heads: u128, v_heads: u128,
        current_player: PyPlayer,
    ) -> Self {
        PyRawState {
            inner: RustRawState {
                pawn_positions: [(p1_x, p1_y), (p2_x, p2_y)],
                remaining_walls: [walls_p1, walls_p2],
                horizontal_edges: h_edges,
                vertical_edges: v_edges,
                horizontal_heads: h_heads,
                vertical_heads: v_heads,
                current_player: current_player.inner,
            },
        }
    }

    fn pawn_pos(&self, player: PyPlayer) -> (usize, usize) {
        self.inner.pawn_pos(player.inner)
    }

    fn walls_remaining(&self, player: PyPlayer) -> u8 {
        self.inner.walls_remaining(player.inner)
    }

    #[getter]
    fn current_player(&self) -> PyPlayer {
        PyPlayer { inner: self.inner.current_player }
    }

    #[getter]
    fn horizontal_edges(&self) -> u128 {
        self.inner.horizontal_edges
    }

    #[getter]
    fn vertical_edges(&self) -> u128 {
        self.inner.vertical_edges
    }

    #[getter]
    fn horizontal_heads(&self) -> u128 {
        self.inner.horizontal_heads
    }

    #[getter]
    fn vertical_heads(&self) -> u128 {
        self.inner.vertical_heads
    }

    fn __eq__(&self, other: &PyRawState) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        let (p1x, p1y) = self.inner.pawn_pos(RustPlayer::P1);
        let (p2x, p2y) = self.inner.pawn_pos(RustPlayer::P2);
        format!(
            "RawState(P1=({},{}), P2=({},{}), walls=[{},{}], turn={:?})",
            p1x, p1y, p2x, p2y,
            self.inner.remaining_walls[0],
            self.inner.remaining_walls[1],
            self.inner.current_player,
        )
    }
}

// ---------------------------------------------------------------------------
// Topology
// ---------------------------------------------------------------------------

#[pyclass(frozen, name = "Topology")]
#[derive(Clone)]
pub struct PyTopology {
    inner: RustTopology,
}

#[pymethods]
impl PyTopology {
    fn n(&self) -> usize {
        self.inner.n()
    }

    fn goal_y(&self, player: PyPlayer) -> usize {
        self.inner.goal_y(player.inner)
    }

    fn start_pos(&self, player: PyPlayer) -> (usize, usize) {
        self.inner.start_pos(player.inner)
    }
}

// ---------------------------------------------------------------------------
// RuleEngine
// ---------------------------------------------------------------------------

#[pyclass(frozen, name = "RuleEngine")]
#[derive(Clone)]
pub struct PyRuleEngine {
    inner: RustRuleEngine,
}

#[pymethods]
impl PyRuleEngine {
    #[staticmethod]
    fn standard() -> Self {
        PyRuleEngine { inner: RustRuleEngine::standard() }
    }

    #[getter]
    fn topology(&self) -> PyTopology {
        PyTopology { inner: self.inner.topology.clone() }
    }

    fn initial_state(&self) -> PyRawState {
        PyRawState { inner: self.inner.initial_state() }
    }

    fn apply_action(&self, state: &PyRawState, action: &PyAction) -> PyResult<PyRawState> {
        self.inner
            .apply_action(&state.inner, &action.inner)
            .map(|s| PyRawState { inner: s })
            .map_err(|e| rule_error_to_py(e))
    }

    fn legal_actions(&self, state: &PyRawState) -> Vec<PyAction> {
        self.inner
            .legal_actions(&state.inner)
            .into_iter()
            .map(|a| PyAction { inner: a })
            .collect()
    }

    fn is_game_over(&self, state: &PyRawState) -> bool {
        self.inner.is_game_over(&state.inner)
    }

    fn winner(&self, state: &PyRawState) -> Option<PyPlayer> {
        self.inner.winner(&state.inner).map(|p| PyPlayer { inner: p })
    }

    fn path_exists(&self, state: &PyRawState, player: PyPlayer) -> bool {
        self.inner.path_exists(&state.inner, player.inner)
    }
}

// ---------------------------------------------------------------------------
// Calculation submodule
// ---------------------------------------------------------------------------

#[pyfunction]
fn shortest_path_len(state: &PyRawState, player: PyPlayer, topology: &PyTopology) -> Option<u32> {
    calculation::shortest_path_len(&state.inner, player.inner, &topology.inner)
}

/// Steps from every square to the player's goal row, ignoring pawns; index ``y * n + x``,
/// ``None`` where the goal row is unreachable. Equals ``shortest_path_len`` at the player's pawn.
#[pyfunction]
fn goal_distance_map(state: &PyRawState, player: PyPlayer, topology: &PyTopology) -> Vec<Option<u32>> {
    calculation::goal_distance_map(&state.inner, player.inner, &topology.inner)
}

/// Steps from the player's pawn to every square, ignoring pawns; index ``y * n + x``,
/// ``None`` where unreachable.
#[pyfunction]
fn pawn_distance_map(state: &PyRawState, player: PyPlayer, topology: &PyTopology) -> Vec<Option<u32>> {
    calculation::pawn_distance_map(&state.inner, player.inner, &topology.inner)
}

// ---------------------------------------------------------------------------
// Tree search (PUCT / Gumbel AlphaZero); the caller evaluates leaves with its network
// ---------------------------------------------------------------------------

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f64_bytes(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f64_from_bytes(data: &[u8]) -> PyResult<Vec<f64>> {
    if data.len() % 8 != 0 {
        return Err(PyValueError::new_err("float64 buffer length must be a multiple of 8"));
    }
    Ok(data.chunks_exact(8).map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).collect())
}

fn search_err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

/// Batched PUCT or Gumbel AlphaZero search over independent roots. Python drives it:
/// ``while (leaves := batch.request()) is not None: batch.respond(probabilities, values)``.
/// ``request`` returns a dict of little-endian buffers: ``observation`` float32 [count, 7, 9, 9]
/// (dqn_obs_cnn_v1), ``legal`` uint8 [count, 209], optional ``distance`` float32 [count, 4, 9, 9]
/// (the v2 distance planes) and ``path_raw`` (own distance, opponent distance, own walls, opponent
/// walls) per leaf. ``respond`` takes float64 probabilities [count, 209] and values [count] as bytes
/// (float32 network outputs widen exactly, as in the Python search).
#[pyclass(name = "SearchBatch", unsendable)]
pub struct PySearchBatch {
    inner: search::SearchBatch,
}

#[pymethods]
impl PySearchBatch {
    #[new]
    #[pyo3(signature = (states, algorithm, simulations, max_depth=128, c_puct=1.5, max_considered=16, c_visit=50.0, c_scale=0.1, distance=false, path=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        states: Vec<PyRef<PyRawState>>, algorithm: &str, simulations: usize, max_depth: usize, c_puct: f64,
        max_considered: usize, c_visit: f64, c_scale: f64, distance: bool, path: bool,
    ) -> PyResult<Self> {
        let algorithm = match algorithm {
            "puct" => {
                if !(c_puct.is_finite() && c_puct > 0.0) {
                    return Err(PyValueError::new_err("c_puct must be positive"));
                }
                search::Algorithm::Puct { c_puct }
            }
            "gumbel" => {
                if !(c_visit.is_finite() && c_visit >= 0.0 && c_scale.is_finite() && c_scale > 0.0) {
                    return Err(PyValueError::new_err("c_visit must be non-negative and c_scale positive"));
                }
                search::Algorithm::Gumbel(search::GumbelParams { max_considered, c_visit, c_scale })
            }
            _ => return Err(PyValueError::new_err("algorithm must be 'puct' or 'gumbel'")),
        };
        let params = search::SearchParams { algorithm, simulations, max_depth };
        let states = states.iter().map(|s| s.inner.clone()).collect();
        search::SearchBatch::new(states, params, RustRuleEngine::standard(), distance, path)
            .map(|inner| PySearchBatch { inner })
            .map_err(search_err)
    }

    fn root_action_counts(&self) -> Vec<usize> {
        self.inner.root_action_counts()
    }

    fn set_root_noise(&mut self, root: usize, fraction: f64, noise: Vec<f64>) -> PyResult<()> {
        self.inner.set_root_noise(root, fraction, noise).map_err(search_err)
    }

    fn set_gumbel(&mut self, root: usize, gumbel: Vec<f64>) -> PyResult<()> {
        self.inner.set_gumbel(root, gumbel).map_err(search_err)
    }

    fn request<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let batch = match self.inner.request().map_err(search_err)? {
            Some(batch) => batch,
            None => return Ok(None),
        };
        let d = PyDict::new(py);
        d.set_item("count", batch.count)?;
        d.set_item("observation", PyBytes::new(py, &f32_bytes(&batch.observation)))?;
        d.set_item("legal", PyBytes::new(py, &batch.legal))?;
        if let Some(distance) = batch.distance {
            d.set_item("distance", PyBytes::new(py, &f32_bytes(&distance)))?;
        }
        if let Some(raw) = batch.path_raw {
            d.set_item("path_raw", raw.into_iter().map(|r| (r[0], r[1], r[2], r[3])).collect::<Vec<_>>())?;
        }
        Ok(Some(d))
    }

    fn respond(&mut self, probabilities: &[u8], values: &[u8]) -> PyResult<()> {
        let probabilities = f64_from_bytes(probabilities)?;
        let values = f64_from_bytes(values)?;
        self.inner.respond(&probabilities, &values).map_err(search_err)
    }

    /// Root statistics: ids, prior (float64 bytes, empty if terminal), visits, value_sum (float64 bytes),
    /// value, terminal, gumbel (float64 bytes), weight (float64 bytes) and order of the actions, node_count and the per-root counters.
    fn root<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyDict>> {
        let tree = self.inner.trees.get(index).ok_or_else(|| PyValueError::new_err("Root index out of range"))?;
        let r = tree.root();
        let d = PyDict::new(py);
        d.set_item("ids", r.ids.clone())?;
        d.set_item("prior", PyBytes::new(py, &f64_bytes(&r.prior)))?;
        d.set_item("visits", r.visits.clone())?;
        d.set_item("value_sum", PyBytes::new(py, &f64_bytes(&r.value_sum)))?;
        d.set_item("value", if r.terminal || r.expanded { Some(r.value) } else { None })?;
        d.set_item("terminal", r.terminal)?;
        d.set_item("gumbel", PyBytes::new(py, &f64_bytes(&tree.gumbel)))?;
        let (weight, order) = self.inner.decision(index);
        d.set_item("weight", PyBytes::new(py, &f64_bytes(&weight)))?;
        d.set_item("order", order)?;
        d.set_item("node_count", tree.nodes.len())?;
        let c = &tree.counts;
        let stats = PyDict::new(py);
        for (k, v) in [("simulations", c.simulations), ("model_evaluations", c.model_evaluations),
                       ("terminal_leaves", c.terminal_leaves), ("repetition_leaves", c.repetition_leaves),
                       ("depth_limit_leaves", c.depth_limit_leaves), ("depth_sum", c.depth_sum), ("max_depth", c.max_depth)] {
            stats.set_item(k, v)?;
        }
        d.set_item("stats", stats)?;
        Ok(d)
    }
}

/// The network inputs the search would send for ``state``: observation (v1) and distance planes as
/// float32 bytes, path_raw (None without a path to goal), and the sorted legal action ids.
#[pyfunction]
fn search_inputs<'py>(py: Python<'py>, state: &PyRawState) -> PyResult<Bound<'py, PyDict>> {
    let engine = RustRuleEngine::standard();
    let mut obs = vec![0f32; search::OBS_V1_LEN];
    search::encode_observation_v1(&state.inner, &mut obs);
    let mut dist = vec![0f32; search::DISTANCE_LEN];
    search::encode_distance_planes(&state.inner, &engine, &mut dist);
    let mut ids: Vec<usize> = engine.legal_actions(&state.inner).iter().map(search::action_id).collect();
    ids.sort();
    let d = PyDict::new(py);
    d.set_item("observation", PyBytes::new(py, &f32_bytes(&obs)))?;
    d.set_item("distance", PyBytes::new(py, &f32_bytes(&dist)))?;
    d.set_item("path_raw", search::path_raw(&state.inner, &engine).ok().map(|r| (r[0], r[1], r[2], r[3])))?;
    d.set_item("ids", ids)?;
    Ok(d)
}

/// Minimax: every legal move (action id) with its exact value for the player to move, in the engine's order.
#[pyfunction]
fn minimax_values(py: Python<'_>, state: &PyRawState, depth: u32) -> Vec<(usize, f64)> {
    py.allow_threads(|| minimax::move_values(&state.inner, depth, &RustRuleEngine::standard()))
}

/// numpy-compatible pairwise float64 sum used by the search (exposed for equivalence tests).
#[pyfunction]
fn pairwise_sum(values: Vec<f64>) -> f64 {
    search::pairwise_sum(&values)
}

/// Sequential Halving schedule used by the Gumbel search (exposed for equivalence tests).
#[pyfunction]
fn considered_visits(max_considered: usize, simulations: usize) -> Vec<i64> {
    search::considered_visits(max_considered, simulations)
}

// ---------------------------------------------------------------------------
// Error conversion
// ---------------------------------------------------------------------------

fn rule_error_to_py(e: RustRuleError) -> PyErr {
    PyValueError::new_err(format!("{:?}: {}", e.code, e.message))
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

#[pymodule]
pub fn quoridor_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPlayer>()?;
    m.add_class::<PyOrientation>()?;
    m.add_class::<PyAction>()?;
    m.add_class::<PyRawState>()?;
    m.add_class::<PyTopology>()?;
    m.add_class::<PyRuleEngine>()?;
    m.add_class::<PySearchBatch>()?;
    m.add_function(wrap_pyfunction!(search_inputs, m)?)?;
    m.add_function(wrap_pyfunction!(minimax_values, m)?)?;
    m.add_function(wrap_pyfunction!(pairwise_sum, m)?)?;
    m.add_function(wrap_pyfunction!(considered_visits, m)?)?;

    // Add calculation submodule
    let calc_module = PyModule::new(m.py(), "calculation")?;
    calc_module.add_function(wrap_pyfunction!(shortest_path_len, &calc_module)?)?;
    calc_module.add_function(wrap_pyfunction!(goal_distance_map, &calc_module)?)?;
    calc_module.add_function(wrap_pyfunction!(pawn_distance_map, &calc_module)?)?;
    m.add_submodule(&calc_module)?;

    Ok(())
}
