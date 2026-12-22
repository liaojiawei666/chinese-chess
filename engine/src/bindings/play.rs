use super::runtime;
use crate::{
    data::{ModelInput, ModelOutput},
    player::{Evaluator, Mcts, Outcome, SearchResult},
    rule::{ChessGame, Color, GameStatus},
};
use numpy::PyArray1;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

#[pyclass(name = "ChessGame")]
pub(super) struct PyChessGame(ChessGame);

#[pymethods]
impl PyChessGame {
    #[new]
    #[pyo3(signature = (moves=None))]
    fn new(moves: Option<Vec<String>>) -> PyResult<Self> {
        let mut game = Self(ChessGame::start_pos());
        for mv in moves.unwrap_or_default() {
            game.apply_move(&mv)?;
        }
        Ok(game)
    }

    fn apply_move(&mut self, uci: &str) -> PyResult<()> {
        if self.is_terminal() {
            return Err(PyValueError::new_err("position is already terminal"));
        }
        let mv = self
            .0
            .legal_moves()
            .into_iter()
            .find(|m| m.to_string() == uci)
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "illegal move at ply {}: {uci}",
                    self.0.moves().count() + 1
                ))
            })?;
        self.0
            .apply_move(mv)
            .map(|_| ())
            .map_err(|e| PyValueError::new_err(format!("{e:?}")))
    }

    #[getter]
    fn side_to_move(&self) -> &'static str {
        match self.0.board().side_to_move() {
            Color::Red => "red",
            Color::Black => "black",
        }
    }

    fn is_terminal(&mut self) -> bool {
        self.0.status().is_terminal()
    }

    fn state<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let status = self.0.status();
        let (name, reason) = match status {
            GameStatus::Ongoing => ("ongoing", ""),
            GameStatus::Win { winner, reason } => (
                if winner == Color::Red {
                    "red_win"
                } else {
                    "black_win"
                },
                reason.as_str(),
            ),
            GameStatus::Draw { reason } => ("draw", reason.as_str()),
        };
        let moves: Vec<String> = if status.is_terminal() {
            vec![]
        } else {
            self.0
                .legal_moves()
                .into_iter()
                .map(|m| m.to_string())
                .collect()
        };
        let view = PyDict::new(py);
        // Vec<u8> converts to Python bytes. The web API expects a list of integers.
        let board = self.0.board().get_piece_index_board();
        view.set_item("board", pyo3::types::PyList::new(py, board.as_flattened())?)?;
        view.set_item("side_to_move", self.side_to_move())?;
        view.set_item("status", name)?;
        view.set_item("reason", reason)?;
        view.set_item("legal_moves", moves)?;
        Ok(view)
    }
}

struct Callback(Py<PyAny>);

impl Evaluator for Callback {
    async fn evaluate(&self, request: ModelInput) -> anyhow::Result<ModelOutput> {
        let n = request.legal_actions.len();
        let (value, legal_action_prob): (f32, Vec<f32>) = Python::attach(|py| {
            let state = PyArray1::from_vec(py, request.position.to_state().to_vec());
            self.0
                .bind(py)
                .call1((state, request.legal_actions))?
                .extract()
        })?;
        anyhow::ensure!(
            value.is_finite()
                && legal_action_prob.len() == n
                && legal_action_prob.iter().all(|p| p.is_finite() && *p >= 0.0)
                && (legal_action_prob.iter().sum::<f32>() - 1.0).abs() < 0.001,
            "invalid evaluator output"
        );
        Ok(ModelOutput {
            value,
            legal_action_prob,
        })
    }
}

#[pyclass(name = "MctsPlayer")]
pub(super) struct PyMctsPlayer {
    evaluator: Callback,
    simulations: usize,
    c_puct: f32,
}

type SearchView = (Option<&'static str>, Vec<(String, u32, f32)>);

#[pymethods]
impl PyMctsPlayer {
    #[new]
    #[pyo3(signature = (evaluator, simulations=512, c_puct=1.5))]
    fn new(evaluator: Py<PyAny>, simulations: usize, c_puct: f32) -> PyResult<Self> {
        if simulations == 0
            || simulations > u32::MAX as usize
            || !c_puct.is_finite()
            || c_puct < 0.0
        {
            return Err(PyValueError::new_err("invalid search parameters"));
        }
        Ok(Self {
            evaluator: Callback(evaluator),
            simulations,
            c_puct,
        })
    }

    fn select_move(&mut self, py: Python<'_>, game: &PyChessGame) -> PyResult<String> {
        Ok(self.search(py, game)?.1.remove(0).0)
    }

    // 每次独立搜索，支持网页悔棋和不同客户端交替请求。
    fn search(&mut self, py: Python<'_>, game: &PyChessGame) -> PyResult<SearchView> {
        let mut position = game.0.clone();
        if position.status().is_terminal() {
            return Err(PyValueError::new_err("position is already terminal"));
        }
        let result = py
            .detach(|| {
                tokio::runtime::Builder::new_current_thread()
                    .build()?
                    .block_on(Mcts::new().search(
                        &mut position,
                        self.simulations,
                        self.c_puct,
                        &mut self.evaluator,
                        None,
                    ))
            })
            .map_err(runtime)?;
        match result {
            SearchResult::Proven(proof) => {
                let mv = proof
                    .best_move
                    .ok_or_else(|| PyValueError::new_err("no legal moves"))?;
                let (name, value) = match proof.outcome {
                    Outcome::Win => ("win", 1.0),
                    Outcome::Loss => ("loss", -1.0),
                    Outcome::Draw => ("draw", 0.0),
                };
                Ok((
                    Some(name),
                    vec![(mv.to_string(), self.simulations as u32, value)],
                ))
            }
            SearchResult::Unproven(mut edges) => {
                edges.sort_by(|a, b| b.visits.cmp(&a.visits).then_with(|| b.q.total_cmp(&a.q)));
                if edges.is_empty() {
                    return Err(PyValueError::new_err("no legal moves"));
                }
                Ok((
                    None,
                    edges
                        .into_iter()
                        .map(|e| (e.mv.to_string(), e.visits, e.q))
                        .collect(),
                ))
            }
        }
    }
}
