use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Result, bail};
use engine::{
    player::{Mcts, Outcome, SearchResult},
    rule::{ChessGame, Color, GameStatus},
};
use serde::Serialize;

use crate::evaluator::{MutexEvaluator, OnnxEvaluator};

pub fn replay_moves(moves: &[String]) -> Result<ChessGame> {
    let mut game = ChessGame::start_pos();
    for (idx, uci) in moves.iter().enumerate() {
        let legal = game.legal_moves();
        let Some(mv) = legal.into_iter().find(|m| m.to_string() == *uci) else {
            bail!("illegal move at ply {}: {}", idx + 1, uci);
        };
        game.apply_move(mv)
            .map_err(|e| anyhow::anyhow!("apply move {} failed: {:?}", uci, e))?;
    }
    Ok(game)
}

#[derive(Serialize)]
pub struct GameView {
    pub board: Vec<u8>,
    pub side_to_move: &'static str,
    pub status: &'static str,
    pub reason: &'static str,
    pub legal_moves: Vec<String>,
}

pub fn inspect_game(moves: &[String]) -> Result<GameView> {
    let mut game = replay_moves(moves)?;
    let status_val = game.status();
    let (status, reason) = match status_val {
        GameStatus::Ongoing => ("ongoing", ""),
        GameStatus::Win { winner, reason } => (
            match winner {
                Color::Red => "red_win",
                Color::Black => "black_win",
            },
            reason.as_str(),
        ),
        GameStatus::Draw { reason } => ("draw", reason.as_str()),
    };
    let legal_moves = if status_val.is_terminal() {
        Vec::new()
    } else {
        game.legal_moves()
            .into_iter()
            .map(|m| m.to_string())
            .collect()
    };
    let board = game
        .board()
        .get_piece_index_board()
        .into_iter()
        .flatten()
        .collect();
    let side_to_move = match game.board().side_to_move() {
        Color::Red => "red",
        Color::Black => "black",
    };

    Ok(GameView {
        board,
        side_to_move,
        status,
        reason,
        legal_moves,
    })
}

#[derive(Serialize)]
pub struct CandidateView {
    pub mv: String,
    pub visits: u32,
    pub q: f32,
}

#[derive(Serialize)]
pub struct SearchView {
    pub best_move: String,
    pub value: f32,
    pub proven: Option<&'static str>,
    pub candidates: Vec<CandidateView>,
    pub elapsed_ms: f64,
}

pub async fn search_move(
    moves: &[String],
    simulations: usize,
    c_puct: f32,
    evaluator: &Mutex<OnnxEvaluator>,
) -> Result<SearchView> {
    let mut game = replay_moves(moves)?;
    if game.status().is_terminal() {
        bail!("position is already terminal");
    }

    let t0 = Instant::now();
    let mut mcts = Mcts::new();
    let mut eval = MutexEvaluator(evaluator);
    let search = mcts
        .search(&mut game, simulations, c_puct, &mut eval, None)
        .await?;
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0;

    match search {
        SearchResult::Proven(proof) => {
            let mv = proof
                .best_move
                .ok_or_else(|| anyhow::anyhow!("proven terminal position"))?;
            let (proven, value) = match proof.outcome {
                Outcome::Win => ("win", 1.0),
                Outcome::Loss => ("loss", -1.0),
                Outcome::Draw => ("draw", 0.0),
            };
            Ok(SearchView {
                best_move: mv.to_string(),
                value,
                proven: Some(proven),
                candidates: vec![CandidateView {
                    mv: mv.to_string(),
                    visits: simulations as u32,
                    q: value,
                }],
                elapsed_ms,
            })
        }
        SearchResult::Unproven(mut edges) => {
            edges.sort_by(|a, b| {
                b.visits
                    .cmp(&a.visits)
                    .then_with(|| b.q.total_cmp(&a.q))
            });
            let best = edges
                .first()
                .ok_or_else(|| anyhow::anyhow!("no legal moves"))?;
            let best_move = best.mv.to_string();
            let value = best.q;
            let candidates = edges
                .into_iter()
                .take(8)
                .filter(|e| e.visits > 0)
                .map(|e| CandidateView {
                    mv: e.mv.to_string(),
                    visits: e.visits,
                    q: e.q,
                })
                .collect();
            Ok(SearchView {
                best_move,
                value,
                proven: None,
                candidates,
                elapsed_ms,
            })
        }
    }
}
