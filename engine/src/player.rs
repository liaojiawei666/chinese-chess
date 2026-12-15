pub mod evaluator;
mod mcts;
mod mcts_player;
mod pikafish_player;

use crate::rule::{ChessGame, Move};

pub(crate) use mcts::compute_terminal_value;
pub use mcts_player::{MctsPlayer, MctsPlayerConfig};

pub use pikafish_player::{PikafishPlayer, PikafishPlayerConfig};

pub trait Player {
    /// 新对局开始前重置搜索状态。
    async fn new_game(&mut self) -> anyhow::Result<()> {
        Ok(())
    }

    /// 搜索时可以试走，返回前必须恢复原局面。
    async fn best_move(&mut self, game: &mut ChessGame) -> Move;

    /// 对战时将外部引擎的通信错误交给调用方处理。
    async fn try_best_move(&mut self, game: &mut ChessGame) -> anyhow::Result<Move> {
        Ok(self.best_move(game).await)
    }

    /// 同步棋局已接受的走法，包括对手的落子。
    fn apply_move(&mut self, _mv: Move) {}
}

// Rust 从黑方底线向下数行，UCI 从红方底线向上数行。
pub(crate) fn uci_move(mv: Move) -> [u8; 4] {
    [
        b'a' + mv.from().x() as u8,
        b'9' - mv.from().y() as u8,
        b'a' + mv.to().x() as u8,
        b'9' - mv.to().y() as u8,
    ]
}
