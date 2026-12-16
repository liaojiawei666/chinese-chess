mod mcts;
mod mcts_player;
mod pikafish_player;

use crate::rule::{ChessGame, Move};

pub(crate) use mcts::compute_terminal_value;
pub use mcts_player::{MctsPlayer, MctsPlayerConfig};

pub use pikafish_player::{PikafishPlayer, PikafishPlayerConfig};

#[allow(async_fn_in_trait)] // 对局任务持有具体玩家类型，调度处检查 Send。
pub trait Player {
    /// 新对局开始前重置搜索状态。
    async fn new_game(&mut self) -> anyhow::Result<()> {
        Ok(())
    }

    /// 搜索时可以试走，返回前必须恢复原局面。
    async fn best_move(&mut self, game: &mut ChessGame) -> anyhow::Result<Move>;

    /// 同步棋局已接受的走法，包括对手的落子。
    fn apply_move(&mut self, _mv: Move) {}
}
