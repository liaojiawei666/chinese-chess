use std::future::Future;

use crate::rule::{ChessGame, Color, Move, PieceIndexBoard};

pub const RECENT_MOVE_LIMIT: usize = 6;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct RecentMove {
    /// 走法在固定棋盘坐标下的动作编号。
    pub action: u16,
    /// 被吃棋子的索引，按颜色和种类编码，零表示未吃子。
    pub captured_piece_index: u8,
}

pub struct EvalReq {
    /// 当前棋盘的棋子索引，按 `[y][x]` 排列，黑方底线为 `y = 0`，空格为零。
    pub piece_index_board: PieceIndexBoard,
    /// 当前局面下一着的行棋方。
    pub side_to_move: Color,
    /// 连续未吃子的着数，每方走一步计一着，吃子后清零。
    pub no_capture_plies: u8,
    /// `recent_moves` 开头的有效项数，零表示没有走棋记录。
    pub recent_move_count: u8,
    /// 按从新到旧排列。有记录时，下标 `0` 是最新一着，`1` 是倒数第二着。
    /// 从 `recent_move_count` 开始的剩余槽位填零。
    pub recent_moves: [RecentMove; RECENT_MOVE_LIMIT],
    /// 当前局面中所有合法走法的动作编号。
    pub legal_moves: Vec<u16>,
}

impl EvalReq {
    /// 从当前局面和调用方提供的合法走法构建推理与训练共用的输入。
    pub(crate) fn from_game(game: &ChessGame, legal_moves: impl IntoIterator<Item = Move>) -> Self {
        let board = game.board();
        let history = game.recent_moves(RECENT_MOVE_LIMIT);
        let recent_move_count = history.len() as u8;
        let mut recent_moves = [RecentMove::default(); RECENT_MOVE_LIMIT];
        for (slot, (mv, captured_piece)) in recent_moves.iter_mut().zip(history) {
            *slot = RecentMove {
                action: mv.action(),
                captured_piece_index: captured_piece.map_or(0, |piece| piece.to_index()),
            };
        }

        Self {
            piece_index_board: board.get_piece_index_board(),
            side_to_move: board.side_to_move(),
            no_capture_plies: board.no_capture_plies().min(u32::from(u8::MAX)) as u8,
            recent_move_count,
            recent_moves,
            legal_moves: legal_moves.into_iter().map(Move::action).collect(),
        }
    }
}

pub struct EvalRsp {
    /// 当前行棋方的预期结果，范围为 [-1, 1]。
    pub value: f32,
    /// 各合法走法的策略概率，长度和顺序与请求中的 `EvalReq::legal_moves` 一致。
    /// `legal_action_prob[i]` 表示走法 `legal_moves[i]` 的概率，`i` 是列表下标。
    pub legal_action_prob: Vec<f32>,
}

pub trait Evaluator: Send {
    fn evaluate(&self, request: EvalReq) -> impl Future<Output = EvalRsp> + Send;
}

/// 测试用评估器，返回中性估值和均匀的策略概率。
pub struct UniformEvaluator;

impl Evaluator for UniformEvaluator {
    async fn evaluate(&self, request: EvalReq) -> EvalRsp {
        let count = request.legal_moves.len();
        EvalRsp {
            value: 0.0,
            legal_action_prob: vec![1.0 / count.max(1) as f32; count],
        }
    }
}
