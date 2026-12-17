use std::collections::HashMap;

use super::board::{Board, Move, MoveInfo};
use super::judge::{self, GameStatus};
use super::legal_moves::{self, MoveValidationReason};
use super::piece::Piece;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoveError {
    GameOver,
    IllegalMove(MoveValidationReason),
}

#[derive(Clone)]
pub struct ChessGame {
    /// 自定义开局的初始 FEN，标准开局为 None。
    initial_fen: Option<String>,
    /// 当前局面的棋盘，包含下一着的行棋方。
    board: Board,
    /// 当前局面的裁决状态。
    status: GameStatus,
    /// 每个局面哈希的出现着数，按从旧到新排列。
    /// 初始局面记为 `0`，走完第 `n` 着后的局面记为 `n`，对应的走法下标是 `n - 1`。
    zobrist_hash_history: HashMap<u64, Vec<usize>>,
    /// 按从旧到新记录每着走法和悔棋所需信息。下标 `0` 是第一着，末尾是最新一着。
    move_info_history: Vec<MoveInfo>,
    /// 按从旧到新保存每着落子前的裁决状态。
    /// `status_history[i]` 是执行 `move_info_history[i]` 之前的状态。
    status_history: Vec<GameStatus>,
}

impl ChessGame {
    fn new(board: Board, initial_fen: Option<String>) -> Self {
        let zobrist_hash_history = HashMap::from([(board.zobrist_hash(), vec![0])]);
        let mut game = Self {
            initial_fen,
            board,
            status: GameStatus::Ongoing,
            zobrist_hash_history,
            move_info_history: Vec::new(),
            status_history: Vec::new(),
        };
        game.status = game.judge();
        game
    }

    /// 载入局面并立即裁决，载入后的第一着起开始记录走棋历史。
    pub fn from_fen(fen: &str) -> Result<Self, String> {
        Ok(Self::new(Board::from_fen(fen)?, Some(fen.to_owned())))
    }

    pub fn start_pos() -> Self {
        Self::new(Board::start_pos(), None)
    }

    pub fn initial_fen(&self) -> Option<&str> {
        self.initial_fen.as_deref()
    }

    /// 从初始局面到当前局面的全部落子，按时间正序排列。
    pub fn moves(&self) -> impl Iterator<Item = Move> + '_ {
        self.move_info_history.iter().map(MoveInfo::mv)
    }

    /// 校验并提交一步棋，返回落子后的裁决结果。
    pub fn apply_move(&mut self, mv: Move) -> Result<GameStatus, MoveError> {
        if self.status.is_terminal() {
            return Err(MoveError::GameOver);
        }
        legal_moves::validate_move(&mut self.board, mv).map_err(MoveError::IllegalMove)?;
        Ok(self.push_move(mv, true))
    }

    /// 对已知合法走法提交一步棋并裁决。
    pub(crate) fn apply_legal_move(&mut self, mv: Move) -> Result<GameStatus, MoveError> {
        if self.status.is_terminal() {
            return Err(MoveError::GameOver);
        }
        Ok(self.push_move(mv, true))
    }

    /// 对已知合法走法提交一步棋并跳过裁决（游戏状态暂记为进行中）。
    /// 仅用于搜索树已缓存裁决的内部节点或允许在判和后继续回放的监督棋谱。
    pub(crate) fn apply_legal_move_without_judge(
        &mut self,
        mv: Move,
    ) -> Result<GameStatus, MoveError> {
        if self.status.is_terminal() {
            return Err(MoveError::GameOver);
        }
        Ok(self.push_move(mv, false))
    }

    fn push_move(&mut self, mv: Move, judge: bool) -> GameStatus {
        self.status_history.push(self.status);
        self.move_info_history.push(self.board.make_move(mv));
        self.zobrist_hash_history
            .entry(self.board.zobrist_hash())
            .or_default()
            .push(self.move_info_history.len());

        self.status = if judge {
            self.judge()
        } else {
            GameStatus::Ongoing
        };
        self.status
    }

    /// 撤销最近一步棋，恢复该步之前的局面和裁决状态。
    pub fn undo_move(&mut self) {
        let Some(move_info) = self.move_info_history.pop() else {
            return;
        };

        let hash = self.board.zobrist_hash();
        let indices = self.zobrist_hash_history.get_mut(&hash).unwrap();
        indices.pop();
        if indices.is_empty() {
            self.zobrist_hash_history.remove(&hash);
        }

        self.board.undo_move(&move_info);
        self.status = self.status_history.pop().unwrap();
    }

    pub fn legal_moves(&mut self) -> Vec<Move> {
        let side = self.board.side_to_move();
        legal_moves::legal_moves(&mut self.board, side)
    }

    /// 从当前局面的合法走法中找出一步将死或困毙对手的棋。每次试走后恢复棋盘。
    pub(crate) fn find_immediate_mate(&mut self, legal_moves: &[Move]) -> Option<Move> {
        if self.status.is_terminal() {
            return None;
        }
        let enemy = self.board.side_to_move().opposite();
        legal_moves.iter().copied().find(|&mv| {
            let move_info = self.board.make_move(mv);
            let is_mate = !legal_moves::has_legal_move(&mut self.board, enemy);
            self.board.undo_move(&move_info);
            is_mate
        })
    }

    pub fn status(&self) -> GameStatus {
        self.status
    }

    pub fn board(&self) -> &Board {
        &self.board
    }

    /// 按从新到旧的顺序迭代最多 `limit` 着，返回各着走法和被吃棋子。
    /// 用 `enumerate()` 编号时，`0` 是最新一着，`1` 是倒数第二着。
    pub fn recent_moves(
        &self,
        limit: usize,
    ) -> impl ExactSizeIterator<Item = (Move, Option<Piece>)> + '_ {
        self.move_info_history
            .iter()
            .rev()
            .take(limit)
            .map(MoveInfo::move_and_capture)
    }

    fn judge(&mut self) -> GameStatus {
        let occurrence_indices = &self.zobrist_hash_history[&self.board.zobrist_hash()];
        judge::adjudicate(&mut self.board, occurrence_indices, &self.move_info_history)
    }
}
