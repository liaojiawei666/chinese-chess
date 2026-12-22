use crate::{
    constants::{ACTION_SPACE_SIZE, NO_CAPTURE_DRAW_PLIES, PIECE_TYPE_COUNT},
    rule::{Board, Color, Move, Piece},
};
use anyhow::{Result, ensure};

pub const RECENT_MOVE_LIMIT: usize = 6;
pub const HEIGHT: usize = crate::constants::BOARD_HEIGHT as usize;
pub const WIDTH: usize = crate::constants::BOARD_WIDTH as usize;
pub const SQUARES: usize = HEIGHT * WIDTH;
pub const HISTORY: usize = RECENT_MOVE_LIMIT + 1;
pub const CHANNELS: usize = HISTORY + 2;
pub type State = [i8; CHANNELS * SQUARES];

const SIDE: usize = SQUARES;
const NO_CAPTURE: usize = SIDE + 1;
const MOVE_COUNT: usize = NO_CAPTURE + 1;
const MOVES: usize = MOVE_COUNT + 1;
const MOVE_BYTES: usize = 3;
pub const POSITION_BYTES: usize = MOVES + RECENT_MOVE_LIMIT * MOVE_BYTES;

/// 棋盘、行棋方、连续未吃子步数、历史长度和最近六着。每着为小端动作编号和被吃棋子索引。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Position([u8; POSITION_BYTES]);

impl Position {
    /// 历史走法按从新到旧的顺序提供。
    pub(super) fn new(
        board: &Board,
        recent_moves: impl Iterator<Item = (Move, Option<Piece>)>,
    ) -> Self {
        let mut bytes = [0; POSITION_BYTES];
        bytes[..SQUARES].copy_from_slice(board.get_piece_index_board().as_flattened());
        bytes[SIDE] = match board.side_to_move() {
            Color::Red => (-1i8) as u8,
            Color::Black => 1,
        };
        bytes[NO_CAPTURE] = board.no_capture_plies();
        for (i, (mv, capture)) in recent_moves.take(RECENT_MOVE_LIMIT).enumerate() {
            let start = MOVES + i * MOVE_BYTES;
            bytes[start..start + 2].copy_from_slice(&mv.action().to_le_bytes());
            bytes[start + 2] = capture.map_or(0, |piece| piece.to_index());
            bytes[MOVE_COUNT] += 1;
        }
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8; POSITION_BYTES] {
        &self.0
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let position = Self(bytes.try_into()?);
        ensure!(matches!(bytes[SIDE] as i8, -1 | 1), "invalid side to move");
        ensure!(
            bytes[..SQUARES]
                .iter()
                .all(|&id| id as usize <= PIECE_TYPE_COUNT),
            "invalid piece"
        );
        ensure!(
            bytes[MOVE_COUNT] as usize <= RECENT_MOVE_LIMIT,
            "invalid history length"
        );
        for record in position.history() {
            ensure!(
                usize::from(u16::from_le_bytes([record[0], record[1]])) < ACTION_SPACE_SIZE,
                "invalid history action"
            );
            ensure!(
                record[2] as usize <= PIECE_TYPE_COUNT,
                "invalid captured piece"
            );
        }
        Ok(position)
    }

    pub fn side_to_move(&self) -> Color {
        if self.0[SIDE] == 1 {
            Color::Black
        } else {
            Color::Red
        }
    }

    fn history(&self) -> impl Iterator<Item = &[u8]> {
        self.0[MOVES..]
            .chunks_exact(MOVE_BYTES)
            .take(self.0[MOVE_COUNT] as usize)
    }

    /// 依次展开当前棋盘、逐步悔棋后的历史棋盘、行棋方和连续未吃子步数。
    pub fn to_state(self) -> State {
        let mut state = [0; CHANNELS * SQUARES];
        let (planes, _) = state.as_chunks_mut::<SQUARES>();
        planes[0].copy_from_slice(bytemuck::cast_slice(&self.0[..SQUARES]));
        for (i, record) in self.history().enumerate() {
            let action = usize::from(u16::from_le_bytes([record[0], record[1]]));
            let (from, to) = (action / SQUARES, action % SQUARES);
            planes[i + 1] = planes[i];
            planes[i + 1][from] = planes[i][to];
            planes[i + 1][to] = record[2] as i8;
        }
        planes[HISTORY].fill(self.0[SIDE] as i8);
        planes[HISTORY + 1].fill(self.0[NO_CAPTURE].min(NO_CAPTURE_DRAW_PLIES) as i8);
        state
    }
}
