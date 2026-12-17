use crate::rule::{ChessGame, Color, Move, PieceIndexBoard};

pub const RECENT_MOVE_LIMIT: usize = 6;
pub const HEIGHT: usize = crate::constants::BOARD_HEIGHT as usize;
pub const WIDTH: usize = crate::constants::BOARD_WIDTH as usize;
pub const SQUARES: usize = HEIGHT * WIDTH;
pub const HISTORY: usize = RECENT_MOVE_LIMIT + 1;
pub const CHANNELS: usize = HISTORY + 2;
pub const STATE_BYTES: usize = SQUARES + 3 + RECENT_MOVE_LIMIT * 3;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct RecentMove {
    /// 走法在固定棋盘坐标下的动作编号。
    pub action: u16,
    /// 被吃棋子的索引，按颜色和种类编码，零表示未吃子。
    pub captured_piece_index: u8,
}

pub struct EncodedPosition {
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

impl EncodedPosition {
    fn side_code(&self) -> i8 {
        match self.side_to_move {
            Color::Red => -1,
            Color::Black => 1,
        }
    }

    /// 从当前局面和调用方提供的合法走法构建推理与训练共用的输入。
    pub(crate) fn from_game(game: &ChessGame, legal_moves: &[Move]) -> Self {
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
            no_capture_plies: board.no_capture_plies(),
            recent_move_count,
            recent_moves,
            legal_moves: legal_moves.iter().map(|mv| mv.action()).collect(),
        }
    }

    /// 依次追加固定长度的局面状态、合法走法数量和动作编号列表。
    pub fn pack_into(&self, bytes: &mut Vec<u8>) {
        let legal_count = u16::try_from(self.legal_moves.len()).expect("too many legal moves");

        let board = self.piece_index_board.as_flattened();
        bytes.extend_from_slice(board);
        bytes.push(self.side_code() as u8);
        bytes.push(self.no_capture_plies);
        bytes.push(self.recent_move_count);
        for mv in self.recent_moves {
            bytes.extend_from_slice(&mv.action.to_le_bytes());
            bytes.push(mv.captured_piece_index);
        }

        bytes.extend_from_slice(&legal_count.to_le_bytes());
        for action in &self.legal_moves {
            bytes.extend_from_slice(&action.to_le_bytes());
        }
    }

    pub fn write_state(&self, state: &mut [i8]) -> Result<(), &'static str> {
        let moves = self
            .recent_moves
            .get(..self.recent_move_count as usize)
            .ok_or("invalid history length")?;
        build_state(
            self.piece_index_board.as_flattened(),
            self.side_code(),
            self.no_capture_plies,
            moves,
            state,
        )
    }
}

/// 将紧凑局面的固定长度部分（不含合法走法）展开为 9 通道状态。
pub fn packed_to_state(packed: &[u8], state: &mut [i8]) -> Result<(), &'static str> {
    if packed.len() != STATE_BYTES {
        return Err("invalid state size");
    }
    let (board, metadata) = packed.split_at(SQUARES);
    let side = metadata[0] as i8;
    if side != -1 && side != 1 {
        return Err("invalid side to move");
    }
    let no_capture_plies = metadata[1];
    let count = usize::from(metadata[2]);
    if count > RECENT_MOVE_LIMIT {
        return Err("invalid history length");
    }

    let mut moves = [RecentMove::default(); RECENT_MOVE_LIMIT];
    for (i, record) in metadata[3..].chunks_exact(3).take(count).enumerate() {
        moves[i] = RecentMove {
            action: u16::from_le_bytes([record[0], record[1]]),
            captured_piece_index: record[2],
        };
    }
    build_state(board, side, no_capture_plies, &moves[..count], state)
}

/// 写入 [通道, 行, 列]，依次为棋盘历史、行棋方和连续未吃子步数。
fn build_state(
    board: &[u8],
    side: i8,
    no_capture_plies: u8,
    moves: &[RecentMove],
    state: &mut [i8],
) -> Result<(), &'static str> {
    if state.len() != CHANNELS * SQUARES {
        return Err("invalid state size");
    }
    let (planes, _) = state.as_chunks_mut::<SQUARES>();
    for (piece, &id) in planes[0].iter_mut().zip(board) {
        *piece = id as i8;
    }

    // 从最新一着开始逐步悔棋，恢复起点棋子和终点被吃的棋子。
    for (step, mv) in moves.iter().enumerate() {
        let action = usize::from(mv.action);
        let from = action / SQUARES;
        let to = action % SQUARES;
        if from >= SQUARES {
            return Err("invalid history action");
        }

        planes[step + 1] = planes[step];
        planes[step + 1][from] = planes[step][to];
        planes[step + 1][to] = mv.captured_piece_index as i8;
    }
    planes[moves.len() + 1..HISTORY].fill([0; SQUARES]);

    planes[HISTORY].fill(side);
    planes[HISTORY + 1].fill(no_capture_plies.min(crate::constants::NO_CAPTURE_DRAW_PLIES) as i8);
    Ok(())
}

#[derive(serde::Deserialize)]
pub struct Puzzle {
    fen: String,
    moves: Vec<String>,
}

#[derive(Clone, Copy, PartialEq)]
pub enum ReplayMode {
    Supervised,
    Policy,
}

pub fn replay_positions(cases: &[Puzzle], mode: ReplayMode) -> anyhow::Result<Vec<u8>> {
    let supervised = mode == ReplayMode::Supervised;
    let mut output = Vec::new();
    for case in cases {
        let mut game = ChessGame::from_fen(&case.fen).map_err(anyhow::Error::msg)?;
        for (index, answer) in case.moves.iter().enumerate() {
            let legal = game.legal_moves();
            let mv = legal
                .iter()
                .copied()
                .find(|&mv| mv.uci_bytes() == answer.as_bytes())
                .ok_or_else(|| {
                    anyhow::anyhow!("{} 第 {} 步不合法: {}", case.fen, index + 1, answer)
                })?;
            if supervised || game.board().side_to_move() == Color::Red {
                let request = EncodedPosition::from_game(&game, &legal);
                request.pack_into(&mut output);
            }
            // 走法已从合法列表匹配。实战棋谱可能在引擎判和后继续变招。
            let result = if supervised {
                game.apply_legal_move_without_judge(mv)
            } else {
                game.apply_legal_move(mv)
            };
            result.map_err(|e| anyhow::anyhow!("{} 第 {} 步: {:?}", case.fen, index + 1, e))?;
        }
    }
    Ok(output)
}
