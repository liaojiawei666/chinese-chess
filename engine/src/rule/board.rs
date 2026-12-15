use std::collections::HashMap;

use crate::constants::{ACTION_SPACE_SIZE, BOARD_HEIGHT, BOARD_WIDTH, SQUARE_COUNT};

use super::piece::{Color, Piece, PieceIndex, PieceKind};
use super::zobrist::ZobristTable;

type Squares<T> = [[T; BOARD_WIDTH as usize]; BOARD_HEIGHT as usize];

pub type PieceIndexBoard = Squares<PieceIndex>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Board {
    /// 棋盘格按 `squares[y][x]` 存放，黑方底线为 `y = 0`，空格为 `None`。
    squares: Squares<Option<Piece>>,
    /// 当前在盘棋子的位置索引，用于按棋子查找位置和枚举走法。
    piece_pos_map: HashMap<Piece, Position>,
    /// 红方帅的位置缓存。
    red_king_pos: Position,
    /// 黑方将的位置缓存。
    black_king_pos: Position,
    /// 下一着由哪一方走。
    side_to_move: Color,
    /// 当前局面哈希，由棋子的颜色、种类、位置及行棋方决定，用于识别重复局面。
    zobrist_hash: u64,
    /// 所有棋盘共享的 Zobrist 随机数表，用于走棋时增量更新哈希。
    zobrist_table: &'static ZobristTable,
    /// 连续未吃子的着数，每方走一着加一，吃子时清零。
    no_capture_plies: u32,
    /// 完整回合编号，标准开局从一开始，黑方走完一着后加一。
    fullmove_number: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Position {
    x: i8,
    y: i8,
}

impl Position {
    pub fn new(x: i8, y: i8) -> Position {
        Position { x, y }
    }
    pub fn x(self) -> i8 {
        self.x
    }

    pub fn y(self) -> i8 {
        self.y
    }

    pub(super) fn add(&self, x: i8, y: i8) -> Position {
        Position {
            x: self.x + x,
            y: self.y + y,
        }
    }
    pub(super) fn to_index(&self) -> i32 {
        (self.y as i32) * BOARD_WIDTH + (self.x as i32)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Move {
    from: Position,
    to: Position,
}

impl Move {
    pub fn new(from: Position, to: Position) -> Move {
        Move { from, to }
    }

    /// 用固定棋盘坐标解码动作编号，编号越界时返回 `None`。
    pub fn from_action(action: u16) -> Option<Self> {
        if usize::from(action) >= ACTION_SPACE_SIZE {
            return None;
        }
        let action = i32::from(action);
        let position =
            |square: i32| Position::new((square % BOARD_WIDTH) as i8, (square / BOARD_WIDTH) as i8);
        Some(Self::new(
            position(action / SQUARE_COUNT),
            position(action % SQUARE_COUNT),
        ))
    }

    /// 按起点格编号乘棋盘格数再加终点格编号编码。起点或终点越界时会 panic。
    pub fn action(self) -> u16 {
        assert!(
            in_board(self.from) && in_board(self.to),
            "move is out of bounds"
        );
        (self.from.to_index() * SQUARE_COUNT + self.to.to_index()) as u16
    }

    pub fn from(self) -> Position {
        self.from
    }

    pub fn to(self) -> Position {
        self.to
    }

    pub fn opposite(self) -> Move {
        Move {
            from: self.to,
            to: self.from,
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct MoveInfo {
    /// 这一着的起点和终点。
    mv: Move,
    /// 落子前位于起点的棋子，也就是这着移动的棋子。
    source_piece: Piece,
    /// 落子前位于终点的棋子，`None` 表示这一着没有吃子。
    target_piece: Option<Piece>,
    /// 这一着走之前的局面哈希，悔棋时恢复。
    before_zobrist_hash: u64,
    /// 这一着走之前的连续未吃子着数，悔棋时恢复。
    before_no_capture_plies: u32,
    /// 这一着走之前的完整回合编号，悔棋时恢复。
    before_fullmove_number: u32,
}

impl MoveInfo {
    pub(super) fn move_and_capture(&self) -> (Move, Option<Piece>) {
        (self.mv, self.target_piece)
    }
}

fn parse_fen_squares(board_str: &str) -> Result<Squares<Option<Piece>>, String> {
    let mut squares: Squares<Option<Piece>> = [[None; BOARD_WIDTH as usize]; BOARD_HEIGHT as usize];
    let mut piece_id: u8 = 0;

    let rows: Vec<&str> = board_str.split('/').collect();
    if rows.len() != BOARD_HEIGHT as usize {
        return Err(format!(
            "FEN should have {} rows, got {}",
            BOARD_HEIGHT,
            rows.len()
        ));
    }

    for (y, row) in rows.iter().enumerate() {
        let mut x: usize = 0;
        for ch in row.chars() {
            if let Some(digit) = ch.to_digit(10) {
                x += digit as usize;
            } else {
                let (color, kind) = match ch {
                    'K' => (Color::Red, PieceKind::King),
                    'A' => (Color::Red, PieceKind::Advisor),
                    'B' | 'E' => (Color::Red, PieceKind::Elephant),
                    'N' | 'H' => (Color::Red, PieceKind::Horse),
                    'R' => (Color::Red, PieceKind::Rook),
                    'C' => (Color::Red, PieceKind::Cannon),
                    'P' => (Color::Red, PieceKind::Pawn),
                    'k' => (Color::Black, PieceKind::King),
                    'a' => (Color::Black, PieceKind::Advisor),
                    'b' | 'e' => (Color::Black, PieceKind::Elephant),
                    'n' | 'h' => (Color::Black, PieceKind::Horse),
                    'r' => (Color::Black, PieceKind::Rook),
                    'c' => (Color::Black, PieceKind::Cannon),
                    'p' => (Color::Black, PieceKind::Pawn),
                    _ => return Err(format!("unknown FEN char: {}", ch)),
                };
                piece_id += 1;
                squares[y][x] = Some(Piece::new(piece_id, color, kind));
                x += 1;
            }
        }
        if x != BOARD_WIDTH as usize {
            return Err(format!(
                "row {} has width {}, expected {}",
                y, x, BOARD_WIDTH
            ));
        }
    }

    Ok(squares)
}

impl Board {
    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.is_empty() {
            return Err("empty FEN string".into());
        }

        let squares = parse_fen_squares(parts[0])?;

        let side_to_move = if parts.len() > 1 && parts[1] == "b" {
            Color::Black
        } else {
            Color::Red
        };

        let no_capture_plies: u32 = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);

        let fullmove_number: u32 = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);

        let mut piece_pos_map = HashMap::new();
        let mut red_king_pos = Position::new(0, 0);
        let mut black_king_pos = Position::new(0, 0);

        for y in 0..BOARD_HEIGHT as usize {
            for x in 0..BOARD_WIDTH as usize {
                if let Some(piece) = squares[y][x] {
                    let pos = Position::new(x as i8, y as i8);
                    piece_pos_map.insert(piece, pos);
                    if piece.is_king() {
                        match piece.color() {
                            Color::Red => red_king_pos = pos,
                            Color::Black => black_king_pos = pos,
                        }
                    }
                }
            }
        }

        let zobrist_table = ZobristTable::get();
        let mut zobrist_hash: u64 = 0;
        for (piece, pos) in piece_pos_map.iter() {
            zobrist_hash ^= zobrist_table.get_piece_hash(*piece, *pos);
        }
        if side_to_move == Color::Black {
            zobrist_hash ^= zobrist_table.get_side_to_move_hash();
        }

        Ok(Board {
            squares,
            piece_pos_map,
            red_king_pos,
            black_king_pos,
            side_to_move,
            zobrist_hash,
            zobrist_table,
            no_capture_plies,
            fullmove_number,
        })
    }

    pub fn start_pos() -> Board {
        Board::from_fen("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1")
            .expect("start FEN is always valid")
    }

    pub(super) fn make_move(&mut self, mv: Move) -> MoveInfo {
        let source_piece = self.get_piece_at(mv.from).unwrap();
        // Require an in-bounds destination before changing either square.
        let target_piece = self.squares[mv.to.y as usize][mv.to.x as usize];

        let move_info = MoveInfo {
            mv,
            source_piece,
            target_piece,
            before_zobrist_hash: self.zobrist_hash,
            before_no_capture_plies: self.no_capture_plies,
            before_fullmove_number: self.fullmove_number,
        };

        self.remove_piece_at(mv.from, source_piece);
        if let Some(captured) = target_piece {
            self.remove_piece_at(mv.to, captured);
            self.no_capture_plies = 0;
        } else {
            self.no_capture_plies = self.no_capture_plies.saturating_add(1);
        }
        self.place_piece_at(mv.to, source_piece);

        if self.side_to_move == Color::Black {
            self.fullmove_number = self.fullmove_number.saturating_add(1);
        }

        self.toggle_side_to_move();
        move_info
    }

    pub(super) fn undo_move(&mut self, info: &MoveInfo) {
        self.toggle_side_to_move();

        self.remove_piece_at(info.mv.to, info.source_piece);
        self.place_piece_at(info.mv.from, info.source_piece);
        if let Some(captured) = info.target_piece {
            self.place_piece_at(info.mv.to, captured);
        }

        self.zobrist_hash = info.before_zobrist_hash;
        self.no_capture_plies = info.before_no_capture_plies;
        self.fullmove_number = info.before_fullmove_number;
    }

    fn toggle_side_to_move(&mut self) {
        self.zobrist_hash ^= self.zobrist_table.get_side_to_move_hash();
        self.side_to_move = self.side_to_move.opposite();
    }

    pub(super) fn king_pos(&self, color: Color) -> Position {
        match color {
            Color::Red => self.red_king_pos,
            Color::Black => self.black_king_pos,
        }
    }

    /// Returns the piece at `pos`, or `None` for an empty or out-of-bounds square.
    pub fn get_piece_at(&self, pos: Position) -> Option<Piece> {
        *self.squares.get(pos.y as usize)?.get(pos.x as usize)?
    }

    /// 返回按 `[y][x]` 排列的棋子索引棋盘，黑方底线为 `y = 0`，空格为 `0`。
    pub fn get_piece_index_board(&self) -> PieceIndexBoard {
        self.squares
            .map(|row| row.map(|square| square.map_or(0, |piece| piece.to_index())))
    }

    pub(super) fn is_pos_empty(&self, pos: Position) -> bool {
        self.get_piece_at(pos).is_none()
    }

    fn place_piece_at(&mut self, pos: Position, piece: Piece) {
        self.squares[pos.y as usize][pos.x as usize] = Some(piece);
        self.piece_pos_map.insert(piece, pos);
        self.zobrist_hash ^= self.zobrist_table.get_piece_hash(piece, pos);
        if piece.is_king() {
            match piece.color() {
                Color::Red => self.red_king_pos = pos,
                Color::Black => self.black_king_pos = pos,
            }
        }
    }

    fn remove_piece_at(&mut self, pos: Position, piece: Piece) {
        self.squares[pos.y as usize][pos.x as usize] = None;
        self.zobrist_hash ^= self.zobrist_table.get_piece_hash(piece, pos);
        self.piece_pos_map.remove(&piece);
    }

    /// 统计两个坐标之间（不含端点）的棋子数量。
    /// 两点必须在同一行或同一列，否则返回 None。
    pub(super) fn count_pieces_between(&self, a: Position, b: Position) -> Option<u8> {
        if a.x == b.x {
            let min_y = a.y.min(b.y) + 1;
            let max_y = a.y.max(b.y);
            let mut count = 0u8;
            for y in min_y..max_y {
                if !self.is_pos_empty(Position::new(a.x, y)) {
                    count += 1;
                }
            }
            Some(count)
        } else if a.y == b.y {
            let min_x = a.x.min(b.x) + 1;
            let max_x = a.x.max(b.x);
            let mut count = 0u8;
            for x in min_x..max_x {
                if !self.is_pos_empty(Position::new(x, a.y)) {
                    count += 1;
                }
            }
            Some(count)
        } else {
            None
        }
    }

    /// 获取指定颜色方的所有棋子及其位置。
    pub(super) fn pieces_of(&self, color: Color) -> Vec<(Piece, Position)> {
        self.pieces()
            .filter(|(piece, _)| piece.color() == color)
            .collect()
    }

    pub(super) fn pieces(&self) -> impl Iterator<Item = (Piece, Position)> + '_ {
        self.piece_pos_map.iter().map(|(&piece, &pos)| (piece, pos))
    }

    /// 盘上只有将帅、仕士和相象。
    pub fn has_only_defensive_material(&self) -> bool {
        self.pieces().all(|(piece, _)| {
            matches!(
                piece.kind(),
                PieceKind::King | PieceKind::Advisor | PieceKind::Elephant
            )
        })
    }

    pub fn side_to_move(&self) -> Color {
        self.side_to_move
    }

    pub fn no_capture_plies(&self) -> u32 {
        self.no_capture_plies
    }

    pub fn fullmove_number(&self) -> u32 {
        self.fullmove_number
    }

    pub fn zobrist_hash(&self) -> u64 {
        self.zobrist_hash
    }
}

pub(super) fn in_board(pos: Position) -> bool {
    pos.x >= 0 && (pos.x as i32) < BOARD_WIDTH && pos.y >= 0 && (pos.y as i32) < BOARD_HEIGHT
}

pub(super) fn in_palace(color: Color, pos: Position) -> bool {
    if pos.x < 3 || pos.x > 5 {
        return false;
    }
    match color {
        Color::Red => (7..=9).contains(&pos.y),
        Color::Black => (0..=2).contains(&pos.y),
    }
}

pub(super) fn crossed_river(color: Color, y: i8) -> bool {
    match color {
        Color::Red => y <= 4,
        Color::Black => y >= 5,
    }
}
