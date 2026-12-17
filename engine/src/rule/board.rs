use crate::constants::{ACTION_SPACE_SIZE, BOARD_HEIGHT, BOARD_WIDTH, SQUARE_COUNT};

use super::piece::{Color, Piece, PieceIndex, PieceKind};
use super::zobrist::ZobristTable;

pub(super) type Squares<T> = [[T; BOARD_WIDTH as usize]; BOARD_HEIGHT as usize];

pub type PieceIndexBoard = Squares<PieceIndex>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Board {
    /// 棋盘格按 `squares[y][x]` 存放，黑方底线为 `y = 0`，空格为 `None`。
    squares: Squares<Option<Piece>>,
    /// 当前在盘棋子的位置索引，按红黑分槽存放，用于直接枚举走法。
    pieces_by_color: [[Option<(Piece, Square)>; 16]; 2],
    /// 红黑双方将/帅的位置缓存，按 `Color::index()` 索引。
    king_pos: [Square; 2],
    /// 下一着由哪一方走。
    side_to_move: Color,
    /// 当前局面哈希，由棋子的颜色、种类、位置及行棋方决定，用于识别重复局面。
    zobrist_hash: u64,
    /// 连续未吃子的着数，每方走一着加一，吃子时清零。
    no_capture_plies: u8,
    /// 完整回合编号，标准开局从一开始，黑方走完一着后加一。
    fullmove_number: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Square {
    x: i8,
    y: i8,
}

impl Square {
    pub fn new(x: i8, y: i8) -> Square {
        Square { x, y }
    }
    pub fn x(self) -> i8 {
        self.x
    }

    pub fn y(self) -> i8 {
        self.y
    }

    pub(super) fn add(&self, x: i8, y: i8) -> Square {
        Square {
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
    from: Square,
    to: Square,
}

impl std::fmt::Display for Move {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let bytes = self.uci_bytes();
        f.write_str(std::str::from_utf8(&bytes).expect("UCI moves are ASCII"))
    }
}

impl Move {
    /// UCI 从红方底线向上数行，棋盘坐标从黑方底线向下数行。
    pub(crate) fn uci_bytes(self) -> [u8; 4] {
        [
            b'a' + self.from.x() as u8,
            b'9' - self.from.y() as u8,
            b'a' + self.to.x() as u8,
            b'9' - self.to.y() as u8,
        ]
    }

    pub fn new(from: Square, to: Square) -> Move {
        Move { from, to }
    }

    /// 用固定棋盘坐标解码动作编号，编号越界时返回 `None`。
    pub fn from_action(action: u16) -> Option<Self> {
        if usize::from(action) >= ACTION_SPACE_SIZE {
            return None;
        }
        let action = i32::from(action);
        let position =
            |square: i32| Square::new((square % BOARD_WIDTH) as i8, (square / BOARD_WIDTH) as i8);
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

    pub fn from(self) -> Square {
        self.from
    }

    pub fn to(self) -> Square {
        self.to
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
    before_no_capture_plies: u8,
    /// 这一着走之前的完整回合编号，悔棋时恢复。
    before_fullmove_number: u16,
}

impl MoveInfo {
    pub(super) fn mv(&self) -> Move {
        self.mv
    }

    pub(super) fn move_and_capture(&self) -> (Move, Option<Piece>) {
        (self.mv, self.target_piece)
    }
}

impl Board {
    pub(super) fn from_parts(
        squares: Squares<Option<Piece>>,
        side_to_move: Color,
        no_capture_plies: u8,
        fullmove_number: u16,
    ) -> Self {
        let mut pieces_by_color = [[None; 16]; 2];
        let mut king_pos = [Square::new(0, 0); 2];
        let zobrist_table = ZobristTable::get();
        let mut zobrist_hash: u64 = 0;

        for y in 0..BOARD_HEIGHT as usize {
            for x in 0..BOARD_WIDTH as usize {
                if let Some(piece) = squares[y][x] {
                    let pos = Square::new(x as i8, y as i8);
                    pieces_by_color[piece.color().index()][piece.slot()] = Some((piece, pos));
                    zobrist_hash ^= zobrist_table.get_piece_hash(piece, pos);
                    if piece.is_king() {
                        king_pos[piece.color().index()] = pos;
                    }
                }
            }
        }

        if side_to_move == Color::Black {
            zobrist_hash ^= zobrist_table.get_side_to_move_hash();
        }

        Self {
            squares,
            pieces_by_color,
            king_pos,
            side_to_move,
            zobrist_hash,
            no_capture_plies,
            fullmove_number,
        }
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
        self.zobrist_hash ^= ZobristTable::get().get_side_to_move_hash();
        self.side_to_move = self.side_to_move.opposite();
    }

    pub(super) fn king_pos(&self, color: Color) -> Square {
        self.king_pos[color.index()]
    }

    /// Returns the piece at `pos`, or `None` for an empty or out-of-bounds square.
    pub fn get_piece_at(&self, pos: Square) -> Option<Piece> {
        *self.squares.get(pos.y as usize)?.get(pos.x as usize)?
    }

    /// 返回按 `[y][x]` 排列的棋子索引棋盘，黑方底线为 `y = 0`，空格为 `0`。
    pub fn get_piece_index_board(&self) -> PieceIndexBoard {
        self.squares
            .map(|row| row.map(|square| square.map_or(0, |piece| piece.to_index())))
    }

    pub(super) fn is_pos_empty(&self, pos: Square) -> bool {
        self.get_piece_at(pos).is_none()
    }

    fn place_piece_at(&mut self, pos: Square, piece: Piece) {
        self.squares[pos.y as usize][pos.x as usize] = Some(piece);
        self.pieces_by_color[piece.color().index()][piece.slot()] = Some((piece, pos));
        self.zobrist_hash ^= ZobristTable::get().get_piece_hash(piece, pos);
        if piece.is_king() {
            self.king_pos[piece.color().index()] = pos;
        }
    }

    fn remove_piece_at(&mut self, pos: Square, piece: Piece) {
        self.squares[pos.y as usize][pos.x as usize] = None;
        self.zobrist_hash ^= ZobristTable::get().get_piece_hash(piece, pos);
        self.pieces_by_color[piece.color().index()][piece.slot()] = None;
    }

    /// 统计两个坐标之间（不含端点）的棋子数量。
    /// 两点必须在同一行或同一列，否则返回 None。
    pub(super) fn count_pieces_between(&self, a: Square, b: Square) -> Option<u8> {
        if a.x == b.x {
            let min_y = a.y.min(b.y) + 1;
            let max_y = a.y.max(b.y);
            let mut count = 0u8;
            for y in min_y..max_y {
                if !self.is_pos_empty(Square::new(a.x, y)) {
                    count += 1;
                }
            }
            Some(count)
        } else if a.y == b.y {
            let min_x = a.x.min(b.x) + 1;
            let max_x = a.x.max(b.x);
            let mut count = 0u8;
            for x in min_x..max_x {
                if !self.is_pos_empty(Square::new(x, a.y)) {
                    count += 1;
                }
            }
            Some(count)
        } else {
            None
        }
    }

    /// 获取指定颜色方的所有棋子及其位置。
    pub(super) fn pieces_of(&self, color: Color) -> impl Iterator<Item = (Piece, Square)> + use<> {
        self.pieces_by_color[color.index()].into_iter().flatten()
    }

    pub(super) fn pieces(&self) -> impl Iterator<Item = (Piece, Square)> + '_ {
        self.pieces_by_color
            .iter()
            .flat_map(|side| side.iter().flatten().copied())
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

    pub fn no_capture_plies(&self) -> u8 {
        self.no_capture_plies
    }

    pub fn fullmove_number(&self) -> u16 {
        self.fullmove_number
    }

    pub fn zobrist_hash(&self) -> u64 {
        self.zobrist_hash
    }
}

pub(super) fn in_board(pos: Square) -> bool {
    pos.x >= 0 && (pos.x as i32) < BOARD_WIDTH && pos.y >= 0 && (pos.y as i32) < BOARD_HEIGHT
}

pub(super) fn in_palace(color: Color, pos: Square) -> bool {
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
