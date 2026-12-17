#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PieceKind {
    King = 1,
    Advisor = 2,
    Elephant = 3,
    Horse = 4,
    Rook = 5,
    Cannon = 6,
    Pawn = 7,
}

/// 棋子编码索引：红方 1..=7（即 `PieceKind`），黑方 8..=14（即 `7 + PieceKind`）。
pub type PieceIndex = u8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Color {
    Red,
    Black,
}

impl Color {
    pub const fn all() -> [Color; 2] {
        [Color::Red, Color::Black]
    }

    pub fn opposite(self) -> Color {
        match self {
            Color::Red => Color::Black,
            Color::Black => Color::Red,
        }
    }

    pub(super) const fn index(self) -> usize {
        match self {
            Color::Red => 0,
            Color::Black => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Piece {
    piece_id: u8,
    color: Color,
    kind: PieceKind,
}

impl Piece {
    pub(super) fn new(piece_id: u8, color: Color, kind: PieceKind) -> Self {
        Self {
            piece_id,
            color,
            kind,
        }
    }

    pub fn color(self) -> Color {
        self.color
    }

    pub(super) fn slot(self) -> usize {
        self.piece_id as usize
    }

    pub fn kind(self) -> PieceKind {
        self.kind
    }

    pub fn is_king(&self) -> bool {
        self.kind == PieceKind::King
    }

    pub fn to_index(&self) -> PieceIndex {
        match self.color {
            Color::Red => self.kind as u8,
            Color::Black => self.kind as u8 + 7,
        }
    }
}
