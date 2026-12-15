use super::board::{crossed_river, in_board, in_palace, Board, Move, Position};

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

pub type PieceIndex = u8; //红方1-7，即PieceKind，黑方8-14,即7+PieceKind

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

    pub fn kind(self) -> PieceKind {
        self.kind
    }

    pub fn is_same_kind_as(self, other: &Piece) -> bool {
        self.kind == other.kind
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

fn can_land(board: &Board, pos: Position, color: Color) -> bool {
    match board.get_piece_at(pos) {
        None => true,
        Some(piece) => piece.color != color,
    }
}

fn king_moves(board: &Board, source_pos: Position, piece: Piece) -> Vec<Move> {
    let mut moves = Vec::new();
    for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
        let target_pos = source_pos.add(dx, dy);
        if in_palace(piece.color, target_pos) && can_land(board, target_pos, piece.color) {
            moves.push(Move::new(source_pos, target_pos));
        }
    }
    moves
}

fn advisor_moves(board: &Board, source_pos: Position, piece: Piece) -> Vec<Move> {
    let mut moves = Vec::new();
    for (dx, dy) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let target_pos = source_pos.add(dx, dy);
        if in_palace(piece.color, target_pos) && can_land(board, target_pos, piece.color) {
            moves.push(Move::new(source_pos, target_pos));
        }
    }
    moves
}

fn elephant_moves(board: &Board, source_pos: Position, piece: Piece) -> Vec<Move> {
    let mut moves = Vec::new();
    for (dx, dy) in [(2, 2), (-2, 2), (2, -2), (-2, -2)] {
        let target_pos = source_pos.add(dx, dy);
        let eye_pos = source_pos.add(dx / 2, dy / 2);
        if in_board(target_pos)
            && board.is_pos_empty(eye_pos)
            && !crossed_river(piece.color, target_pos.y())
            && can_land(board, target_pos, piece.color)
        {
            moves.push(Move::new(source_pos, target_pos));
        }
    }
    moves
}

fn horse_moves(board: &Board, source_pos: Position, piece: Piece) -> Vec<Move> {
    let mut moves = Vec::new();
    const CANDIDATES: [(i8, i8, i8, i8); 8] = [
        (1, 2, 0, 1),
        (-1, 2, 0, 1),
        (1, -2, 0, -1),
        (-1, -2, 0, -1),
        (2, 1, 1, 0),
        (2, -1, 1, 0),
        (-2, 1, -1, 0),
        (-2, -1, -1, 0),
    ];
    for (dx, dy, leg_dx, leg_dy) in CANDIDATES {
        let target_pos = source_pos.add(dx, dy);
        let leg_pos = source_pos.add(leg_dx, leg_dy);
        if in_board(target_pos)
            && board.is_pos_empty(leg_pos)
            && can_land(board, target_pos, piece.color)
        {
            moves.push(Move::new(source_pos, target_pos));
        }
    }
    moves
}

fn rook_moves(board: &Board, source_pos: Position, piece: Piece) -> Vec<Move> {
    let mut moves = Vec::new();
    for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
        let mut target_pos = source_pos.add(dx, dy);
        while in_board(target_pos) {
            match board.get_piece_at(target_pos) {
                None => moves.push(Move::new(source_pos, target_pos)),
                Some(p) => {
                    if p.color != piece.color {
                        moves.push(Move::new(source_pos, target_pos));
                    }
                    break;
                }
            }
            target_pos = target_pos.add(dx, dy);
        }
    }
    moves
}

fn cannon_moves(board: &Board, source_pos: Position, piece: Piece) -> Vec<Move> {
    let mut moves = Vec::new();
    for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
        let mut seen_screen = false;
        let mut target_pos = source_pos.add(dx, dy);
        while in_board(target_pos) {
            if seen_screen {
                if let Some(p) = board.get_piece_at(target_pos) {
                    if p.color != piece.color {
                        moves.push(Move::new(source_pos, target_pos));
                    }
                    break;
                }
            } else {
                match board.get_piece_at(target_pos) {
                    None => moves.push(Move::new(source_pos, target_pos)),
                    Some(_) => seen_screen = true,
                }
            }
            target_pos = target_pos.add(dx, dy);
        }
    }
    moves
}

fn pawn_moves(board: &Board, source_pos: Position, piece: Piece) -> Vec<Move> {
    let mut directions: Vec<(i8, i8)> = if piece.color == Color::Red {
        vec![(0, -1)]
    } else {
        vec![(0, 1)]
    };
    if crossed_river(piece.color, source_pos.y()) {
        directions.push((-1, 0));
        directions.push((1, 0));
    }
    let mut moves = Vec::new();
    for (dx, dy) in directions {
        let target_pos = source_pos.add(dx, dy);
        if in_board(target_pos) && can_land(board, target_pos, piece.color) {
            moves.push(Move::new(source_pos, target_pos));
        }
    }
    moves
}

pub(super) fn pseudo_moves_for_piece(
    board: &Board,
    source_pos: Position,
    piece: Piece,
) -> Vec<Move> {
    match piece.kind {
        PieceKind::King => king_moves(board, source_pos, piece),
        PieceKind::Advisor => advisor_moves(board, source_pos, piece),
        PieceKind::Elephant => elephant_moves(board, source_pos, piece),
        PieceKind::Horse => horse_moves(board, source_pos, piece),
        PieceKind::Rook => rook_moves(board, source_pos, piece),
        PieceKind::Cannon => cannon_moves(board, source_pos, piece),
        PieceKind::Pawn => pawn_moves(board, source_pos, piece),
    }
}

/// 从 target_pos 反向查找 attacker_color 方所有伪合法攻击者（不检查是否送将）。
pub(super) fn pseudo_attackers_of(
    board: &Board,
    target_pos: Position,
    attacker_color: Color,
) -> Vec<(Piece, Position)> {
    let mut attackers = Vec::new();
    any_attacker(board, target_pos, attacker_color, |piece, pos| {
        attackers.push((piece, pos));
        false
    });
    attackers
}

/// 判断将帅安全时只需找到一个攻击者。将帅照面由 king_safety 单独处理。
pub(super) fn is_attacked(board: &Board, target_pos: Position, attacker_color: Color) -> bool {
    any_attacker(board, target_pos, attacker_color, |_, _| true)
}

/// 共用攻击规则，visit 返回 true 时停止查找。
fn any_attacker(
    board: &Board,
    target_pos: Position,
    attacker_color: Color,
    mut visit: impl FnMut(Piece, Position) -> bool,
) -> bool {
    // 将帅和士的目标格必须在己方九宫内。
    if in_palace(attacker_color, target_pos) {
        // 将帅：只看相邻一格，飞将在 is_in_check 中单独处理。
        let king_pos = board.king_pos(attacker_color);
        if king_pos.x().abs_diff(target_pos.x()) + king_pos.y().abs_diff(target_pos.y()) == 1 {
            let king: Piece = board.get_piece_at(king_pos).unwrap();
            if visit(king, king_pos) {
                return true;
            }
        }

        // 士：从目标格的四个斜方向找。
        for (dx, dy) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
            let advisor_pos = target_pos.add(dx, dy);
            if let Some(p) = board.get_piece_at(advisor_pos) {
                if p.color == attacker_color && p.kind == PieceKind::Advisor {
                    if visit(p, advisor_pos) {
                        return true;
                    }
                }
            }
        }
    }

    // 直线：车、炮（隔一子）
    for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
        let mut pos = target_pos.add(dx, dy);
        let mut screened = false;
        while in_board(pos) {
            if let Some(p) = board.get_piece_at(pos) {
                if !screened {
                    if p.color == attacker_color && p.kind == PieceKind::Rook {
                        if visit(p, pos) {
                            return true;
                        }
                    }
                    screened = true;
                } else {
                    if p.color == attacker_color && p.kind == PieceKind::Cannon {
                        if visit(p, pos) {
                            return true;
                        }
                    }
                    break;
                }
            }
            pos = pos.add(dx, dy);
        }
    }

    // 马：反推 8 个马位。注意蹩马腿的偏移是相对于马的位置（靠近目标格一侧）。
    const HORSE: [(i8, i8, i8, i8); 8] = [
        (1, 2, 0, 1),
        (-1, 2, 0, 1),
        (1, -2, 0, -1),
        (-1, -2, 0, -1),
        (2, 1, 1, 0),
        (2, -1, 1, 0),
        (-2, 1, -1, 0),
        (-2, -1, -1, 0),
    ];
    for (hx, hy, lx, ly) in HORSE {
        let horse_pos = target_pos.add(hx, hy);
        if let Some(p) = board.get_piece_at(horse_pos) {
            if p.color == attacker_color && p.kind == PieceKind::Horse {
                // 蹩马腿在马走向目标格的一侧，即相对于马位朝目标方向的一格。
                // 由于 horse_pos = target_pos + (hx, hy)，马走向目标的方向是 (-hx, -hy)，
                // 故马腿偏移需取反 (-lx, -ly)，否则会指向远离目标的格子并可能越界。
                let leg_pos = horse_pos.add(-lx, -ly);
                if board.is_pos_empty(leg_pos) {
                    if visit(p, horse_pos) {
                        return true;
                    }
                }
            }
        }
    }

    // 兵/卒：红兵往 y 减小方向走，所以从 target_pos 的 y+1 和左右可被红兵攻击；黑卒反之。
    let pawn_offsets: [(i8, i8); 3] = match attacker_color {
        Color::Red => [(0, 1), (-1, 0), (1, 0)],
        Color::Black => [(0, -1), (1, 0), (-1, 0)],
    };
    for (dx, dy) in pawn_offsets {
        let pawn_pos = target_pos.add(dx, dy);
        if let Some(p) = board.get_piece_at(pawn_pos) {
            if p.color == attacker_color && p.kind == PieceKind::Pawn {
                // 左右攻击要求兵已过河
                if dx != 0 && !crossed_river(attacker_color, pawn_pos.y()) {
                    continue;
                }
                if visit(p, pawn_pos) {
                    return true;
                }
            }
        }
    }

    // 象：只有目标格在己方半场，才需要反推象位。
    if !crossed_river(attacker_color, target_pos.y()) {
        for (dx, dy) in [(2, 2), (-2, 2), (2, -2), (-2, -2)] {
            let elephant_pos = target_pos.add(dx, dy);
            if let Some(p) = board.get_piece_at(elephant_pos) {
                if p.color == attacker_color && p.kind == PieceKind::Elephant {
                    let eye_pos = target_pos.add(dx / 2, dy / 2);
                    if board.is_pos_empty(eye_pos) {
                        if visit(p, elephant_pos) {
                            return true;
                        }
                    }
                }
            }
        }
    }

    false
}
