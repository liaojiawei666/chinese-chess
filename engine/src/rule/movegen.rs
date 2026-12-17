use std::ops::{ControlFlow, Deref};

use super::board::{Board, Move, Square, crossed_river, in_board, in_palace};
use super::piece::{Color, Piece, PieceKind};

const MAX_PSEUDO_MOVES_PER_PIECE: usize = 17;

const ORTHOGONAL_DIRS: [(i8, i8); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
const DIAGONAL_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const ELEPHANT_STEPS: [(i8, i8); 4] = [(2, 2), (-2, 2), (2, -2), (-2, -2)];

struct HorseStep {
    dx: i8,
    dy: i8,
    leg_dx: i8,
    leg_dy: i8,
}

/// 马的 8 个跳步偏移及对应的马腿偏移（均相对于马的位置）。
const HORSE_STEPS: [HorseStep; 8] = [
    HorseStep {
        dx: 1,
        dy: 2,
        leg_dx: 0,
        leg_dy: 1,
    },
    HorseStep {
        dx: -1,
        dy: 2,
        leg_dx: 0,
        leg_dy: 1,
    },
    HorseStep {
        dx: 1,
        dy: -2,
        leg_dx: 0,
        leg_dy: -1,
    },
    HorseStep {
        dx: -1,
        dy: -2,
        leg_dx: 0,
        leg_dy: -1,
    },
    HorseStep {
        dx: 2,
        dy: 1,
        leg_dx: 1,
        leg_dy: 0,
    },
    HorseStep {
        dx: 2,
        dy: -1,
        leg_dx: 1,
        leg_dy: 0,
    },
    HorseStep {
        dx: -2,
        dy: 1,
        leg_dx: -1,
        leg_dy: 0,
    },
    HorseStep {
        dx: -2,
        dy: -1,
        leg_dx: -1,
        leg_dy: 0,
    },
];

/// 单枚棋子的伪合法走法栈缓冲（车/炮在空盘最多 17 步），避免堆分配。
pub(super) struct PseudoMoves {
    items: [Move; MAX_PSEUDO_MOVES_PER_PIECE],
    len: usize,
}

impl PseudoMoves {
    fn new() -> Self {
        let dummy = Move::new(Square::new(0, 0), Square::new(0, 0));
        Self {
            items: [dummy; MAX_PSEUDO_MOVES_PER_PIECE],
            len: 0,
        }
    }

    fn push(&mut self, mv: Move) {
        self.items[self.len] = mv;
        self.len += 1;
    }
}

impl Deref for PseudoMoves {
    type Target = [Move];

    fn deref(&self) -> &Self::Target {
        &self.items[..self.len]
    }
}

pub(super) struct PseudoMovesIter {
    items: [Move; MAX_PSEUDO_MOVES_PER_PIECE],
    len: usize,
    index: usize,
}

impl Iterator for PseudoMovesIter {
    type Item = Move;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index < self.len {
            let mv = self.items[self.index];
            self.index += 1;
            Some(mv)
        } else {
            None
        }
    }
}

impl IntoIterator for PseudoMoves {
    type Item = Move;
    type IntoIter = PseudoMovesIter;

    fn into_iter(self) -> Self::IntoIter {
        PseudoMovesIter {
            items: self.items,
            len: self.len,
            index: 0,
        }
    }
}

fn can_land(board: &Board, pos: Square, color: Color) -> bool {
    match board.get_piece_at(pos) {
        None => true,
        Some(piece) => piece.color() != color,
    }
}

fn king_moves(board: &Board, source_pos: Square, piece: Piece) -> PseudoMoves {
    let mut moves = PseudoMoves::new();
    for (dx, dy) in ORTHOGONAL_DIRS {
        let target_pos = source_pos.add(dx, dy);
        if in_palace(piece.color(), target_pos) && can_land(board, target_pos, piece.color()) {
            moves.push(Move::new(source_pos, target_pos));
        }
    }
    moves
}

fn advisor_moves(board: &Board, source_pos: Square, piece: Piece) -> PseudoMoves {
    let mut moves = PseudoMoves::new();
    for (dx, dy) in DIAGONAL_DIRS {
        let target_pos = source_pos.add(dx, dy);
        if in_palace(piece.color(), target_pos) && can_land(board, target_pos, piece.color()) {
            moves.push(Move::new(source_pos, target_pos));
        }
    }
    moves
}

fn elephant_moves(board: &Board, source_pos: Square, piece: Piece) -> PseudoMoves {
    let mut moves = PseudoMoves::new();
    for (dx, dy) in ELEPHANT_STEPS {
        let target_pos = source_pos.add(dx, dy);
        let eye_pos = source_pos.add(dx / 2, dy / 2);
        if in_board(target_pos)
            && board.is_pos_empty(eye_pos)
            && !crossed_river(piece.color(), target_pos.y())
            && can_land(board, target_pos, piece.color())
        {
            moves.push(Move::new(source_pos, target_pos));
        }
    }
    moves
}

fn horse_moves(board: &Board, source_pos: Square, piece: Piece) -> PseudoMoves {
    let mut moves = PseudoMoves::new();
    for step in HORSE_STEPS {
        let target_pos = source_pos.add(step.dx, step.dy);
        let leg_pos = source_pos.add(step.leg_dx, step.leg_dy);
        if in_board(target_pos)
            && board.is_pos_empty(leg_pos)
            && can_land(board, target_pos, piece.color())
        {
            moves.push(Move::new(source_pos, target_pos));
        }
    }
    moves
}

fn rook_moves(board: &Board, source_pos: Square, piece: Piece) -> PseudoMoves {
    let mut moves = PseudoMoves::new();
    for (dx, dy) in ORTHOGONAL_DIRS {
        let mut target_pos = source_pos.add(dx, dy);
        while in_board(target_pos) {
            match board.get_piece_at(target_pos) {
                None => moves.push(Move::new(source_pos, target_pos)),
                Some(p) => {
                    if p.color() != piece.color() {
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

fn cannon_moves(board: &Board, source_pos: Square, piece: Piece) -> PseudoMoves {
    let mut moves = PseudoMoves::new();
    for (dx, dy) in ORTHOGONAL_DIRS {
        let mut seen_screen = false;
        let mut target_pos = source_pos.add(dx, dy);
        while in_board(target_pos) {
            if seen_screen {
                if let Some(p) = board.get_piece_at(target_pos) {
                    if p.color() != piece.color() {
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

fn pawn_moves(board: &Board, source_pos: Square, piece: Piece) -> PseudoMoves {
    let forward = if piece.color() == Color::Red {
        (0, -1)
    } else {
        (0, 1)
    };
    let mut moves = PseudoMoves::new();
    let mut push_dir = |dx: i8, dy: i8| {
        let target_pos = source_pos.add(dx, dy);
        if in_board(target_pos) && can_land(board, target_pos, piece.color()) {
            moves.push(Move::new(source_pos, target_pos));
        }
    };
    push_dir(forward.0, forward.1);
    if crossed_river(piece.color(), source_pos.y()) {
        push_dir(-1, 0);
        push_dir(1, 0);
    }
    moves
}

pub(super) fn pseudo_moves_for_piece(
    board: &Board,
    source_pos: Square,
    piece: Piece,
) -> PseudoMoves {
    match piece.kind() {
        PieceKind::King => king_moves(board, source_pos, piece),
        PieceKind::Advisor => advisor_moves(board, source_pos, piece),
        PieceKind::Elephant => elephant_moves(board, source_pos, piece),
        PieceKind::Horse => horse_moves(board, source_pos, piece),
        PieceKind::Rook => rook_moves(board, source_pos, piece),
        PieceKind::Cannon => cannon_moves(board, source_pos, piece),
        PieceKind::Pawn => pawn_moves(board, source_pos, piece),
    }
}

/// 检查 `attacker_color` 方是否存在至少一枚伪合法攻击 `target_pos` 的棋子（不检查送将）。
pub(super) fn has_pseudo_attacker(
    board: &Board,
    target_pos: Square,
    attacker_color: Color,
) -> bool {
    visit_pseudo_attackers(board, target_pos, attacker_color, |_, _| {
        ControlFlow::Break(())
    })
    .is_break()
}

/// 从 `target_pos` 反向收集 `attacker_color` 方所有伪合法攻击者（不检查是否送将）。
pub(super) fn pseudo_attackers_of(
    board: &Board,
    target_pos: Square,
    attacker_color: Color,
) -> Vec<(Piece, Square)> {
    let mut attackers = Vec::new();
    let _ = visit_pseudo_attackers(board, target_pos, attacker_color, |piece, pos| {
        attackers.push((piece, pos));
        ControlFlow::Continue(())
    });
    attackers
}

/// 从 `target_pos` 反向遍历 `attacker_color` 方所有伪合法攻击者（不检查是否送将）。
/// 回调返回 `ControlFlow::Break(())` 时立即提前停止。
fn visit_pseudo_attackers(
    board: &Board,
    target_pos: Square,
    attacker_color: Color,
    mut visit: impl FnMut(Piece, Square) -> ControlFlow<()>,
) -> ControlFlow<()> {
    // 将帅和士的目标格必须在己方九宫内。
    if in_palace(attacker_color, target_pos) {
        // 将帅：只看相邻一格，飞将在 king_safety 中单独处理。
        let king_pos = board.king_pos(attacker_color);
        if king_pos.x().abs_diff(target_pos.x()) + king_pos.y().abs_diff(target_pos.y()) == 1 {
            let king = board.get_piece_at(king_pos).unwrap();
            visit(king, king_pos)?;
        }

        // 士：从目标格的四个斜方向找。
        for (dx, dy) in DIAGONAL_DIRS {
            let advisor_pos = target_pos.add(dx, dy);
            if let Some(piece) = board.get_piece_at(advisor_pos)
                && piece.color() == attacker_color
                && piece.kind() == PieceKind::Advisor
            {
                visit(piece, advisor_pos)?;
            }
        }
    }

    // 直线：车、炮（隔一子）。
    for (dx, dy) in ORTHOGONAL_DIRS {
        let mut pos = target_pos.add(dx, dy);
        let mut screened = false;
        while in_board(pos) {
            if let Some(piece) = board.get_piece_at(pos) {
                if !screened {
                    if piece.color() == attacker_color && piece.kind() == PieceKind::Rook {
                        visit(piece, pos)?;
                    }
                    screened = true;
                } else {
                    if piece.color() == attacker_color && piece.kind() == PieceKind::Cannon {
                        visit(piece, pos)?;
                    }
                    break;
                }
            }
            pos = pos.add(dx, dy);
        }
    }

    // 马：若马从 horse_pos 按 step 跳到 target_pos，则 horse_pos = target_pos - (dx, dy)，
    // 蹩马腿位置仍是相对于 horse_pos 的 (leg_dx, leg_dy)。
    for step in HORSE_STEPS {
        let horse_pos = target_pos.add(-step.dx, -step.dy);
        if let Some(piece) = board.get_piece_at(horse_pos)
            && piece.color() == attacker_color
            && piece.kind() == PieceKind::Horse
        {
            let leg_pos = horse_pos.add(step.leg_dx, step.leg_dy);
            if board.is_pos_empty(leg_pos) {
                visit(piece, horse_pos)?;
            }
        }
    }

    // 兵/卒：红兵往 y 减小方向走，所以可从 target_pos 的 y+1 和左右发起攻击；黑卒反之。
    let pawn_offsets: [(i8, i8); 3] = match attacker_color {
        Color::Red => [(0, 1), (-1, 0), (1, 0)],
        Color::Black => [(0, -1), (1, 0), (-1, 0)],
    };
    for (dx, dy) in pawn_offsets {
        let pawn_pos = target_pos.add(dx, dy);
        if let Some(piece) = board.get_piece_at(pawn_pos)
            && piece.color() == attacker_color
            && piece.kind() == PieceKind::Pawn
        {
            // 左右攻击要求兵已过河。
            if dx != 0 && !crossed_river(attacker_color, pawn_pos.y()) {
                continue;
            }
            visit(piece, pawn_pos)?;
        }
    }

    // 象：只有目标格在己方半场，才需要反推象位。
    if !crossed_river(attacker_color, target_pos.y()) {
        for (dx, dy) in ELEPHANT_STEPS {
            let elephant_pos = target_pos.add(dx, dy);
            if let Some(piece) = board.get_piece_at(elephant_pos)
                && piece.color() == attacker_color
                && piece.kind() == PieceKind::Elephant
            {
                let eye_pos = target_pos.add(dx / 2, dy / 2);
                if board.is_pos_empty(eye_pos) {
                    visit(piece, elephant_pos)?;
                }
            }
        }
    }

    ControlFlow::Continue(())
}
