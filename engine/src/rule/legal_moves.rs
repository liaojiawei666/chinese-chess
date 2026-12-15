use super::board::{in_board, Board, Move, Position};
use super::piece::{is_attacked, pseudo_attackers_of, pseudo_moves_for_piece, Color, Piece};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoveValidationReason {
    OutsideBoard,
    NoPiece,
    WrongSide,
    CaptureOwnPiece,
    InvalidPieceMove,
    KingsFace,
    LeavesKingInCheck,
}

impl MoveValidationReason {
    pub fn as_str(self) -> &'static str {
        match self {
            MoveValidationReason::OutsideBoard => "outside_board",
            MoveValidationReason::NoPiece => "no_piece",
            MoveValidationReason::WrongSide => "wrong_side",
            MoveValidationReason::CaptureOwnPiece => "capture_own_piece",
            MoveValidationReason::InvalidPieceMove => "invalid_piece_move",
            MoveValidationReason::KingsFace => "kings_face",
            MoveValidationReason::LeavesKingInCheck => "leaves_king_in_check",
        }
    }
}

/// 从 target_pos 反向查找 attacker_color 方所有能合法攻击该格的棋子。
/// 返回 (棋子, 棋子位置) 列表。合法性指吃子后不会让攻击方自己的将帅被将。
pub(super) fn attackers_of(
    board: &mut Board,
    target_pos: Position,
    attacker_color: Color,
) -> Vec<(Piece, Position)> {
    let candidates = pseudo_attackers_of(board, target_pos, attacker_color);
    let mut result = Vec::new();
    for (piece, pos) in candidates {
        let mv = Move::new(pos, target_pos);
        if check_after_move(board, mv, attacker_color).is_ok() {
            result.push((piece, pos));
        }
    }
    result
}

/// 校验当前行棋方的一步棋，试走完成后恢复棋盘。
pub(super) fn validate_move(board: &mut Board, mv: Move) -> Result<(), MoveValidationReason> {
    if !in_board(mv.from()) || !in_board(mv.to()) {
        return Err(MoveValidationReason::OutsideBoard);
    }
    let piece = board
        .get_piece_at(mv.from())
        .ok_or(MoveValidationReason::NoPiece)?;
    let side = board.side_to_move();
    if piece.color() != side {
        return Err(MoveValidationReason::WrongSide);
    }
    if board
        .get_piece_at(mv.to())
        .is_some_and(|target| target.color() == side)
    {
        return Err(MoveValidationReason::CaptureOwnPiece);
    }
    if !pseudo_moves_for_piece(board, mv.from(), piece).contains(&mv) {
        return Err(MoveValidationReason::InvalidPieceMove);
    }
    check_after_move(board, mv, side)
}

pub(super) fn has_legal_move(board: &mut Board, side: Color) -> bool {
    board
        .pieces_of(side)
        .into_iter()
        .any(|(piece, pos)| legal_moves_from(board, pos, piece).next().is_some())
}

pub(super) fn legal_moves(board: &mut Board, side: Color) -> Vec<Move> {
    let pieces = board.pieces_of(side);
    let mut moves = Vec::new();
    for (piece, pos) in pieces {
        moves.extend(legal_moves_from(board, pos, piece));
    }
    moves
}

pub(super) fn legal_moves_for_piece(board: &mut Board, pos: Position) -> Vec<Move> {
    let Some(piece) = board.get_piece_at(pos) else {
        return Vec::new();
    };
    legal_moves_from(board, pos, piece).collect()
}

fn legal_moves_from(
    board: &mut Board,
    pos: Position,
    piece: Piece,
) -> impl Iterator<Item = Move> + '_ {
    pseudo_moves_for_piece(board, pos, piece)
        .into_iter()
        .filter(move |&mv| check_after_move(board, mv, piece.color()).is_ok())
}

/// 判断 color 方是否被将军（含飞将检测）。
pub(super) fn is_in_check(board: &Board, color: Color) -> bool {
    king_safety(board, color).is_err()
}

fn check_after_move(board: &mut Board, mv: Move, color: Color) -> Result<(), MoveValidationReason> {
    let move_info = board.make_move(mv);
    let result = king_safety(board, color);
    board.undo_move(&move_info);
    result
}

fn king_safety(board: &Board, color: Color) -> Result<(), MoveValidationReason> {
    let king_pos = board.king_pos(color);
    let enemy = color.opposite();
    let enemy_king_pos = board.king_pos(enemy);
    if board.count_pieces_between(king_pos, enemy_king_pos) == Some(0) {
        return Err(MoveValidationReason::KingsFace);
    }
    if is_attacked(board, king_pos, enemy) {
        return Err(MoveValidationReason::LeavesKingInCheck);
    }
    Ok(())
}
