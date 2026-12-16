use std::collections::HashSet;

use crate::constants::{MAX_TOTAL_PLIES, NO_CAPTURE_DRAW_PLIES};

use super::board::{crossed_river, Board, Move, MoveInfo, Position};
use super::legal_moves::{attackers_of, has_legal_move, is_in_check};
use super::piece::{Color, Piece, PieceKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameStatusReason {
    Checkmate,            // 将杀
    Stalemate,            // 困毙（无合法走法）
    PerpetualCheck,       // 长将
    PerpetualChase,       // 长捉
    MutualPerpetual,      // 双方犯规相同，或者双方都不犯规
    InsufficientMaterial, // 只剩将帅、仕士和相象
    MaxNonCapture,        // 连续未吃子回合数达到上限
    MaxMoves,             // 总步数达到上限
}

impl GameStatusReason {
    pub fn as_str(self) -> &'static str {
        match self {
            GameStatusReason::Checkmate => "checkmate",
            GameStatusReason::Stalemate => "stalemate",
            GameStatusReason::PerpetualCheck => "perpetual_check",
            GameStatusReason::PerpetualChase => "perpetual_chase",
            GameStatusReason::MutualPerpetual => "mutual_perpetual",
            GameStatusReason::InsufficientMaterial => "insufficient_material",
            GameStatusReason::MaxNonCapture => "max_non_capture",
            GameStatusReason::MaxMoves => "max_moves",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GameStatus {
    reason: Option<GameStatusReason>,
    winner: Option<Color>,
}

impl GameStatus {
    pub fn is_terminal(&self) -> bool {
        self.reason.is_some()
    }

    pub fn reason(&self) -> Option<GameStatusReason> {
        self.reason
    }

    pub fn winner(&self) -> Option<Color> {
        self.winner
    }

    pub(super) fn ongoing() -> GameStatus {
        GameStatus {
            reason: None,
            winner: None,
        }
    }

    fn terminal(reason: GameStatusReason, winner: Option<Color>) -> GameStatus {
        GameStatus {
            reason: Some(reason),
            winner,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ByColor<T> {
    red: T,
    black: T,
}

impl<T> ByColor<T> {
    fn new(red: T, black: T) -> Self {
        ByColor { red, black }
    }

    fn get(&self, color: Color) -> &T {
        match color {
            Color::Red => &self.red,
            Color::Black => &self.black,
        }
    }

    fn get_mut(&mut self, color: Color) -> &mut T {
        match color {
            Color::Red => &mut self.red,
            Color::Black => &mut self.black,
        }
    }
}

pub(super) fn adjudicate(
    board: &mut Board,
    occurrence_indices: &[usize],
    move_history: &[MoveInfo],
) -> GameStatus {
    let side = board.side_to_move();
    if !has_legal_move(board, side) {
        let reason = if is_in_check(board, side) {
            GameStatusReason::Checkmate
        } else {
            GameStatusReason::Stalemate
        };
        return GameStatus::terminal(reason, Some(side.opposite()));
    }

    if board.has_only_defensive_material() {
        return GameStatus::terminal(GameStatusReason::InsufficientMaterial, None);
    }

    if occurrence_indices.len() >= 3 {
        // 回看从首次出现到第三次出现之间的所有实际落子。
        let first = occurrence_indices[0];
        let current = occurrence_indices[occurrence_indices.len() - 1];
        return adjudicate_cycle(board.clone(), &move_history[first..current]);
    }

    if board.no_capture_plies() >= NO_CAPTURE_DRAW_PLIES {
        return GameStatus::terminal(GameStatusReason::MaxNonCapture, None);
    }

    let completed_rounds = board.fullmove_number().saturating_sub(1);
    let total_plies = completed_rounds
        .saturating_mul(2)
        .saturating_add(u16::from(side == Color::Black));
    if total_plies >= MAX_TOTAL_PLIES {
        return GameStatus::terminal(GameStatusReason::MaxMoves, None);
    }

    GameStatus::ongoing()
}

fn adjudicate_cycle(board: Board, moves: &[MoveInfo]) -> GameStatus {
    let violations = analyze_cycle(board, moves);
    match (violations.red, violations.black) {
        (Some(reason), None) => GameStatus::terminal(reason, Some(Color::Black)),
        (None, Some(reason)) => GameStatus::terminal(reason, Some(Color::Red)),
        _ => GameStatus::terminal(GameStatusReason::MutualPerpetual, None),
    }
}

struct PositionChases {
    side_to_move: Color,
    victims: HashSet<Piece>,
}

/// 分析双方棋子在同一盘面中受到的有效捉击。
fn attack_analysis(board: &mut Board) -> HashSet<Piece> {
    // 查询合法攻击会试走棋盘，先取出候选棋子及其位置。
    let victim_pieces: Vec<_> = board
        .pieces()
        .filter(|(piece, pos)| {
            !piece.is_king()
                && (piece.kind() != PieceKind::Pawn || crossed_river(piece.color(), pos.y()))
        })
        .collect();
    let mut victims = HashSet::new();
    for (victim, to) in victim_pieces {
        let attackers = attackers_of(board, to, victim.color().opposite());
        if attackers
            .into_iter()
            .any(|(attacker, from)| is_valid_chase(board, attacker, from, victim, to))
        {
            victims.insert(victim);
        }
    }

    victims
}

/// 保护根：模拟 attacker 吃掉 victim 后，victim 方是否有子能合法反吃 attacker
fn victim_has_true_root(
    board: &mut Board,
    attacker_pos: Position,
    victim_pos: Position,
    victim_color: Color,
) -> bool {
    let mv = Move::new(attacker_pos, victim_pos);
    let move_info = board.make_move(mv);
    let has_protector = !attackers_of(board, victim_pos, victim_color).is_empty();
    board.undo_move(&move_info);
    has_protector
}

/// 按 ComputerRule 判断一个合法吃子威胁是否构成捉。
fn is_valid_chase(
    board: &mut Board,
    attacker: Piece,
    from: Position,
    victim: Piece,
    to: Position,
) -> bool {
    use PieceKind::*;

    match (attacker.kind(), victim.kind()) {
        (King | Pawn, _) => return false,
        // 指定的棋种组合即使有真根也算捉。
        (Horse | Cannon, Rook) | (Advisor | Elephant, Horse | Cannon | Rook) => return true,
        _ => {}
    }

    if victim_has_true_root(board, from, to, victim.color()) {
        return false;
    }

    // 同类互吃要求被攻击子本身能合法吃掉原位的攻击子。
    attacker.kind() != victim.kind()
        || !attackers_of(board, from, victim.color())
            .into_iter()
            .any(|(recapturer, _)| recapturer == victim)
}

/// 从最新局面向前配对，检查同一枚棋子是否在每一着后被捉、在该着之前已逃捉。
fn is_perpetual_chase(positions: &[PositionChases]) -> ByColor<bool> {
    let mut turns = ByColor::new(Vec::new(), Vec::new());
    for pair in positions.windows(2) {
        let after = &pair[0];
        let before = &pair[1];
        turns
            .get_mut(after.side_to_move.opposite())
            .push((&after.victims, &before.victims));
    }

    let mut perpetual_chase = ByColor::new(false, false);
    for color in Color::all() {
        let moves = turns.get(color);
        let Some((&(after, before), remaining)) = moves.split_first() else {
            continue;
        };

        *perpetual_chase.get_mut(color) = after.difference(before).any(|piece| {
            piece.color() != color
                && remaining
                    .iter()
                    .all(|(after, before)| after.contains(piece) && !before.contains(piece))
        });
    }
    perpetual_chase
}

/// 分析循环中双方的犯规情况，返回每方的犯规类型。
/// board 为最新局面（取所有权），cycle_move_infos 按时间正序排列，
/// 函数内部从最新局面逐步 undo 回退分析。
/// 长捉还需要首次出现的局面作为第一着的走前参照。
fn analyze_cycle(
    mut board: Board,
    cycle_move_infos: &[MoveInfo],
) -> ByColor<Option<GameStatusReason>> {
    let mut all_check = ByColor::new(true, true);
    let mut has_check = false;
    let mut positions = Vec::new();

    for move_info in cycle_move_infos.iter().rev() {
        let victim_color = board.side_to_move();
        let attacker_color = victim_color.opposite();

        let check = is_in_check(&board, victim_color);
        *all_check.get_mut(attacker_color) &= check;
        has_check |= check;

        // 一旦遇到将军，整段循环只需继续累计长将信息。
        if !has_check {
            positions.push(PositionChases {
                side_to_move: victim_color,
                victims: attack_analysis(&mut board),
            });
        }
        board.undo_move(move_info);
    }

    let (violations, reason) = if has_check {
        (all_check, GameStatusReason::PerpetualCheck)
    } else {
        positions.push(PositionChases {
            side_to_move: board.side_to_move(),
            victims: attack_analysis(&mut board),
        });
        (
            is_perpetual_chase(&positions),
            GameStatusReason::PerpetualChase,
        )
    };

    ByColor::new(
        violations.red.then_some(reason),
        violations.black.then_some(reason),
    )
}
