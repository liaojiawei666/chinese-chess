use std::collections::HashSet;

use crate::constants::{MAX_TOTAL_PLIES, NO_CAPTURE_DRAW_PLIES};

use super::board::{Board, Move, MoveInfo, Square, crossed_river};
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
pub enum GameStatus {
    Ongoing,
    Win {
        winner: Color,
        reason: GameStatusReason,
    },
    Draw {
        reason: GameStatusReason,
    },
}

impl GameStatus {
    pub fn is_terminal(self) -> bool {
        !matches!(self, GameStatus::Ongoing)
    }

    pub fn winner(self) -> Option<Color> {
        match self {
            GameStatus::Win { winner, .. } => Some(winner),
            GameStatus::Ongoing | GameStatus::Draw { .. } => None,
        }
    }

    pub fn reason(self) -> Option<GameStatusReason> {
        match self {
            GameStatus::Ongoing => None,
            GameStatus::Win { reason, .. } | GameStatus::Draw { reason } => Some(reason),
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
        return GameStatus::Win {
            winner: side.opposite(),
            reason,
        };
    }

    if board.has_only_defensive_material() {
        return GameStatus::Draw {
            reason: GameStatusReason::InsufficientMaterial,
        };
    }

    if occurrence_indices.len() >= 3 {
        // 回看从首次出现到第三次出现之间的所有实际落子。
        let first = occurrence_indices[0];
        let current = occurrence_indices[occurrence_indices.len() - 1];
        return adjudicate_cycle(board.clone(), &move_history[first..current]);
    }

    if board.no_capture_plies() >= NO_CAPTURE_DRAW_PLIES {
        return GameStatus::Draw {
            reason: GameStatusReason::MaxNonCapture,
        };
    }

    let completed_rounds = board.fullmove_number().saturating_sub(1);
    let total_plies = completed_rounds
        .saturating_mul(2)
        .saturating_add(u16::from(side == Color::Black));
    if total_plies >= MAX_TOTAL_PLIES {
        return GameStatus::Draw {
            reason: GameStatusReason::MaxMoves,
        };
    }

    GameStatus::Ongoing
}

fn adjudicate_cycle(board: Board, moves: &[MoveInfo]) -> GameStatus {
    let violations = analyze_cycle(board, moves);
    match (violations.red, violations.black) {
        (Some(reason), None) => GameStatus::Win {
            winner: Color::Black,
            reason,
        },
        (None, Some(reason)) => GameStatus::Win {
            winner: Color::Red,
            reason,
        },
        _ => GameStatus::Draw {
            reason: GameStatusReason::MutualPerpetual,
        },
    }
}

/// 记录单步走棋方以及该步走前、走后的被捉棋子集合。
struct TurnChases {
    mover: Color,
    before: HashSet<Piece>,
    after: HashSet<Piece>,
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

/// 保护根：模拟 attacker 吃掉 victim 后，victim 方是否有子能合法反吃 attacker。
fn victim_has_true_root(
    board: &mut Board,
    attacker_pos: Square,
    victim_pos: Square,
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
    from: Square,
    victim: Piece,
    to: Square,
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

/// 阶段一：沿循环逆序回退棋盘，检查是否存在将军以及各方是否步步将军。
/// 返回 `Some(all_check)` 表示循环内出现过将军；返回 `None` 表示全程无将军。
/// 无论返回值如何，返回时 `board` 均已回退到循环起点。
fn analyze_cycle_checks(board: &mut Board, cycle_moves: &[MoveInfo]) -> Option<ByColor<bool>> {
    let mut all_check = ByColor::new(true, true);
    let mut has_check = false;

    for move_info in cycle_moves.iter().rev() {
        let defender = board.side_to_move();
        let mover = defender.opposite();
        let gave_check = is_in_check(board, defender);

        *all_check.get_mut(mover) &= gave_check;
        has_check |= gave_check;
        board.undo_move(move_info);
    }

    has_check.then_some(all_check)
}

/// 阶段二：从循环起点正序重放每一步，记录每步的走棋方及走前、走后的捉子集合。
fn collect_turn_chases(board: &mut Board, cycle_moves: &[MoveInfo]) -> Vec<TurnChases> {
    let mut turns = Vec::with_capacity(cycle_moves.len());
    let mut before = attack_analysis(board);

    for move_info in cycle_moves {
        let mover = board.side_to_move();
        board.make_move(move_info.mv());
        let after = attack_analysis(board);
        turns.push(TurnChases {
            mover,
            before,
            after: after.clone(),
        });
        before = after;
    }

    turns
}

/// 检查 `color` 方是否在循环中每一步都对同一枚对方棋子形成“走前未被捉、走后被捉”的长捉。
fn is_perpetual_chase(turns: &[TurnChases], color: Color) -> bool {
    let mut color_turns = turns.iter().filter(|turn| turn.mover == color);
    let Some(first) = color_turns.next() else {
        return false;
    };
    let remaining: Vec<&TurnChases> = color_turns.collect();

    first.after.difference(&first.before).any(|piece| {
        piece.color() != color
            && remaining
                .iter()
                .all(|turn| turn.after.contains(piece) && !turn.before.contains(piece))
    })
}

/// 分析循环中双方的犯规情况，返回每方的犯规类型。
/// `board` 为最新局面（取所有权），`cycle_moves` 按时间正序排列。
fn analyze_cycle(mut board: Board, cycle_moves: &[MoveInfo]) -> ByColor<Option<GameStatusReason>> {
    if let Some(all_check) = analyze_cycle_checks(&mut board, cycle_moves) {
        return ByColor::new(
            all_check.red.then_some(GameStatusReason::PerpetualCheck),
            all_check.black.then_some(GameStatusReason::PerpetualCheck),
        );
    }

    let turns = collect_turn_chases(&mut board, cycle_moves);
    ByColor::new(
        is_perpetual_chase(&turns, Color::Red).then_some(GameStatusReason::PerpetualChase),
        is_perpetual_chase(&turns, Color::Black).then_some(GameStatusReason::PerpetualChase),
    )
}
