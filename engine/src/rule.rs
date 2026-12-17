mod board;
mod fen;
mod game;
mod judge;
mod legal_moves;
mod movegen;
mod piece;
mod zobrist;

pub use board::{Board, Move, PieceIndexBoard, Square};
pub use game::{ChessGame, MoveError};
pub use judge::{GameStatus, GameStatusReason};
pub use legal_moves::MoveValidationReason;
pub use piece::{Color, Piece, PieceKind};

#[cfg(test)]
mod tests;
