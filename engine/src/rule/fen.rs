use crate::constants::{BOARD_HEIGHT, BOARD_WIDTH};

use super::board::{Board, Squares};
use super::piece::{Color, Piece, PieceKind};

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

        let no_capture_plies = parts.get(4).map_or(Ok(0), |s| {
            s.parse::<u8>()
                .map_err(|_| format!("Invalid no_capture_plies: {s}"))
        })?;
        let fullmove_number = parts.get(5).map_or(Ok(1), |s| {
            s.parse::<u16>()
                .map_err(|_| format!("Invalid fullmove_number: {s}"))
        })?;

        Ok(Self::from_parts(
            squares,
            side_to_move,
            no_capture_plies,
            fullmove_number,
        ))
    }

    pub fn start_pos() -> Board {
        Board::from_fen("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1")
            .expect("start FEN is always valid")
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
                if x >= BOARD_WIDTH as usize {
                    return Err(format!("row {y} exceeds width {BOARD_WIDTH}"));
                }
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
