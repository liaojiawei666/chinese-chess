use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

use serde::{de::DeserializeOwned, Deserialize};

use crate::rule::{ChessGame, Color, GameStatus, Move, MoveError, Position};

#[derive(Deserialize)]
struct LegalMovesCase {
    title: String,
    fen: String,
    legal_moves: Vec<String>,
    #[serde(default)]
    illegal_moves: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct GameCase {
    title: String,
    fen: String,
    moves: Vec<String>,
    #[serde(deserialize_with = "Deserialize::deserialize")]
    winner: Option<String>,
    reason: Option<String>,
}

fn read_cases<T: DeserializeOwned>(file: &str) -> Vec<T> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
    let json = fs::read(&path).unwrap_or_else(|err| panic!("{}: {err}", path.display()));
    serde_json::from_slice(&json).unwrap_or_else(|err| panic!("{}: {err}", path.display()))
}

fn parse_move(notation: &str) -> Move {
    let [from_file, from_rank, to_file, to_rank] = *notation.as_bytes() else {
        panic!("invalid move notation: {notation}");
    };
    let square = |file: u8, rank: u8| Position::new((file - b'a') as i8, (b'9' - rank) as i8);
    Move::new(square(from_file, from_rank), square(to_file, to_rank))
}

fn replay(case: &GameCase) -> GameStatus {
    let mut game = ChessGame::from_fen(&case.fen).expect(&case.title);
    for (ply, notation) in case.moves.iter().enumerate() {
        game.apply_move(parse_move(notation))
            .unwrap_or_else(|err| panic!("{}: ply {} ({notation}): {err:?}", case.title, ply + 1));
    }

    let status = game.status();
    assert!(
        status.is_terminal(),
        "{}: game is still ongoing",
        case.title
    );
    let winner = status.winner().map(|color| match color {
        Color::Red => "red",
        Color::Black => "black",
    });
    assert_eq!(winner, case.winner.as_deref(), "{}", case.title);
    status
}

#[test]
fn legal_moves() {
    for case in read_cases::<LegalMovesCase>("tests/fixtures/legal_moves.json") {
        let mut game = ChessGame::from_fen(&case.fen).expect(&case.title);
        let actual = game.legal_moves();
        let expected: HashSet<_> = case.legal_moves.iter().map(|mv| parse_move(mv)).collect();
        assert_eq!(actual.len(), case.legal_moves.len(), "{}", case.title);
        assert_eq!(
            actual.into_iter().collect::<HashSet<_>>(),
            expected,
            "{}",
            case.title
        );

        for (notation, expected_reason) in case.illegal_moves {
            let Err(MoveError::IllegalMove(reason)) = game.apply_move(parse_move(&notation)) else {
                panic!(
                    "{}: expected an illegal move error for {notation}",
                    case.title
                );
            };
            assert_eq!(
                reason.as_str(),
                expected_reason,
                "{}: {notation}",
                case.title
            );
        }
    }
}

#[test]
fn adjudication() {
    for case in read_cases::<GameCase>("tests/fixtures/adjudication.json") {
        let status = replay(&case);
        assert_eq!(
            status.reason().map(|reason| reason.as_str()),
            case.reason.as_deref(),
            "{}",
            case.title
        );
    }
}

#[test]
fn endgames() {
    for case in read_cases::<GameCase>("../data/endgame/endgames.wins.json")
        .into_iter()
        .chain(read_cases::<GameCase>("../data/endgame/endgames.fail.json"))
    {
        replay(&case);
    }
}

#[test]
fn search_path_preserves_adjudication_and_undo() {
    for case in read_cases::<GameCase>("tests/fixtures/adjudication.json") {
        let mut game = ChessGame::from_fen(&case.fen).expect(&case.title);
        let initial = game.clone();
        let expected = replay(&case);
        for (index, notation) in case.moves.iter().enumerate() {
            let is_leaf = index + 1 == case.moves.len();
            game.apply_move_with_options(parse_move(notation), false, is_leaf)
                .expect(&case.title);
        }
        assert_eq!(game.status(), expected, "{}", case.title);
        for _ in &case.moves {
            game.undo_move();
        }
        assert_eq!(game.board(), initial.board(), "{}", case.title);
        assert_eq!(game.status(), initial.status());
        assert_eq!(game.moves().count(), 0);

        // 再次走同一路径，确认撤销时没有遗留重复局面计数。
        for notation in &case.moves {
            game.apply_move(parse_move(notation)).expect(&case.title);
        }
        assert_eq!(game.status(), expected, "{}", case.title);
    }
}

#[test]
fn undo_restores_fullmove_number() {
    for number in [17, u16::MAX - 1, u16::MAX] {
        let fen = format!("4k4/9/9/9/4P4/9/9/9/9/4K4 w - - 0 {number}");
        let mut board = super::board::Board::from_fen(&fen).unwrap();
        let original = board.clone();
        let red = board.make_move(parse_move("e0d0"));
        assert_eq!(board.fullmove_number(), number);
        let black = board.make_move(parse_move("e9f9"));
        assert_eq!(board.fullmove_number(), number.saturating_add(1));
        board.undo_move(&black);
        assert_eq!(board.fullmove_number(), number);
        board.undo_move(&red);
        assert_eq!(board, original);
    }
}

#[test]
fn fen_counter_limits_and_undo() {
    use super::board::Board;
    let fen = "4k4/9/9/9/4P4/9/9/9/9/4K4 w - -";
    assert!(Board::from_fen(&format!("{fen} 256 1")).is_err());
    assert!(Board::from_fen(&format!("{fen} 0 65536")).is_err());
    let mut board = Board::from_fen(&format!("{fen} 255 65535")).unwrap();
    let info = board.make_move(parse_move("e0d0"));
    assert_eq!(board.no_capture_plies(), u8::MAX);
    board.undo_move(&info);
    assert_eq!(board.no_capture_plies(), u8::MAX);
}

#[test]
fn fen_rejects_piece_beyond_row_width() {
    assert!(ChessGame::from_fen("9k/9/9/9/9/9/9/9/9/4K4 w - - 0 1").is_err());
}

#[test]
fn immediate_win_check_restores_game() {
    for (mut game, expected) in [
        (ChessGame::start_pos(), false),
        (
            ChessGame::from_fen("4k4/3R5/5R3/9/9/4P4/9/9/9/4K4 w").unwrap(),
            true,
        ),
    ] {
        let mut moves = game.legal_moves();
        let status = game.status();
        let side = game.board().side_to_move();
        let winning_move = game.find_immediate_win(&moves);
        assert_eq!(winning_move.is_some(), expected);
        assert_eq!(game.status(), status);
        assert_eq!(game.moves().count(), 0);
        let mut restored = game.legal_moves();
        moves.sort_unstable_by_key(|mv| mv.action());
        restored.sort_unstable_by_key(|mv| mv.action());
        assert_eq!(restored, moves);
        if let Some(mv) = winning_move {
            assert_eq!(game.apply_move(mv).unwrap().winner(), Some(side));
        }
    }
}

#[test]
fn move_display_uses_uci_coordinates() {
    let mv = Move::new(Position::new(0, 0), Position::new(8, 9));
    assert_eq!(mv.to_string(), "a9i0");
    assert_eq!(mv.opposite().to_string(), "i0a9");
}
