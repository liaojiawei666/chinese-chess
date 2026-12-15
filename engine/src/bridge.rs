pub(crate) mod inference;
pub(crate) mod train_sample;
pub(crate) mod unix_socket;

fn append_state(bytes: &mut Vec<u8>, eval_req: &crate::player::evaluator::EvalReq) {
    let board = eval_req.piece_index_board.as_flattened();
    bytes.extend_from_slice(board);
    bytes.push(match eval_req.side_to_move {
        crate::rule::Color::Red => 0,
        crate::rule::Color::Black => 1,
    });
    bytes.push(eval_req.no_capture_plies);
    bytes.push(eval_req.recent_move_count);
    for mv in eval_req.recent_moves {
        bytes.extend_from_slice(&mv.action.to_le_bytes());
        bytes.push(mv.captured_piece_index);
    }
}

fn encode_position(eval_req: crate::player::evaluator::EvalReq) -> Vec<u8> {
    let legal_count = u16::try_from(eval_req.legal_moves.len()).expect("too many legal moves");
    let mut bytes = Vec::with_capacity(113 + eval_req.legal_moves.len() * 2);
    append_state(&mut bytes, &eval_req);
    bytes.extend_from_slice(&legal_count.to_le_bytes());
    for action in eval_req.legal_moves {
        bytes.extend_from_slice(&action.to_le_bytes());
    }
    bytes
}

/// 离线复盘。监督棋谱输出双方局面，题库评估仅输出红方。
pub(crate) fn write_policy_positions(supervised: bool) -> anyhow::Result<()> {
    use crate::player::{evaluator::EvalReq, uci_move};
    use crate::rule::{ChessGame, Color};
    use std::io::{self, Write};

    #[derive(serde::Deserialize)]
    struct Puzzle {
        fen: String,
        moves: Vec<String>,
    }

    let cases: Vec<Puzzle> = serde_json::from_reader(io::stdin().lock())?;
    let mut output = io::BufWriter::new(io::stdout().lock());
    for case in cases {
        let mut game = ChessGame::from_fen(&case.fen).map_err(anyhow::Error::msg)?;
        for (index, answer) in case.moves.iter().enumerate() {
            let legal = game.legal_moves();
            let mv = legal
                .iter()
                .copied()
                .find(|&mv| uci_move(mv) == answer.as_bytes())
                .ok_or_else(|| {
                    anyhow::anyhow!("{} 第 {} 步不合法: {}", case.fen, index + 1, answer)
                })?;
            if supervised || game.board().side_to_move() == Color::Red {
                let request = EvalReq::from_game(&game, legal);
                output.write_all(&encode_position(request))?;
            }
            // 走法已从合法列表匹配。实战棋谱可能在引擎判和后继续变招。
            game.apply_move_with_options(mv, false, !supervised)
                .map_err(|e| anyhow::anyhow!("{} 第 {} 步: {:?}", case.fen, index + 1, e))?;
        }
    }
    output.flush()?;
    Ok(())
}
