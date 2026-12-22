use engine::data::{ModelInput, RECENT_MOVE_LIMIT};
use engine::rule::{ChessGame, Color};
#[derive(serde::Deserialize)]
pub struct Puzzle {
    pub fen: String,
    pub moves: Vec<String>,
}

#[derive(Clone, Copy, PartialEq)]
pub enum ReplayMode {
    Supervised,
    Policy,
}

pub fn replay_positions(cases: &[Puzzle], mode: ReplayMode) -> anyhow::Result<Vec<u8>> {
    let supervised = mode == ReplayMode::Supervised;
    let mut output = Vec::new();
    for case in cases {
        let mut game = ChessGame::from_fen(&case.fen).map_err(anyhow::Error::msg)?;
        for (index, answer) in case.moves.iter().enumerate() {
            let legal = game.legal_moves();
            let mv = legal
                .iter()
                .copied()
                .find(|&mv| mv.uci_bytes() == answer.as_bytes())
                .ok_or_else(|| {
                    anyhow::anyhow!("{} 第 {} 步不合法: {}", case.fen, index + 1, answer)
                })?;
            if supervised || game.board().side_to_move() == Color::Red {
                let input =
                    ModelInput::new(game.board(), game.recent_moves(RECENT_MOVE_LIMIT), &legal);
                output.extend(input.to_bytes());
            }
            // 走法已从合法列表匹配。实战棋谱可能在引擎判和后继续变招。
            let result = if supervised {
                game.apply_legal_move_without_judge(mv)
            } else {
                game.apply_move(mv)
            };
            result.map_err(|e| anyhow::anyhow!("{} 第 {} 步: {:?}", case.fen, index + 1, e))?;
        }
    }
    Ok(output)
}

#[cfg(feature = "python")]
mod bindings;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_filters_black_positions_only_in_policy_mode() {
        let cases = [Puzzle {
            fen: "4k4/9/9/9/4P4/9/9/9/9/4K4 w".into(),
            moves: vec!["e0d0".into(), "e9f9".into()],
        }];
        let policy = replay_positions(&cases, ReplayMode::Policy).unwrap();
        let supervised = replay_positions(&cases, ReplayMode::Supervised).unwrap();
        assert!(!policy.is_empty());
        assert!(supervised.starts_with(&policy));
        assert!(supervised.len() > policy.len());
    }
}
