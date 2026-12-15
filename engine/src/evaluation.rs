use crate::arena::play_game;
use crate::bridge::inference::CNNEvaluator;
use crate::config::{Endgame, WinningSide};
use crate::player::{MctsPlayer, MctsPlayerConfig, PikafishPlayer, Player};
use crate::rule::{ChessGame, Color};
use anyhow::Result;
use tokio::task::JoinSet;
use tracing::Instrument;

#[derive(Default, serde::Serialize)]
pub struct GameResult {
    value: i8,
    reason: &'static str,
    moves: Vec<String>,
}

/// 按输入顺序返回模型视角的胜 (1)、和 (0)、负 (-1) 和实战走法。
pub async fn evaluate(
    parallel_games: usize,
    player: MctsPlayerConfig,
    evaluator: CNNEvaluator,
    opponent: Opponent,
    endgames: Vec<Endgame>,
) -> Result<Vec<GameResult>> {
    let mut games = JoinSet::new();
    let mut results = Vec::with_capacity(endgames.len());
    results.resize_with(endgames.len(), GameResult::default);
    let mut pending = endgames.into_iter().enumerate();
    loop {
        while games.len() < parallel_games {
            let Some((index, case)) = pending.next() else {
                break;
            };
            let model = MctsPlayer::new(CNNEvaluator(evaluator.0.clone()), player);
            let span = tracing::info_span!("evaluation", game_id = index + 1);
            match &opponent {
                Opponent::Pikafish(engine) => games
                    .spawn(play_case(index, case, model, engine.clone(), false).instrument(span)),
                Opponent::Previous(old) => {
                    let previous = MctsPlayer::new(CNNEvaluator(old.0.clone()), player);
                    games.spawn(play_case(index, case, model, previous, true).instrument(span))
                }
            };
        }
        let Some(result) = games.join_next().await else {
            break;
        };
        let (index, value) = result??;
        results[index] = value;
    }

    Ok(results)
}

pub enum Opponent {
    Pikafish(PikafishPlayer),
    Previous(CNNEvaluator),
}

async fn play_case(
    index: usize,
    case: Endgame,
    mut model: impl Player,
    mut engine: impl Player,
    arena: bool,
) -> Result<(usize, GameResult)> {
    let mut game = ChessGame::from_fen(&case.fen).map_err(anyhow::Error::msg)?;
    let (side, status) = match case.winner {
        WinningSide::Red => (
            Color::Red,
            play_game(&mut game, &mut model, &mut engine, case.max_moves).await?,
        ),
        WinningSide::Black => (
            Color::Black,
            play_game(&mut game, &mut engine, &mut model, case.max_moves).await?,
        ),
    };
    let value = match status.winner() {
        Some(color) if color == side => 1,
        Some(_) => -1,
        None if arena || status.is_terminal() => 0,
        None => {
            tracing::info!(max_moves = case.max_moves, "评估达到步数上限，模型记负");
            -1
        }
    };
    let reason = status.reason().map(|r| r.as_str()).unwrap_or("move_limit");
    let moves = game
        .moves()
        .map(|mv| String::from_utf8(crate::player::uci_move(mv).to_vec()).unwrap())
        .collect();
    Ok::<_, anyhow::Error>((
        index,
        GameResult {
            value,
            reason,
            moves,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rule::Move;

    struct FirstLegal;

    impl Player for FirstLegal {
        async fn best_move(&mut self, game: &mut ChessGame) -> Move {
            game.legal_moves()[0]
        }
    }

    #[tokio::test]
    async fn move_limit_draws_only_in_arena() {
        for (arena, expected) in [(true, 0), (false, -1)] {
            let case = Endgame {
                fen: "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w".into(),
                winner: WinningSide::Black,
                max_moves: 2,
            };
            let (_, result) = play_case(0, case, FirstLegal, FirstLegal, arena)
                .await
                .unwrap();
            assert_eq!(result.reason, "move_limit");
            assert_eq!(result.value, expected);
            assert_eq!(result.moves.len(), 2);
        }
    }
}
