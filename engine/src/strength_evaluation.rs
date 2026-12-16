use crate::config::{Endgame, WinningSide};
use crate::inference::CNNEvaluator;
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
pub async fn evaluate_strength(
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
            let model = MctsPlayer::new(evaluator.clone(), player);
            let span = tracing::info_span!("strength_evaluation", game_id = index + 1);
            match &opponent {
                Opponent::Pikafish(engine) => games.spawn(
                    play_case(index, case, model, engine.clone(), MoveLimit::Loss).instrument(span),
                ),
                Opponent::Previous(old) => {
                    let previous = MctsPlayer::new(old.clone(), player);
                    games.spawn(
                        play_case(index, case, model, previous, MoveLimit::Draw).instrument(span),
                    )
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

enum MoveLimit {
    Draw,
    Loss,
}

async fn play_case(
    index: usize,
    case: Endgame,
    mut model: impl Player,
    mut engine: impl Player,
    limit: MoveLimit,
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
        None if matches!(limit, MoveLimit::Draw) || status.is_terminal() => 0,
        None => {
            tracing::info!(max_moves = case.max_moves, "评估达到步数上限，模型记负");
            -1
        }
    };
    let reason = status.reason().map(|r| r.as_str()).unwrap_or("move_limit");
    let moves = game.moves().map(|mv| mv.to_string()).collect();
    Ok((
        index,
        GameResult {
            value,
            reason,
            moves,
        },
    ))
}

/// 到终局或达到落子上限时返回棋局原始状态，计分由调用方决定。
pub async fn play_game(
    game: &mut ChessGame,
    red: &mut impl Player,
    black: &mut impl Player,
    max_moves: usize,
) -> Result<crate::rule::GameStatus> {
    if game.status().is_terminal() {
        return Ok(game.status());
    }

    red.new_game().await?;
    black.new_game().await?;

    for _ in 0..max_moves {
        if game.status().is_terminal() {
            break;
        }
        let side = game.board().side_to_move();
        let mv = match side {
            Color::Red => red.best_move(game).await?,
            Color::Black => black.best_move(game).await?,
        };

        game.apply_move(mv)
            .map_err(|err| anyhow::anyhow!("{side:?} played {mv:?}: {err:?}"))?;
        red.apply_move(mv);
        black.apply_move(mv);
    }

    Ok(game.status())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rule::Move;

    struct FirstLegal;

    impl Player for FirstLegal {
        async fn best_move(&mut self, game: &mut ChessGame) -> Result<Move> {
            Ok(game.legal_moves()[0])
        }
    }

    #[tokio::test]
    async fn move_limit_draws_only_in_arena() {
        for (arena, expected) in [(MoveLimit::Draw, 0), (MoveLimit::Loss, -1)] {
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
