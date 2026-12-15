use anyhow::{anyhow, Result};

use crate::player::Player;
use crate::rule::{ChessGame, Color, GameStatus};

/// 到终局或达到落子上限时返回棋局原始状态，计分由调用方决定。
pub async fn play_game(
    game: &mut ChessGame,
    red: &mut impl Player,
    black: &mut impl Player,
    max_moves: usize,
) -> Result<GameStatus> {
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
            Color::Red => red.try_best_move(game).await?,
            Color::Black => black.try_best_move(game).await?,
        };

        game.apply_move(mv)
            .map_err(|err| anyhow!("{side:?} played {mv:?}: {err:?}"))?;
        red.apply_move(mv);
        black.apply_move(mv);
    }

    Ok(game.status())
}
