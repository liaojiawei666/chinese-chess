use super::{EvalCase, EvalGameResult, pikafish::PikafishClient};
use anyhow::Result;
use engine::inference::BatchEvaluator;
use engine::player::{MctsPlayer, MctsPlayerConfig};
use engine::rule::{ChessGame, GameStatus, Move};
use tokio::task::JoinSet;

#[derive(Clone)]
pub(super) enum Opponent {
    Model(BatchEvaluator),
    Pikafish(PikafishClient),
}

enum Player {
    Model(Box<MctsPlayer<BatchEvaluator>>),
    Pikafish(PikafishClient),
}

impl Player {
    fn model(evaluator: BatchEvaluator, cfg: MctsPlayerConfig) -> Self {
        Self::Model(Box::new(MctsPlayer::new(evaluator, cfg)))
    }

    async fn select_move(&mut self, game: &mut ChessGame) -> Result<Move> {
        match self {
            Self::Model(model) => model.select_move(game).await,
            Self::Pikafish(client) => client.best_move(game).await,
        }
    }
}

async fn play_case(
    index: usize,
    case: EvalCase,
    mut players: [Player; 2],
    move_limit_loss: bool,
) -> Result<(usize, EvalGameResult)> {
    let mut game = ChessGame::from_fen(&case.fen).map_err(anyhow::Error::msg)?;
    for _ in 0..case.max_moves {
        if game.status().is_terminal() {
            break;
        }
        let turn = usize::from(game.board().side_to_move() != case.model_side);
        let mv = players[turn].select_move(&mut game).await?;
        game.apply_move(mv)
            .map_err(|err| anyhow::anyhow!("eval case {index} played {mv:?}: {err:?}"))?;
        for player in &mut players {
            if let Player::Model(model) = player {
                model.apply_move(mv);
            }
        }
    }

    let (value, reason) = match game.status() {
        GameStatus::Win { winner, reason } => {
            let value = if winner == case.model_side { 1 } else { -1 };
            (value, reason.as_str())
        }
        GameStatus::Draw { reason } => (0, reason.as_str()),
        GameStatus::Ongoing => {
            let value = if move_limit_loss { -1 } else { 0 };
            (value, "move_limit")
        }
    };
    let moves = game.moves().map(|mv| mv.to_string()).collect();
    Ok((
        index,
        EvalGameResult {
            value,
            reason,
            moves,
        },
    ))
}

pub(super) async fn run_cases(
    parallel_games: usize,
    player_cfg: MctsPlayerConfig,
    evaluator: BatchEvaluator,
    opponent: Opponent,
    cases: Vec<EvalCase>,
    move_limit_loss: bool,
) -> Result<Vec<EvalGameResult>> {
    let mut games = JoinSet::new();
    let mut results = Vec::with_capacity(cases.len());
    results.resize_with(cases.len(), EvalGameResult::default);
    let mut pending = cases.into_iter().enumerate();
    loop {
        while games.len() < parallel_games {
            let Some((index, case)) = pending.next() else {
                break;
            };
            let model = Player::model(evaluator.clone(), player_cfg);
            let other = match opponent.clone() {
                Opponent::Model(eval) => Player::model(eval, player_cfg),
                Opponent::Pikafish(client) => Player::Pikafish(client),
            };
            games.spawn(play_case(index, case, [model, other], move_limit_loss));
        }
        let Some(result) = games.join_next().await else {
            break;
        };
        let (index, value) = result??;
        results[index] = value;
    }
    Ok(results)
}
