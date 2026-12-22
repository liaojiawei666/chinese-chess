use super::{PolicyConfig, stats::SelfplayStats};
use crate::{
    data::{ModelInput, RECENT_MOVE_LIMIT, TrainingSample},
    player::{Evaluator, MctsPlayer, MctsPlayerConfig},
    rule::ChessGame,
};
use std::sync::Arc;
use tokio::sync::mpsc;
use tracing::debug;

/// 运行一局完整的自我对弈，返回训练样本。
pub async fn play_one_game(
    player: &mut MctsPlayer<impl Evaluator>,
) -> anyhow::Result<Vec<TrainingSample>> {
    play_counted_game(player, PolicyConfig::default(), None).await
}

async fn play_counted_game(
    player: &mut MctsPlayer<impl Evaluator>,
    policy: PolicyConfig,
    stats: Option<&SelfplayStats>,
) -> anyhow::Result<Vec<TrainingSample>> {
    player.new_game();
    let mut game = ChessGame::start_pos();
    let mut samples = Vec::new();

    while !game.status().is_terminal() {
        let mv = player.select_move(&mut game).await?;
        if player.last_search_full() {
            let legal = game.legal_moves();
            let input = ModelInput::new(game.board(), game.recent_moves(RECENT_MOVE_LIMIT), &legal);
            samples.push(TrainingSample::new(
                input,
                policy.target(player.policy_edges()),
            ));
        }

        game.apply_legal_move(mv)
            .expect("self-play move must be legal");
        if let Some(s) = stats {
            s.record_move();
        }
        player.apply_move(mv);
    }

    let status = game.status();
    if let Some(s) = stats {
        s.record_game(game.moves().count(), status);
    }
    for sample in &mut samples {
        sample.set_result(status);
    }
    Ok(samples)
}

/// 自我对弈 worker：循环打局，通过 game_samples_tx 发送完成的训练样本。
pub(super) async fn selfplay_worker(
    worker_id: usize,
    evaluator: impl Evaluator,
    game_samples_tx: mpsc::Sender<Vec<Vec<u8>>>,
    config: MctsPlayerConfig,
    policy: PolicyConfig,
    stats: Arc<SelfplayStats>,
) -> anyhow::Result<()> {
    let mut player = MctsPlayer::new(evaluator, config);
    let mut games_played = 0u32;
    loop {
        let samples = play_counted_game(&mut player, policy, Some(&stats)).await?;
        games_played += 1;
        debug!(
            "worker {worker_id}: game #{games_played} done, {n} samples",
            n = samples.len()
        );

        if samples.is_empty() {
            continue;
        }
        let rows = samples.iter().map(TrainingSample::to_bytes).collect();
        if game_samples_tx.send(rows).await.is_err() {
            return Ok(());
        }
    }
}
