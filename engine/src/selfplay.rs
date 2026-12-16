use bytes::BufMut;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::mpsc;
use tracing::debug;

use crate::rule::{ChessGame, Move};

use crate::inference::{Evaluator, Position};
use crate::player::{MctsPlayer, MctsPlayerConfig, Player, compute_terminal_value};

pub struct TrainingSample {
    /// 落子前的棋局、最近走法和全部合法动作，格式与推理请求一致。
    pub input: Position,
    /// 由选招权重归一化得到的 `(动作编号, 目标概率)`。
    pub policy: Vec<(u16, f32)>,
    /// 从样本行棋方视角记录的终局结果，胜为 `1`、负为 `-1`、和为 `0`。
    pub value: f32,
}

/// 将选招权重归一化为训练策略。
fn policy_target(visits: &[(Move, u32)]) -> Vec<(u16, f32)> {
    let total: f32 = visits.iter().map(|&(_, count)| count as f32).sum();
    if total == 0.0 {
        return visits
            .iter()
            .map(|(mv, _)| (mv.action(), 1.0 / visits.len() as f32))
            .collect();
    }
    visits
        .iter()
        .filter(|&&(_, count)| count > 0)
        .map(|&(mv, count)| (mv.action(), count as f32 / total))
        .collect()
}

/// 运行一局完整的自我对弈，返回训练样本。
pub async fn play_one_game(
    player: &mut MctsPlayer<impl Evaluator>,
) -> anyhow::Result<Vec<TrainingSample>> {
    play_counted_game(player, &AtomicU64::new(0)).await
}

async fn play_counted_game(
    player: &mut MctsPlayer<impl Evaluator>,
    moves: &AtomicU64,
) -> anyhow::Result<Vec<TrainingSample>> {
    player.new_game();
    let mut game = ChessGame::start_pos();
    let mut samples = Vec::new();

    while !game.status().is_terminal() {
        let mv = player.select_move(&mut game).await?;
        let legal_moves = game.legal_moves();
        samples.push(TrainingSample {
            input: Position::from_game(&game, &legal_moves),
            policy: policy_target(player.policy_weights()),
            value: 0.0, // 终局后按样本行棋方回填。
        });

        game.apply_move_with_options(mv, false, true)
            .expect("self-play move must be legal");
        moves.fetch_add(1, Ordering::Relaxed);
        player.apply_move(mv);
    }

    let status = game.status();
    for sample in &mut samples {
        sample.value = compute_terminal_value(status, sample.input.side_to_move);
    }
    Ok(samples)
}

/// 自我对弈 worker：循环打局，通过 game_samples_tx 发送完成的训练样本。
pub async fn selfplay_worker(
    worker_id: usize,
    evaluator: impl Evaluator,
    game_samples_tx: mpsc::Sender<Vec<TrainingSample>>,
    config: MctsPlayerConfig,
    moves: Arc<AtomicU64>,
) -> anyhow::Result<()> {
    let mut player = MctsPlayer::new(evaluator, config);
    let mut games_played = 0u32;
    loop {
        let samples = play_counted_game(&mut player, &moves).await?;
        games_played += 1;
        debug!(
            "worker {worker_id}: game #{games_played} done, {n} samples",
            n = samples.len()
        );

        if game_samples_tx.send(samples).await.is_err() {
            return Ok(());
        }
    }
}

#[derive(Default)]
pub(crate) struct SelfplayStats {
    games: usize,
    moves: usize,
    red_wins: usize,
    black_wins: usize,
    draws: usize,
}

impl SelfplayStats {
    pub(crate) fn record(&mut self, moves: usize, red_value: f32) {
        self.games += 1;
        self.moves += moves;
        if red_value > 0.0 {
            self.red_wins += 1;
        } else if red_value < 0.0 {
            self.black_wins += 1;
        } else {
            self.draws += 1;
        }

        if self.games == 100 {
            tracing::info!(
                "selfplay games={} avg_moves={:.1} red_win_rate={}% black_win_rate={}% draw_rate={}%",
                self.games,
                self.moves as f64 / self.games as f64,
                self.red_wins,
                self.black_wins,
                self.draws
            );
            *self = Self::default();
        }
    }
}

impl TrainingSample {
    fn pack_into(self, batch: &mut Vec<u8>) -> io::Result<()> {
        // sample_size 包含自身的两个字节，写完样本后回填。
        let sample_start = batch.len();
        batch.put_u16_le(0);
        self.input.pack_into(batch);
        for (action, probability) in self.policy {
            batch.put_u16_le(action);
            batch.put_f32_le(probability);
        }
        batch.put_f32_le(self.value);
        let sample_size = u16::try_from(batch.len() - sample_start)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        batch[sample_start..sample_start + 2].copy_from_slice(&sample_size.to_le_bytes());
        Ok(())
    }
}

/// 按样本数组批，通道关闭时发送剩余样本。
pub(crate) async fn pack_and_send_sample_batches(
    packed_sample_batch_tx: mpsc::Sender<Vec<u8>>,
    mut game_samples_rx: mpsc::Receiver<Vec<TrainingSample>>,
    samples_per_batch: usize,
) -> io::Result<()> {
    let mut batch = Vec::new();
    let mut sample_count = 0;
    let mut stats = SelfplayStats::default();
    while let Some(game_samples) = game_samples_rx.recv().await {
        // 标准开局红方先走，第一条样本的终局标签即红方结果。
        if let Some(first) = game_samples.first() {
            stats.record(game_samples.len(), first.value);
        }
        for sample in game_samples {
            sample.pack_into(&mut batch)?;
            sample_count += 1;
            if sample_count == samples_per_batch {
                if packed_sample_batch_tx
                    .send(std::mem::take(&mut batch))
                    .await
                    .is_err()
                {
                    return Ok(());
                }
                sample_count = 0;
            }
        }
    }
    if !batch.is_empty() {
        let _ = packed_sample_batch_tx.send(batch).await;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::TrainingBatch;
    use crate::{position::Position, rule::Color};

    #[test]
    fn stats_count_finished_games_and_reset_after_report() {
        let mut stats = SelfplayStats::default();
        stats.record(30, 1.0);
        stats.record(41, -1.0);
        stats.record(50, 0.0);
        assert_eq!((stats.games, stats.moves), (3, 121));
        assert_eq!((stats.red_wins, stats.black_wins, stats.draws), (1, 1, 1));
        for _ in 3..100 {
            stats.record(30, 1.0);
        }
        assert_eq!((stats.games, stats.moves, stats.red_wins), (0, 0, 0));
    }

    #[test]
    fn sample_size_includes_header_and_skips_to_next_sample() {
        let mut batch = Vec::new();
        for policy in [vec![(9, 1.0)], vec![(9, 0.25), (18, 0.75)]] {
            let input = Position {
                piece_index_board: Default::default(),
                side_to_move: Color::Red,
                no_capture_plies: 0,
                recent_move_count: 0,
                recent_moves: Default::default(),
                legal_moves: vec![9, 18],
            };
            TrainingSample {
                input,
                policy,
                value: -1.0,
            }
            .pack_into(&mut batch)
            .unwrap();
        }
        // 2 字节长度 + 113 字节局面头 + 4 字节合法动作 + 6 字节/策略 + 4 字节价值。
        assert_eq!(&batch[..2], &129u16.to_le_bytes());
        assert_eq!(&batch[119..121], &9u16.to_le_bytes());
        assert_eq!(&batch[125..129], &(-1f32).to_le_bytes());
        assert_eq!(&batch[129..131], &135u16.to_le_bytes());
        assert_eq!(batch.len(), 129 + 135);

        let rows = [batch[2..129].to_vec(), batch[131..].to_vec()];
        let unpacked = TrainingBatch::unpack(&rows, &[false; 2]).unwrap();
        assert_eq!(unpacked.values, [2, 2]);
        assert!(unpacked.legal[0][18]);
        assert_eq!(unpacked.policy[0][18], 0.);
        assert_eq!(unpacked.policy[1][18], 0.75);
        assert!(TrainingBatch::unpack(&[batch[2..128].to_vec()], &[false]).is_err());
    }
}
