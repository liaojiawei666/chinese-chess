use bytes::BufMut;
use std::io;
use std::sync::Arc;
use tokio::sync::mpsc;
use tracing::debug;

use crate::rule::{ChessGame, Move};

use crate::inference::{EncodedPosition, Evaluator};
use crate::player::{MctsPlayer, MctsPlayerConfig, compute_terminal_value};
use crate::stats::SelfplayStats;

pub struct TrainingSample {
    /// 落子前的棋局、最近走法和全部合法动作，格式与推理请求一致。
    pub input: EncodedPosition,
    /// 由选招权重归一化得到的 `(动作编号, 目标概率)`。
    pub policy: Vec<(u16, f32)>,
    /// 从样本行棋方视角记录的终局结果，胜为 `1`、负为 `-1`、和为 `0`。
    pub value: f32,
}

const PRUNE_MIN_VISITS: u32 = 2;
const PRUNE_Q_DIFF: f32 = 0.15;
const PRUNE_VISIT_RATIO: f32 = 0.05;

/// 对候选边做轻度 Q 剪枝后按访问次数归一化为训练策略。
fn policy_target(edges: &[(Move, u32, f32)]) -> Vec<(u16, f32)> {
    let total: u32 = edges.iter().map(|&(_, count, _)| count).sum();
    if total == 0 {
        return edges
            .iter()
            .map(|&(mv, _, _)| (mv.action(), 1.0 / edges.len() as f32))
            .collect();
    }
    let &(best_mv, _, best_q) = edges
        .iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.total_cmp(&b.2)))
        .expect("policy target needs at least one edge");
    if edges.len() == 1 {
        return vec![(best_mv.action(), 1.0)];
    }

    let total_f = total as f32;
    let kept: Vec<(Move, u32)> = edges
        .iter()
        .filter(|&&(mv, count, q)| {
            if mv == best_mv {
                return count > 0;
            }
            if count < PRUNE_MIN_VISITS {
                return false;
            }
            let low_ratio = (count as f32) / total_f < PRUNE_VISIT_RATIO;
            let much_worse = (best_q - q) > PRUNE_Q_DIFF;
            !(low_ratio && much_worse)
        })
        .map(|&(mv, count, _)| (mv, count))
        .collect();

    let kept_total: f32 = kept.iter().map(|&(_, count)| count as f32).sum();
    if kept_total == 0.0 {
        return vec![(best_mv.action(), 1.0)];
    }
    kept.into_iter()
        .map(|(mv, count)| (mv.action(), count as f32 / kept_total))
        .collect()
}

/// 运行一局完整的自我对弈，返回训练样本。
pub async fn play_one_game(
    player: &mut MctsPlayer<impl Evaluator>,
) -> anyhow::Result<Vec<TrainingSample>> {
    play_counted_game(player, None).await
}

async fn play_counted_game(
    player: &mut MctsPlayer<impl Evaluator>,
    stats: Option<&SelfplayStats>,
) -> anyhow::Result<Vec<TrainingSample>> {
    player.new_game();
    let mut game = ChessGame::start_pos();
    let mut samples = Vec::new();

    while !game.status().is_terminal() {
        let mv = player.select_move(&mut game).await?;
        if player.last_search_full() {
            let legal_moves = game.legal_moves();
            samples.push(TrainingSample {
                input: EncodedPosition::from_game(&game, &legal_moves),
                policy: policy_target(player.policy_edges()),
                value: 0.0, // 终局后按样本行棋方回填。
            });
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
    stats: Arc<SelfplayStats>,
) -> anyhow::Result<()> {
    let mut player = MctsPlayer::new(evaluator, config);
    let mut games_played = 0u32;
    loop {
        let samples = play_counted_game(&mut player, Some(&stats)).await?;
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
    while let Some(game_samples) = game_samples_rx.recv().await {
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
    use crate::{position::EncodedPosition, rule::Color};

    #[test]
    fn sample_size_includes_header_and_skips_to_next_sample() {
        let mut batch = Vec::new();
        for policy in [vec![(9, 1.0)], vec![(9, 0.25), (18, 0.75)]] {
            let input = EncodedPosition {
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

    #[test]
    fn policy_target_prunes_single_visit_and_low_q_noise_edges() {
        let moves = ChessGame::start_pos().legal_moves();
        let (a, b, c, d, e) = (moves[0], moves[1], moves[2], moves[3], moves[4]);
        // total = 450 + 120 + 15 + 12 + 1 = 598
        // d: ratio = 12/598 ≈ 2.0% < 5%, Q diff = 0.20 - (-0.15) = 0.35 > 0.15 -> pruned
        // e: visits = 1 < 2 -> pruned
        // c: ratio = 15/598 ≈ 2.5% < 5%, Q diff = 0.08 <= 0.15 -> kept
        let policy = policy_target(&[
            (a, 450, 0.20),
            (b, 120, 0.16),
            (c, 15, 0.12),
            (d, 12, -0.15),
            (e, 1, 0.25),
        ]);
        let actions: Vec<u16> = policy.iter().map(|&(act, _)| act).collect();
        assert_eq!(actions, vec![a.action(), b.action(), c.action()]);
        let sum: f32 = policy.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!((policy[0].1 - 450.0 / 585.0).abs() < 1e-6);
    }
}
