use bytes::BufMut;
use std::io;
use tokio::sync::mpsc;

use super::{encode_position, unix_socket::UnixSocketServer};
use crate::selfplay::{SelfplayStats, TrainingSample};

pub(crate) trait TrainSampleBackend {
    async fn send_train_batch(&mut self, batch: &[u8]) -> io::Result<()>;
}

impl TrainSampleBackend for UnixSocketServer {
    async fn send_train_batch(&mut self, batch: &[u8]) -> io::Result<()> {
        self.write_frame(batch).await
    }
}

fn append_sample(batch: &mut Vec<u8>, sample: TrainingSample) -> io::Result<()> {
    // sample_size 包含自身的两个字节，写完样本后回填。
    let sample_start = batch.len();
    batch.put_u16_le(0);
    batch.extend(encode_position(sample.input));
    for (action, probability) in sample.policy {
        batch.put_u16_le(action);
        batch.put_f32_le(probability);
    }
    batch.put_f32_le(sample.value);
    let sample_size = u16::try_from(batch.len() - sample_start)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    batch[sample_start..sample_start + 2].copy_from_slice(&sample_size.to_le_bytes());
    Ok(())
}

/// 按样本数组批，通道关闭时发送剩余样本。
pub(crate) async fn send_samples(
    mut backend: impl TrainSampleBackend,
    mut game_rx: mpsc::Receiver<Vec<TrainingSample>>,
    batch_size: usize,
) -> io::Result<()> {
    let mut batch = Vec::new();
    let mut count = 0;
    let mut stats = SelfplayStats::default();
    while let Some(game) = game_rx.recv().await {
        // 标准开局红方先走，第一条样本的终局标签即红方结果。
        if let Some(first) = game.first() {
            stats.record(game.len(), first.value);
        }
        for sample in game {
            append_sample(&mut batch, sample)?;
            count += 1;
            if count == batch_size {
                backend.send_train_batch(&batch).await?;
                batch.clear();
                count = 0;
            }
        }
    }
    if !batch.is_empty() {
        backend.send_train_batch(&batch).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{player::evaluator::EvalReq, rule::Color};

    #[test]
    fn sample_size_includes_header_and_skips_to_next_sample() {
        let mut batch = Vec::new();
        for policy in [vec![(9, 1.0)], vec![(9, 0.25), (18, 0.75)]] {
            let input = EvalReq {
                piece_index_board: Default::default(),
                side_to_move: Color::Red,
                no_capture_plies: 0,
                recent_move_count: 0,
                recent_moves: Default::default(),
                legal_moves: vec![9, 18],
            };
            append_sample(
                &mut batch,
                TrainingSample {
                    input,
                    policy,
                    value: -1.0,
                },
            )
            .unwrap();
        }
        // 2 字节长度 + 113 字节局面头 + 4 字节合法动作 + 6 字节/策略 + 4 字节价值。
        assert_eq!(&batch[..2], &129u16.to_le_bytes());
        assert_eq!(&batch[119..121], &9u16.to_le_bytes());
        assert_eq!(&batch[125..129], &(-1f32).to_le_bytes());
        assert_eq!(&batch[129..131], &135u16.to_le_bytes());
        assert_eq!(batch.len(), 129 + 135);
    }
}
