use std::{future::Future, sync::Arc, time::Duration};

use anyhow::{Result, ensure};
use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot},
    time::{Instant, timeout_at},
};

use crate::config::InferenceConfig;
pub use crate::position::EncodedPosition;
use crate::position::{CHANNELS, SQUARES};

pub struct Evaluation {
    /// 当前行棋方的预期结果，范围为 [-1, 1]。
    pub value: f32,
    /// 各合法走法的策略概率，长度和顺序与请求中的 `EncodedPosition::legal_moves` 一致。
    pub legal_action_prob: Vec<f32>,
}

pub trait Evaluator: Send {
    fn evaluate(
        &self,
        request: EncodedPosition,
    ) -> impl Future<Output = Result<Evaluation>> + Send;
}

type Request = (EncodedPosition, oneshot::Sender<Evaluation>);

#[derive(Clone)]
pub struct CNNEvaluator(mpsc::Sender<Request>);

impl Evaluator for CNNEvaluator {
    async fn evaluate(&self, request: EncodedPosition) -> Result<Evaluation> {
        let (reply, response) = oneshot::channel();
        self.0
            .send((request, reply))
            .await
            .map_err(|_| anyhow::anyhow!("inference stopped"))?;
        response
            .await
            .map_err(|_| anyhow::anyhow!("batch dropped without a response"))
    }
}

/// 测试用评估器，返回中性估值和均匀的策略概率。
pub struct UniformEvaluator;

impl Evaluator for UniformEvaluator {
    async fn evaluate(&self, request: EncodedPosition) -> Result<Evaluation> {
        let count = request.legal_moves.len();
        Ok(Evaluation {
            value: 0.0,
            legal_action_prob: vec![1.0 / count.max(1) as f32; count],
        })
    }
}

/// 待回填的推理批次句柄：持有各请求回复通道和在途并发许可，允许乱序完成。
pub struct BatchResponder {
    pub offsets: Vec<u32>,
    replies: Vec<oneshot::Sender<Evaluation>>,
    _slot: OwnedSemaphorePermit,
}

impl BatchResponder {
    pub fn size(&self) -> usize {
        self.replies.len()
    }

    pub fn action_count(&self) -> usize {
        *self.offsets.last().unwrap() as usize
    }

    pub fn complete(self, values: &[f32], probabilities: &[f32]) -> Result<()> {
        ensure!(
            values.len() == self.size() && probabilities.len() == self.action_count(),
            "invalid inference response length"
        );
        for ((reply, &value), range) in self
            .replies
            .into_iter()
            .zip(values)
            .zip(self.offsets.windows(2))
        {
            let legal_action_prob = probabilities[range[0] as usize..range[1] as usize].to_vec();
            let _ = reply.send(Evaluation {
                value,
                legal_action_prob,
            });
        }
        Ok(())
    }
}

/// 已在 Rust 线程内展开为连续状态数组的推理批次，供 Python 侧直接接管所有权。
pub struct InferenceBatch {
    pub response: BatchResponder,
    pub states: Vec<i8>,
    pub actions: Vec<u16>,
}

impl InferenceBatch {
    fn from_positions(positions: Vec<EncodedPosition>, response: BatchResponder) -> Self {
        let mut states = vec![0; positions.len() * CHANNELS * SQUARES];
        let mut actions = Vec::with_capacity(response.action_count());
        for (position, state) in positions
            .into_iter()
            .zip(states.chunks_exact_mut(CHANNELS * SQUARES))
        {
            position.write_state(state).expect("valid search position");
            actions.extend(position.legal_moves);
        }
        Self {
            response,
            states,
            actions,
        }
    }
}

pub fn batcher(
    config: &InferenceConfig,
    depth: usize,
    output: mpsc::Sender<InferenceBatch>,
) -> (CNNEvaluator, impl Future<Output = Result<()>> + use<>) {
    let size = config.batch_size;
    let timeout = Duration::from_millis(config.timeout_ms);
    let (tx, mut requests) = mpsc::channel::<Request>(size);
    let run = async move {
        let slots = Arc::new(Semaphore::new(depth));
        loop {
            let slot = slots.clone().acquire_owned().await?;
            let Some((first_pos, first_reply)) = requests.recv().await else {
                return Ok(());
            };
            let deadline = Instant::now() + timeout;
            let mut positions = Vec::with_capacity(size);
            let mut replies = Vec::with_capacity(size);
            let mut offsets = Vec::with_capacity(size + 1);
            offsets.push(0);

            offsets.push(first_pos.legal_moves.len() as u32);
            positions.push(first_pos);
            replies.push(first_reply);

            while positions.len() < size {
                match timeout_at(deadline, requests.recv()).await {
                    Ok(Some((position, reply))) => {
                        offsets.push(offsets.last().unwrap() + position.legal_moves.len() as u32);
                        positions.push(position);
                        replies.push(reply);
                    }
                    Ok(None) | Err(_) => break,
                }
            }

            let response = BatchResponder {
                offsets,
                replies,
                _slot: slot,
            };
            let batch = InferenceBatch::from_positions(positions, response);
            output
                .send(batch)
                .await
                .map_err(|_| anyhow::anyhow!("inference consumer disconnected"))?;
        }
    };
    (CNNEvaluator(tx), run)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        position::{STATE_BYTES, packed_to_state},
        rule::ChessGame,
    };

    #[tokio::test]
    async fn batches_can_finish_out_of_order_and_report_cancellation() {
        let config = InferenceConfig {
            batch_size: 1,
            timeout_ms: 5,
        };
        let (tx, mut batches) = mpsc::channel::<InferenceBatch>(2);
        let (evaluator, produce) = batcher(&config, 2, tx);
        let mut game = ChessGame::start_pos();
        let legal = game.legal_moves();
        let position = || EncodedPosition::from_game(&game, &legal);
        let mut encoded = Vec::new();
        position().pack_into(&mut encoded);
        let mut expected = vec![0; CHANNELS * SQUARES];
        packed_to_state(&encoded[..STATE_BYTES], &mut expected).unwrap();
        let consume = async {
            let first = batches.recv().await.unwrap();
            let second = batches.recv().await.unwrap();
            assert_eq!(first.states, expected);
            assert_eq!(first.actions, position().legal_moves);
            let policy = vec![0.5; legal.len()];
            second.response.complete(&[-1.], &policy).unwrap();
            first.response.complete(&[1.], &policy).unwrap();
            drop(batches.recv().await.unwrap());
        };
        let search = async move {
            let (a, b, c) = tokio::join!(
                biased;
                evaluator.evaluate(position()),
                evaluator.evaluate(position()),
                evaluator.evaluate(position())
            );
            assert_eq!(a.unwrap().value, 1.);
            assert_eq!(b.unwrap().value, -1.);
            assert!(c.is_err());
        };
        let (result, _, _) = tokio::time::timeout(Duration::from_secs(2), async {
            tokio::join!(produce, search, consume)
        })
        .await
        .unwrap();
        result.unwrap();
    }
}
