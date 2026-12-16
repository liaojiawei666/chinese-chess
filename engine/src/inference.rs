mod batch;
mod batcher;
#[cfg(feature = "python")]
pub(crate) mod dispatcher;
pub use batch::{ExpandedInferenceBatch, InferenceBatch, InferenceBatchResponse};
pub use batcher::batcher;
use tokio::sync::{mpsc, oneshot};

pub use crate::position::Position;
use std::future::Future;

pub struct Evaluation {
    /// 当前行棋方的预期结果，范围为 [-1, 1]。
    pub value: f32,
    /// 各合法走法的策略概率，长度和顺序与请求中的 `Position::legal_moves` 一致。
    /// `legal_action_prob[i]` 表示走法 `legal_moves[i]` 的概率，`i` 是列表下标。
    pub legal_action_prob: Vec<f32>,
}

pub trait Evaluator: Send {
    fn evaluate(
        &self,
        request: Position,
    ) -> impl Future<Output = anyhow::Result<Evaluation>> + Send;
}

type Request = (Position, oneshot::Sender<Evaluation>);

#[derive(Clone)]
pub struct CNNEvaluator(mpsc::Sender<Request>);

impl Evaluator for CNNEvaluator {
    async fn evaluate(&self, request: Position) -> anyhow::Result<Evaluation> {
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
    async fn evaluate(&self, request: Position) -> anyhow::Result<Evaluation> {
        let count = request.legal_moves.len();
        Ok(Evaluation {
            value: 0.0,
            legal_action_prob: vec![1.0 / count.max(1) as f32; count],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::InferenceConfig;
    use crate::{
        position::{CHANNELS, SQUARES, STATE_BYTES, packed_to_state},
        rule::ChessGame,
    };
    use std::time::Duration;

    #[tokio::test]
    async fn batches_can_finish_out_of_order_and_report_cancellation() {
        let config = InferenceConfig {
            batch_size: 1,
            timeout_ms: 5,
        };
        let (tx, mut batches) = mpsc::channel::<ExpandedInferenceBatch>(2);
        let (evaluator, produce) = batcher(&config, 0, 2, tx);
        let mut game = ChessGame::start_pos();
        let legal = game.legal_moves();
        let position = || Position::from_game(&game, &legal);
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
            assert!(second.response.check_response(&[], &policy).is_err());
            second.response.complete(&[-1.], &policy).unwrap();
            first.response.complete(&[1.], &policy).unwrap();
            drop(batches.recv().await.unwrap());
        };
        let search = async move {
            let (a, b, c) = tokio::join!(biased;
                evaluator.evaluate(position()),evaluator.evaluate(position()),evaluator.evaluate(position()));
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
