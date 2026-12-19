use anyhow::Result;
use tokio::sync::{mpsc, oneshot};

pub use crate::position::EncodedPosition;

pub struct EvalRsp {
    /// 当前行棋方的预期结果，范围为 [-1, 1]。
    pub value: f32,
    /// 各合法走法的策略概率，长度和顺序与请求中的 `EncodedPosition::legal_moves` 一致。
    pub legal_action_prob: Vec<f32>,
}

pub trait Evaluator: Send {
    fn evaluate(&self, request: EncodedPosition) -> impl Future<Output = Result<EvalRsp>> + Send;
}

pub(super) struct EvalReq {
    pub position: EncodedPosition,
    pub reply: oneshot::Sender<EvalRsp>,
}

#[derive(Clone)]
pub struct BatchEvaluator(pub(super) mpsc::Sender<EvalReq>);

impl Evaluator for BatchEvaluator {
    async fn evaluate(&self, request: EncodedPosition) -> Result<EvalRsp> {
        let (reply, response) = oneshot::channel();
        self.0
            .send(EvalReq {
                position: request,
                reply,
            })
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
    async fn evaluate(&self, request: EncodedPosition) -> Result<EvalRsp> {
        let count = request.legal_moves.len();
        Ok(EvalRsp {
            value: 0.0,
            legal_action_prob: vec![1.0 / count.max(1) as f32; count],
        })
    }
}
