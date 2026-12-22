use crate::data::{ModelInput, ModelOutput};
use anyhow::Result;
pub trait Evaluator: Send {
    fn evaluate(&self, request: ModelInput) -> impl Future<Output = Result<ModelOutput>> + Send;
}

/// 测试用评估器，返回中性估值和均匀的策略概率。
pub struct UniformEvaluator;

impl Evaluator for UniformEvaluator {
    async fn evaluate(&self, request: ModelInput) -> Result<ModelOutput> {
        let count = request.legal_actions.len();
        Ok(ModelOutput {
            value: 0.0,
            legal_action_prob: vec![1.0 / count.max(1) as f32; count],
        })
    }
}
