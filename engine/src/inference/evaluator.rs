use crate::{
    data::{ModelInput, ModelOutput},
    player::Evaluator,
};
use anyhow::Result;
use tokio::sync::{mpsc, oneshot};
pub(crate) struct EvalReq {
    pub input: ModelInput,
    pub reply: oneshot::Sender<ModelOutput>,
}

#[derive(Clone)]
pub struct BatchEvaluator(pub(crate) mpsc::Sender<EvalReq>);

impl Evaluator for BatchEvaluator {
    async fn evaluate(&self, request: ModelInput) -> Result<ModelOutput> {
        let (reply, response) = oneshot::channel();
        self.0
            .send(EvalReq {
                input: request,
                reply,
            })
            .await
            .map_err(|_| anyhow::anyhow!("inference stopped"))?;
        response
            .await
            .map_err(|_| anyhow::anyhow!("batch dropped without a response"))
    }
}
