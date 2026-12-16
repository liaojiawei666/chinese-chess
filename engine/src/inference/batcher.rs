use super::{CNNEvaluator, InferenceBatch, InferenceBatchResponse, Request};
use crate::config::InferenceConfig;
use std::{sync::Arc, time::Duration};
use tokio::{
    sync::{Semaphore, mpsc},
    time::{Instant, timeout_at},
};

pub fn batcher<T: From<InferenceBatch>>(
    config: &InferenceConfig,
    model_id: u8,
    depth: usize,
    output: mpsc::Sender<T>,
) -> (
    CNNEvaluator,
    impl Future<Output = anyhow::Result<()>> + use<T>,
) {
    let size = config.batch_size;
    let timeout = Duration::from_millis(config.timeout_ms);
    let (tx, mut requests) = mpsc::channel::<Request>(size);
    let run = async move {
        let slots = Arc::new(Semaphore::new(depth));
        loop {
            let slot = slots.clone().acquire_owned().await?;
            let Some(first) = requests.recv().await else {
                return Ok(());
            };
            let deadline = Instant::now() + timeout;
            let mut positions = Vec::with_capacity(size);
            let mut replies = Vec::with_capacity(size);
            let mut offsets = Vec::with_capacity(size + 1);
            offsets.push(0);
            let mut next = Some(first);
            while let Some((position, reply)) = next {
                offsets.push(offsets.last().unwrap() + position.legal_moves.len() as u32);
                positions.push(position);
                replies.push(reply);
                if positions.len() == size {
                    break;
                }
                next = timeout_at(deadline, requests.recv())
                    .await
                    .unwrap_or_default();
            }
            let response = InferenceBatchResponse {
                model_id,
                offsets,
                replies,
                _slot: slot,
            };
            let batch = InferenceBatch {
                positions,
                response,
            };
            output
                .send(batch.into())
                .await
                .map_err(|_| anyhow::anyhow!("inference consumer disconnected"))?;
        }
    };
    (CNNEvaluator(tx), run)
}
