use super::{Evaluation, Position};
use tokio::sync::{OwnedSemaphorePermit, oneshot};

/// 同一批次持有请求、回复通道和在途额度，允许不同批次独立完成。
pub struct InferenceBatch {
    pub positions: Vec<Position>,
    pub response: InferenceBatchResponse,
}

pub struct InferenceBatchResponse {
    pub model_id: u8,
    pub offsets: Vec<u32>,
    pub(super) replies: Vec<oneshot::Sender<Evaluation>>,
    pub(super) _slot: OwnedSemaphorePermit,
}

/// 在 Rust 后台线程中展开下一批，Python 只接管数组所有权。
pub struct ExpandedInferenceBatch {
    pub response: InferenceBatchResponse,
    pub states: Vec<i8>,
    pub actions: Vec<u16>,
}

impl From<InferenceBatch> for ExpandedInferenceBatch {
    fn from(batch: InferenceBatch) -> Self {
        use crate::position::{CHANNELS, SQUARES};
        let mut states = vec![0; batch.positions.len() * CHANNELS * SQUARES];
        let mut actions = Vec::with_capacity(batch.response.action_count());
        for (position, state) in batch
            .positions
            .into_iter()
            .zip(states.chunks_exact_mut(CHANNELS * SQUARES))
        {
            position.write_state(state).expect("valid search position");
            actions.extend(position.legal_moves);
        }
        Self {
            response: batch.response,
            states,
            actions,
        }
    }
}

impl InferenceBatchResponse {
    pub fn size(&self) -> usize {
        self.replies.len()
    }
    pub fn action_count(&self) -> usize {
        *self.offsets.last().unwrap() as usize
    }

    pub fn check_response(&self, values: &[f32], probabilities: &[f32]) -> anyhow::Result<()> {
        anyhow::ensure!(
            values.len() == self.size() && probabilities.len() == self.action_count(),
            "invalid inference response length"
        );
        Ok(())
    }

    pub fn complete(self, values: &[f32], probabilities: &[f32]) -> anyhow::Result<()> {
        self.check_response(values, probabilities)?;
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
