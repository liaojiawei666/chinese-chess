use super::{
    EvalReq, SlotId,
    slot::{ActionCount, InputSlot, OutputSlot},
};
use crate::data::ModelOutput;
use anyhow::{Context, Result, ensure};
use tokio::sync::oneshot;

/// 同一批请求跨输入、输出槽位使用的唯一编号。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BatchId(pub u64);

/// 外部访问共享内存所需的元信息，槽位仍由批次持有。
pub struct InferBatchMeta {
    pub batch_id: BatchId,
    pub slot_id: SlotId,
    pub position_count: usize,
    pub action_count: usize,
}

pub(super) struct InferBatch {
    id: BatchId,
    input: Option<InputSlot>,
    output: Option<OutputSlot>,
    total_action_count: usize,
    replies: Vec<(ActionCount, oneshot::Sender<ModelOutput>)>,
}

impl InferBatch {
    pub fn new(id: BatchId, input: InputSlot, max_batch_size: usize) -> Self {
        Self {
            id,
            input: Some(input),
            output: None,
            total_action_count: 0,
            replies: Vec::with_capacity(max_batch_size),
        }
    }

    pub fn is_full(&self) -> bool {
        self.input.as_ref().is_some_and(InputSlot::is_full)
    }

    pub fn push(&mut self, request: EvalReq) -> Result<()> {
        let slot = self.input.as_mut().context("missing input")?;
        slot.push(&request.input)?;
        self.total_action_count = slot.total_action_count();
        self.replies.push((
            ActionCount(request.input.legal_actions.len()),
            request.reply,
        ));
        debug_assert_eq!(slot.position_count(), self.replies.len());
        Ok(())
    }

    fn meta(&self, slot_id: SlotId) -> InferBatchMeta {
        InferBatchMeta {
            batch_id: self.id,
            slot_id,
            position_count: self.replies.len(),
            action_count: self.total_action_count,
        }
    }

    pub fn input_meta(&self) -> InferBatchMeta {
        self.meta(self.input.as_ref().expect("ready batch owns input").id())
    }

    pub fn release_input(&mut self) -> Result<()> {
        self.input.take().context("input already released")?;
        Ok(())
    }

    pub fn check_output(&self) -> Result<()> {
        ensure!(!self.replies.is_empty(), "output already submitted");
        ensure!(self.output.is_none(), "output already requested");
        Ok(())
    }

    pub fn acquire_output(&mut self, slot: OutputSlot) -> Result<InferBatchMeta> {
        self.check_output()?;
        let meta = self.meta(slot.id());
        self.output = Some(slot);
        Ok(meta)
    }

    // 发布的批次至少含一个请求。提交时移走所有回复通道，输入允许稍后释放。
    pub fn is_complete(&self) -> bool {
        self.input.is_none() && self.replies.is_empty()
    }

    /// 在锁内取走输出和回复通道，返回的操作在锁外执行。
    pub fn submit_output(&mut self) -> Result<impl FnOnce() -> Result<()> + use<>> {
        let output = self
            .output
            .take()
            .context("output is not ready for submission")?;
        let replies = std::mem::take(&mut self.replies);
        let total_action_count = self.total_action_count;
        Ok(move || {
            let mut outputs = output.reader(replies.len(), total_action_count);
            for (count, reply) in replies {
                let _ = reply.send(outputs.next(count)?);
            }
            Ok(())
        })
    }
}
