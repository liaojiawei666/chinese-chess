mod batch;
mod buffer;
mod evaluator;
mod slot;
use slot::{InputSlot, OutputSlot};

#[cfg(test)]
use crate::{
    data::{ModelInput, RECENT_MOVE_LIMIT},
    player::Evaluator,
};
use anyhow::{Context, Result, ensure};
use async_channel::{Receiver, Sender};
use batch::InferBatch;
pub use batch::{BatchId, InferBatchMeta};
use buffer::Buffer;
pub use buffer::SlotId;
pub use evaluator::BatchEvaluator;
pub(crate) use evaluator::EvalReq;
use std::collections::HashMap;
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    sync::mpsc,
    time::{Instant, timeout_at},
};

#[derive(Clone, Copy, serde::Deserialize)]
pub struct InferenceConfig {
    /// 每个推理批次最多容纳的棋盘局面数。
    pub max_batch_size: usize,
    /// 组批等待时间（毫秒）。从收到本批首个请求起计时，后续请求不会重置计时。
    /// 凑满 `max_batch_size` 即提交推理，超时未满也提交已有请求。该值不限制推理耗时。
    pub timeout_ms: u64,
    pub input_slots: usize,
    pub output_slots: usize,
}

// 后台任务退出（包括 panic）时也必须唤醒 Python 端阻塞的调用。
struct CloseOnExit(Arc<Inference>);
impl Drop for CloseOnExit {
    fn drop(&mut self) {
        self.0.ready_rx.close();
        self.0.output.close();
    }
}

pub struct Inference {
    request_rx: Mutex<Option<mpsc::Receiver<EvalReq>>>,
    input: Arc<Buffer>,
    output: Arc<Buffer>,
    ready_tx: Sender<InferBatch>,
    ready_rx: Receiver<InferBatch>,
    pending: Mutex<HashMap<BatchId, InferBatch>>,
    config: InferenceConfig,
}

impl Inference {
    /// 为一个模型建立独立的推理服务和请求端。调用方需调度一次 run。
    /// # Safety
    /// 输入输出内存必须独占且在服务和组批任务销毁前有效。
    /// 仅在取得槽位到归还槽位之间访问，异步传输完成后才能归还。
    pub unsafe fn create(
        config: InferenceConfig,
        input: *mut [u8],
        output: *mut [u8],
    ) -> Result<(Arc<Self>, BatchEvaluator)> {
        ensure!(config.max_batch_size > 0, "max_batch_size must be positive");
        let (tx, rx) = mpsc::channel(config.max_batch_size);
        // SAFETY: 调用方保证内存和槽位的生命周期。
        let service = unsafe { Self::new(config, input, output, rx)? };
        Ok((Arc::new(service), BatchEvaluator(tx)))
    }

    /// 创建推理缓冲区和组批所需的通道。
    /// # Safety
    /// 两块内存须持续有效，直到接口和组批任务都已销毁。
    /// 调用方只能在取得槽位后访问，完成异步传输后才能归还。
    pub(crate) unsafe fn new(
        cfg: InferenceConfig,
        input: *mut [u8],
        output: *mut [u8],
        request_rx: mpsc::Receiver<EvalReq>,
    ) -> Result<Self> {
        ensure!(cfg.max_batch_size > 0, "max_batch_size must be positive");
        let max_batch_size = cfg.max_batch_size;
        let input_slots = cfg.input_slots;
        let output_slots = cfg.output_slots;
        let input_stride = InputSlot::size_bytes(max_batch_size)?;
        let output_stride = OutputSlot::size_bytes(max_batch_size)?;
        let a = input.cast::<u8>().addr();
        let b = output.cast::<u8>().addr();
        ensure!(
            a + input.len() <= b || b + output.len() <= a,
            "input and output buffers overlap"
        );
        // SAFETY: 上面已排除内存重叠，调用方保证生命周期和槽位交接。
        let (input, output) = unsafe {
            (
                Buffer::new(input, input_stride, input_slots, InputSlot::ALIGNMENT)?,
                Buffer::new(output, output_stride, output_slots, OutputSlot::ALIGNMENT)?,
            )
        };
        let (ready_tx, ready_rx) = async_channel::bounded(input_slots);
        Ok(Self {
            request_rx: Mutex::new(Some(request_rx)),
            input: Arc::new(input),
            output: Arc::new(output),
            ready_tx,
            ready_rx,
            pending: Mutex::new(HashMap::new()),
            config: cfg,
        })
    }

    /// 在调度前注册清理逻辑，任务首次轮询前被取消也能唤醒等待者。
    pub fn run(self: Arc<Self>) -> impl Future<Output = Result<()>> + Send {
        let guard = CloseOnExit(self);
        async move { guard.0.collect().await }
    }

    async fn collect(&self) -> Result<()> {
        let mut request_rx = self
            .request_rx
            .lock()
            .unwrap()
            .take()
            .context("inference already started")?;
        let timeout = Duration::from_millis(self.config.timeout_ms);
        for id in (0..).map(BatchId) {
            let Some(input) = self.input.acquire().await else {
                break;
            };
            let Some(first) = request_rx.recv().await else {
                break;
            };
            let deadline = Instant::now() + timeout;
            let input = InputSlot::new(input, self.config.max_batch_size);
            let mut batch = InferBatch::new(id, input, self.config.max_batch_size);
            batch.push(first)?;
            while !batch.is_full() {
                let Ok(Some(request)) = timeout_at(deadline, request_rx.recv()).await else {
                    break;
                };
                batch.push(request)?;
            }
            if self.ready_tx.send(batch).await.is_err() {
                break;
            }
        }
        Ok(())
    }

    pub fn next_input(&self) -> Option<InferBatchMeta> {
        let batch = self.ready_rx.recv_blocking().ok()?;
        if self.ready_rx.is_closed() {
            return None;
        }
        let meta = batch.input_meta();
        self.pending.lock().unwrap().insert(meta.batch_id, batch);
        Some(meta)
    }

    fn with_batch<T>(
        &self,
        id: BatchId,
        update: impl FnOnce(&mut InferBatch) -> Result<T>,
    ) -> Result<T> {
        let mut pending = self.pending.lock().unwrap();
        let batch = pending.get_mut(&id).context("unknown or completed batch")?;
        let result = update(batch)?;
        if batch.is_complete() {
            pending.remove(&id);
        }
        Ok(result)
    }

    pub fn release_input(&self, id: BatchId) -> Result<()> {
        self.with_batch(id, InferBatch::release_input)
    }

    pub fn acquire_output(&self, id: BatchId) -> Result<Option<InferBatchMeta>> {
        // 等待期间不持锁，取得槽位后再次校验。竞争失败时 Slot 自动归还。
        self.with_batch(id, |batch| batch.check_output())?;
        let Some(slot) = self.output.acquire_blocking() else {
            return Ok(None);
        };
        let slot = OutputSlot::new(slot, self.config.max_batch_size);
        self.with_batch(id, |batch| batch.acquire_output(slot))
            .map(Some)
    }

    pub fn submit_output(&self, id: BatchId) -> Result<()> {
        let send_replies = self.with_batch(id, InferBatch::submit_output)?;
        send_replies()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::oneshot;
    #[test]
    fn submit_before_input_release_splits_probabilities_and_retains_input() {
        let cfg = InferenceConfig {
            max_batch_size: 2,
            timeout_ms: 100,
            input_slots: 1,
            output_slots: 1,
        };
        let mut input = vec![0u16; InputSlot::size_bytes(2).unwrap() / 2];
        let mut output = vec![0f32; OutputSlot::size_bytes(2).unwrap() / 4];
        output[..5].copy_from_slice(&[0.5, -0.5, 0.25, 0.75, 1.0]);
        let (tx, rx) = mpsc::channel(2);
        let rt = tokio::runtime::Runtime::new().unwrap();
        // SAFETY: 测试独占两块内存，模拟的输出已预先写入。
        let inference = Arc::new(
            unsafe {
                Inference::new(
                    cfg,
                    bytemuck::cast_slice_mut(&mut input),
                    bytemuck::cast_slice_mut(&mut output),
                    rx,
                )
            }
            .unwrap(),
        );
        let mut game = crate::rule::ChessGame::start_pos();
        let moves = game.legal_moves();
        let enqueue = |count| {
            let (reply, response) = oneshot::channel();
            let input = ModelInput::new(
                game.board(),
                game.recent_moves(RECENT_MOVE_LIMIT),
                &moves[..count],
            );
            tx.try_send(EvalReq { input, reply }).unwrap();
            response
        };
        let mut a = enqueue(2);
        let mut b = enqueue(1);
        let task = rt.spawn(inference.clone().run());
        let batch = inference.next_input().unwrap();
        assert_eq!(batch.position_count, 2);
        assert_eq!(batch.action_count, 3);
        let id = batch.batch_id;
        assert!(inference.submit_output(id).is_err());
        inference.acquire_output(id).unwrap().unwrap();
        inference.submit_output(id).unwrap();
        let a = a.try_recv().unwrap();
        let b = b.try_recv().unwrap();
        assert_eq!((a.value, b.value), (0.5, -0.5));
        assert_eq!(a.legal_action_prob, [0.25, 0.75]);
        assert_eq!(b.legal_action_prob, [1.]);
        assert!(inference.acquire_output(id).is_err());
        assert!(inference.submit_output(id).is_err());
        assert!(inference.pending.lock().unwrap().contains_key(&id));
        inference.release_input(id).unwrap();
        assert!(inference.release_input(id).is_err());
        drop(tx);
        rt.block_on(task).unwrap().unwrap();
        assert!(inference.pending.lock().unwrap().is_empty());
    }

    #[test]
    fn reused_input_slot_routes_out_of_order_results() {
        let cfg = InferenceConfig {
            max_batch_size: 1,
            timeout_ms: 1,
            input_slots: 1,
            output_slots: 1,
        };
        let mut input = vec![0u16; InputSlot::size_bytes(1).unwrap() / 2];
        let mut output = vec![0f32; OutputSlot::size_bytes(1).unwrap() / 4];
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (request_tx, request_rx) = mpsc::channel(cfg.max_batch_size);
        let evaluator = BatchEvaluator(request_tx);
        // SAFETY: 两块独占内存的生命周期覆盖推理接口和运行时。
        let inference = unsafe {
            Inference::new(
                cfg,
                bytemuck::cast_slice_mut(&mut input),
                bytemuck::cast_slice_mut(&mut output),
                request_rx,
            )
        }
        .unwrap();
        let inference = Arc::new(inference);
        let task = rt.spawn(inference.clone().run());
        let request = || {
            let evaluator = evaluator.clone();
            let mut game = crate::rule::ChessGame::start_pos();
            let moves = game.legal_moves();
            let input = ModelInput::new(game.board(), game.recent_moves(RECENT_MOVE_LIMIT), &moves);
            let response = rt.spawn(async move { evaluator.evaluate(input).await });
            let ready = inference.next_input().unwrap();
            inference.release_input(ready.batch_id).unwrap();
            (ready, response)
        };
        let (first, a) = request();
        let (second, b) = request();
        let (third, c) = request();
        assert_eq!(first.slot_id, third.slot_id);
        assert_eq!(first.slot_id, second.slot_id);
        assert_ne!(first.batch_id, second.batch_id);
        for (batch, value) in [(second, -0.5), (third, 0.25), (first, 0.5)] {
            let id = batch.batch_id;
            let slot = inference.acquire_output(id).unwrap().unwrap();
            assert_eq!(slot.action_count, batch.action_count);
            assert!(inference.acquire_output(id).is_err());
            output[0] = value;
            inference.submit_output(id).unwrap();
            assert!(inference.submit_output(id).is_err());
        }
        drop(evaluator);
        assert_eq!(rt.block_on(a).unwrap().unwrap().value, 0.5);
        assert_eq!(rt.block_on(b).unwrap().unwrap().value, -0.5);
        assert_eq!(rt.block_on(c).unwrap().unwrap().value, 0.25);
        rt.block_on(task).unwrap().unwrap();
    }
}
