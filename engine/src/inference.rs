mod buffer;
mod evaluator;

use crate::{
    config::InferenceConfig,
    position::{CHANNELS, SQUARES},
};
use anyhow::{Context, Result, ensure};
use async_channel::{Receiver, Sender};
use buffer::Buffer;
use evaluator::EvalReq;
pub use evaluator::{
    BatchEvaluator, EncodedPosition, EvalRsp, EvalRsp as Evaluation, Evaluator, UniformEvaluator,
};
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    sync::{mpsc, oneshot},
    time::{Instant, timeout_at},
};

const MAX_MOVES: usize = 16 * (SQUARES - 1);
const STATE_SIZE: usize = CHANNELS * SQUARES;

pub struct Ready {
    pub batch_id: u64,
    pub slot_id: usize,
    pub position_count: usize,
    pub action_count: usize,
}

#[derive(Default)]
struct Pending {
    batch_id: Option<u64>,
    action_count: usize,
    replies: Vec<(usize, oneshot::Sender<EvalRsp>)>,
}

impl Pending {
    fn new(size: usize) -> Self {
        Self {
            batch_id: None,
            action_count: 0,
            replies: Vec::with_capacity(size),
        }
    }

    fn send(&mut self, values: &[f32], probs: &[f32]) {
        let mut offset = 0;
        for (row, (count, reply)) in self.replies.drain(..).enumerate() {
            let end = offset + count;
            let _ = reply.send(EvalRsp {
                value: values[row],
                legal_action_prob: probs[offset..end].to_vec(),
            });
            offset = end;
        }
        self.batch_id = None;
    }
}

// 后台任务退出（包括 panic）时也必须唤醒 Python 端阻塞的调用。
struct CloseOnExit(Arc<Buffer>);
impl Drop for CloseOnExit {
    fn drop(&mut self) {
        self.0.close();
    }
}

pub struct Inference {
    input_buffer: Arc<Buffer>,
    output_buffer: Arc<Buffer>,
    input_slots: Mutex<Box<[Option<u64>]>>,
    output_slots: Mutex<Box<[Option<u64>]>>,
    pending: Arc<Mutex<Box<[Pending]>>>,
    free_batch_tx: Sender<usize>,
    ready_rx: Receiver<Ready>,
    batch_size: usize,
}

impl Inference {
    /// 返回共享内存接口、搜索端评估器和由调用方驱动的组批任务。
    /// # Safety
    /// 两块内存须持续有效，直到接口和组批任务都已销毁。
    /// 调用方只能在取得槽位后访问，完成异步传输后才能归还。
    pub unsafe fn new(
        cfg: InferenceConfig,
        input: *mut [u8],
        output: *mut [u8],
    ) -> Result<(
        Self,
        BatchEvaluator,
        impl Future<Output = Result<()>> + Send,
    )> {
        ensure!(cfg.batch_size > 0, "batch size must be positive");
        let batch_size = cfg.batch_size;
        let input_slots = cfg.input_slots;
        let output_slots = cfg.output_slots;
        let depth = input_slots
            .checked_add(output_slots)
            .context("slot count overflow")?;
        let input_stride = batch_size
            .checked_mul(STATE_SIZE + 2 * (MAX_MOVES + 1))
            .context("input stride overflow")?;
        let output_stride = batch_size
            .checked_mul(4 * (MAX_MOVES + 1))
            .context("output stride overflow")?;
        let a = input.cast::<u8>().addr();
        let b = output.cast::<u8>().addr();
        ensure!(
            a + input.len() <= b || b + output.len() <= a,
            "input and output buffers overlap"
        );
        let input_buffer = Arc::new(Buffer::new(input, input_stride, input_slots, 2)?);
        let output_buffer = Arc::new(Buffer::new(output, output_stride, output_slots, 4)?);
        let pending = Arc::new(Mutex::new(
            (0..depth).map(|_| Pending::new(batch_size)).collect(),
        ));
        let (free_batch_tx, free_batch_rx) = async_channel::bounded(depth);
        for index in 0..depth {
            free_batch_tx.try_send(index).unwrap();
        }
        let (ready_tx, ready_rx) = async_channel::bounded(input_slots);
        let (request_tx, request_rx) = mpsc::channel(batch_size);
        let collector = collect(
            cfg,
            request_rx,
            input_buffer.clone(),
            pending.clone(),
            free_batch_rx,
            ready_tx,
        );
        let guard = CloseOnExit(output_buffer.clone());
        let inference = Self {
            input_buffer,
            output_buffer,
            batch_size,
            pending,
            free_batch_tx,
            ready_rx,
            input_slots: Mutex::new(vec![None; input_slots].into_boxed_slice()),
            output_slots: Mutex::new(vec![None; output_slots].into_boxed_slice()),
        };
        Ok((inference, BatchEvaluator(request_tx), async move {
            let _guard = guard;
            collector.await
        }))
    }
}

/// 唯一生产者。收到首个请求后开始计算组批超时。
async fn collect(
    config: InferenceConfig,
    mut request_rx: mpsc::Receiver<EvalReq>,
    inputs: Arc<Buffer>,
    pending: Arc<Mutex<Box<[Pending]>>>,
    free_batch_rx: Receiver<usize>,
    ready_tx: Sender<Ready>,
) -> Result<()> {
    let size = config.batch_size;
    let timeout = Duration::from_millis(config.timeout_ms);
    for batch_id in 0u64.. {
        let Ok(index) = free_batch_rx.recv().await else {
            return Ok(());
        };
        let Some(slot_id) = inputs.acquire().await else {
            return Ok(());
        };
        let Some(mut request) = request_rx.recv().await else {
            return Ok(());
        };
        let deadline = Instant::now() + timeout;
        // 空闲通道交接下标。组批和分发时移出元素，避免持锁等待或发送。
        let mut batch = std::mem::take(&mut pending.lock().unwrap()[index]);
        batch.batch_id = Some(batch_id);
        let replies = &mut batch.replies;
        let mut action_count = 0;
        loop {
            let EvalReq { position, reply } = request;
            let count = position.legal_moves.len();
            ensure!(count <= MAX_MOVES, "too many legal moves");
            let row = replies.len();
            // SAFETY: 唯一生产者刚取出此槽位，尚未向 Python 发布。
            unsafe {
                inputs.write(slot_id, |bytes| {
                    let (states, moves) = bytes.split_at_mut(size * STATE_SIZE);
                    let states = bytemuck::cast_slice_mut(states);
                    position.write_state(&mut states[row * STATE_SIZE..(row + 1) * STATE_SIZE])?;
                    let (actions, counts) =
                        bytemuck::cast_slice_mut::<u8, u16>(moves).split_at_mut(size * MAX_MOVES);
                    actions[action_count..action_count + count]
                        .copy_from_slice(&position.legal_moves);
                    counts[row] = count as u16;
                    Ok::<_, &'static str>(())
                })
            }
            .map_err(anyhow::Error::msg)?;
            action_count += count;
            replies.push((count, reply));
            if replies.len() == size {
                break;
            }
            match timeout_at(deadline, request_rx.recv()).await {
                Ok(Some(next)) => request = next,
                _ => break,
            }
        }
        let position_count = replies.len();
        batch.action_count = action_count;
        pending.lock().unwrap()[index] = batch;
        if ready_tx
            .send(Ready {
                batch_id,
                slot_id,
                position_count,
                action_count,
            })
            .await
            .is_err()
        {
            return Ok(());
        }
    }
    Ok(())
}

impl Inference {
    pub fn next_input(&self) -> Option<Ready> {
        let batch = self.ready_rx.recv_blocking().ok()?;
        if self.ready_rx.is_closed() {
            return None;
        }
        self.input_slots.lock().unwrap()[batch.slot_id] = Some(batch.batch_id);
        Some(batch)
    }

    pub fn release_input(&self, batch_id: u64) -> Result<()> {
        let mut slots = self.input_slots.lock().unwrap();
        let index = slots
            .iter()
            .position(|&x| x == Some(batch_id))
            .context("unknown or already released input")?;
        slots[index] = None;
        self.input_buffer.release(index);
        Ok(())
    }

    fn pending_index(pending: &[Pending], batch_id: u64) -> Result<usize> {
        pending
            .iter()
            .position(|entry| entry.batch_id == Some(batch_id))
            .context("unknown or completed batch")
    }

    pub fn acquire_output(&self, batch_id: u64) -> Result<Option<Ready>> {
        // 等待期间不能持锁。拿到槽位后再次校验，避免并发申请绑定同一批次。
        let check = |pending: &[Pending], slots: &[Option<u64>]| -> Result<usize> {
            let index = Self::pending_index(pending, batch_id)?;
            ensure!(!slots.contains(&Some(batch_id)), "output already requested");
            Ok(index)
        };
        {
            let pending = self.pending.lock().unwrap();
            let slots = self.output_slots.lock().unwrap();
            check(&pending, &slots)?;
        }
        let Some(slot_id) = self.output_buffer.acquire_blocking() else {
            return Ok(None);
        };
        let pending = self.pending.lock().unwrap();
        let mut slots = self.output_slots.lock().unwrap();
        let index = check(&pending, &slots).inspect_err(|_| self.output_buffer.release(slot_id))?;
        slots[slot_id] = Some(batch_id);
        let batch = &pending[index];
        Ok(Some(Ready {
            batch_id,
            slot_id,
            position_count: batch.replies.len(),
            action_count: batch.action_count,
        }))
    }

    pub fn submit_output(&self, batch_id: u64) -> Result<()> {
        let (index, slot_id, mut batch) = {
            let mut pending = self.pending.lock().unwrap();
            let index = Self::pending_index(&pending, batch_id)?;
            let mut slots = self.output_slots.lock().unwrap();
            let slot_id = slots
                .iter()
                .position(|&x| x == Some(batch_id))
                .context("output is not ready for submission")?;
            slots[slot_id] = None;
            (index, slot_id, std::mem::take(&mut pending[index]))
        };
        // SAFETY: 下载完成后才提交。取走映射后独占此槽位，分发结束才归还。
        unsafe {
            self.output_buffer.read(slot_id, |bytes| {
                let (values, probs) =
                    bytemuck::cast_slice::<u8, f32>(bytes).split_at(self.batch_size);
                batch.send(values, probs);
            })
        };
        self.output_buffer.release(slot_id);
        self.pending.lock().unwrap()[index] = batch;
        if let Err(error) = self.free_batch_tx.try_send(index) {
            assert!(error.is_closed());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_probabilities_and_reuse_reply_capacity() {
        let (first, mut a) = oneshot::channel();
        let (second, mut b) = oneshot::channel();
        let mut batch = Pending {
            batch_id: Some(0),
            action_count: 3,
            replies: vec![(2, first), (1, second)],
        };
        let capacity = batch.replies.capacity();
        batch.send(&[0.5, -0.5], &[0.25, 0.75, 1.]);
        let a = a.try_recv().unwrap();
        let b = b.try_recv().unwrap();
        assert_eq!((a.value, b.value), (0.5, -0.5));
        assert_eq!(a.legal_action_prob, [0.25, 0.75]);
        assert_eq!(b.legal_action_prob, [1.]);
        assert_eq!(batch.batch_id, None);
        assert!(batch.replies.is_empty());
        assert_eq!(batch.replies.capacity(), capacity);
    }

    #[test]
    fn reused_input_slot_routes_out_of_order_results() {
        let cfg = InferenceConfig {
            batch_size: 1,
            timeout_ms: 1,
            input_slots: 1,
            output_slots: 1,
        };
        let mut input = vec![0u16; STATE_SIZE / 2 + MAX_MOVES + 1];
        let mut output = vec![0f32; MAX_MOVES + 1];
        let rt = tokio::runtime::Runtime::new().unwrap();
        // SAFETY: 两块独占内存的生命周期覆盖推理接口和运行时。
        let (inference, evaluator, collect) = unsafe {
            Inference::new(
                cfg,
                bytemuck::cast_slice_mut(&mut input),
                bytemuck::cast_slice_mut(&mut output),
            )
        }
        .unwrap();
        let task = rt.spawn(collect);
        let request = || {
            let evaluator = evaluator.clone();
            let mut game = crate::rule::ChessGame::start_pos();
            let moves = game.legal_moves();
            let position = EncodedPosition::from_game(&game, &moves);
            let response = rt.spawn(async move { evaluator.evaluate(position).await });
            let ready = inference.next_input().unwrap();
            inference.release_input(ready.batch_id).unwrap();
            (ready, response)
        };
        let (first, a) = request();
        let (second, b) = request();
        assert_eq!(first.slot_id, second.slot_id);
        assert_ne!(first.batch_id, second.batch_id);
        for (batch, value) in [(second, -0.5), (first, 0.5)] {
            let id = batch.batch_id;
            let slot = inference.acquire_output(id).unwrap().unwrap();
            assert_eq!(slot.action_count, batch.action_count);
            assert!(inference.acquire_output(id).is_err());
            // SAFETY: 已独占输出槽位，写完后才提交。
            unsafe {
                inference.output_buffer.write(slot.slot_id, |bytes| {
                    bytemuck::cast_slice_mut::<u8, f32>(bytes)[0] = value;
                });
            }
            inference.submit_output(id).unwrap();
            assert!(inference.submit_output(id).is_err());
        }
        drop(evaluator);
        assert_eq!(rt.block_on(a).unwrap().unwrap().value, 0.5);
        assert_eq!(rt.block_on(b).unwrap().unwrap().value, -0.5);
        rt.block_on(task).unwrap().unwrap();
    }
}
