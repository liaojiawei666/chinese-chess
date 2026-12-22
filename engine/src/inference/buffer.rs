use std::sync::Arc;

use anyhow::{Result, ensure};
use async_channel::{Receiver, Sender};
use std::ptr::NonNull;

/// 缓冲区内可复用的槽位下标。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotId(pub usize);

/// 通道中只存放当前可分配的下标，和批次编号无关。
pub(super) struct Buffer {
    ptr: NonNull<u8>,
    slot_count: usize,
    slot_size_bytes: usize,
    free_slot_rx: Receiver<SlotId>,
    free_slot_tx: Sender<SlotId>,
}

// SAFETY: 引擎退出前分配地址不变，每个槽位通过通道独占交接。
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    /// # Safety
    /// 调用方保证内存在所有槽位销毁前有效且已初始化，外部访问遵守批次交接协议。
    pub unsafe fn new(
        memory: *mut [u8],
        slot_size_bytes: usize,
        slot_count: usize,
        alignment: usize,
    ) -> Result<Self> {
        let ptr = NonNull::new(memory.cast::<u8>())
            .ok_or_else(|| anyhow::anyhow!("null inference memory"))?;
        ensure!(
            slot_count > 0
                && slot_size_bytes > 0
                && slot_size_bytes.checked_mul(slot_count) == Some(memory.len())
                && ptr.as_ptr().align_offset(alignment) == 0
                && slot_size_bytes.is_multiple_of(alignment),
            "invalid inference buffer size or alignment"
        );
        let (free_slot_tx, free_slot_rx) = async_channel::bounded(slot_count);
        for id in 0..slot_count {
            free_slot_tx.try_send(SlotId(id)).unwrap();
        }
        Ok(Self {
            ptr,
            slot_count,
            slot_size_bytes,
            free_slot_rx,
            free_slot_tx,
        })
    }

    pub async fn acquire(self: &Arc<Self>) -> Option<Slot> {
        let id = self.free_slot_rx.recv().await.ok()?;
        Some(Slot {
            buffer: self.clone(),
            id,
        })
    }

    pub fn acquire_blocking(self: &Arc<Self>) -> Option<Slot> {
        let id = self.free_slot_rx.recv_blocking().ok()?;
        (!self.free_slot_rx.is_closed()).then(|| Slot {
            buffer: self.clone(),
            id,
        })
    }

    pub fn close(&self) {
        self.free_slot_rx.close();
    }
}

/// 唯一的槽位所有者。外部使用内存视图期间由对应批次保管。
pub(super) struct Slot {
    buffer: Arc<Buffer>,
    id: SlotId,
}

impl Slot {
    pub fn id(&self) -> SlotId {
        self.id
    }

    fn ptr(&self) -> *mut u8 {
        debug_assert!(self.id.0 < self.buffer.slot_count);
        self.buffer
            .ptr
            .as_ptr()
            .wrapping_add(self.id.0 * self.buffer.slot_size_bytes)
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: 槽位按构造时校验的大小划分，组批期间尚未交给外部。
        unsafe { std::slice::from_raw_parts_mut(self.ptr(), self.buffer.slot_size_bytes) }
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: 仅在外部完成写入并交还槽位后读取，借用期间槽位不会回收。
        unsafe { std::slice::from_raw_parts(self.ptr(), self.buffer.slot_size_bytes) }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        if let Err(err) = self.buffer.free_slot_tx.try_send(self.id) {
            assert!(err.is_closed(), "slot released twice");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropping_slot_returns_it_even_on_early_exit() {
        let mut bytes = [0u8; 4];
        // SAFETY: 测试独占内存并在离开作用域前销毁槽位。
        let buffer = Arc::new(unsafe { Buffer::new(&mut bytes, 4, 1, 1) }.unwrap());
        let fail = || -> Result<()> {
            let mut slot = buffer.acquire_blocking().unwrap();
            slot.as_mut_slice()[0] = 7;
            assert!(buffer.free_slot_rx.is_empty());
            anyhow::bail!("cancelled")
        };
        assert!(fail().is_err());
        assert_eq!(buffer.free_slot_rx.len(), 1);
        let slot = buffer.acquire_blocking().unwrap();
        assert_eq!(slot.as_slice()[0], 7);
        buffer.close();
        drop(slot);
        assert!(buffer.acquire_blocking().is_none());
    }
}
