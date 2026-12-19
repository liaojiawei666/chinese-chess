use anyhow::{Result, ensure};
use async_channel::{Receiver, Sender};
use std::ptr::NonNull;

/// 通道中只存放当前可分配的下标，和批次编号无关。
pub(super) struct Buffer {
    ptr: NonNull<u8>,
    count: usize,
    stride: usize,
    free: Receiver<usize>,
    returned: Sender<usize>,
}

// SAFETY: 引擎退出前分配地址不变，每个槽位通过通道独占交接。
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn new(memory: *mut [u8], stride: usize, count: usize, alignment: usize) -> Result<Self> {
        let ptr = NonNull::new(memory.cast::<u8>())
            .ok_or_else(|| anyhow::anyhow!("null inference memory"))?;
        ensure!(
            count > 0
                && stride > 0
                && stride.checked_mul(count) == Some(memory.len())
                && ptr.as_ptr().align_offset(alignment) == 0
                && stride.is_multiple_of(alignment),
            "invalid inference buffer size or alignment"
        );
        let (returned, free) = async_channel::bounded(count);
        for id in 0..count {
            returned.try_send(id).unwrap();
        }
        Ok(Self {
            ptr,
            count,
            stride,
            free,
            returned,
        })
    }

    pub async fn acquire(&self) -> Option<usize> {
        self.free.recv().await.ok()
    }

    pub fn acquire_blocking(&self) -> Option<usize> {
        let id = self.free.recv_blocking().ok()?;
        (!self.free.is_closed()).then_some(id)
    }

    pub fn release(&self, id: usize) {
        if let Err(err) = self.returned.try_send(id) {
            assert!(err.is_closed(), "slot released twice");
        }
    }

    pub fn close(&self) {
        self.free.close();
    }

    /// SAFETY: 调用方独占 id，回调结束后才可发布或归还槽位。
    pub unsafe fn write<R>(&self, id: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
        assert!(id < self.count);
        // SAFETY: 构造时验证了总长度，调用者保证此槽位无并发访问。
        unsafe {
            f(std::slice::from_raw_parts_mut(
                self.ptr.as_ptr().add(id * self.stride),
                self.stride,
            ))
        }
    }

    /// SAFETY: 槽位已经完成写入，回调结束后才可归还。
    pub unsafe fn read<R>(&self, id: usize, f: impl FnOnce(&[u8]) -> R) -> R {
        assert!(id < self.count);
        unsafe {
            f(std::slice::from_raw_parts(
                self.ptr.as_ptr().add(id * self.stride),
                self.stride,
            ))
        }
    }
}
