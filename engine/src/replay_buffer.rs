use std::collections::VecDeque;

use anyhow::{Result, ensure};
use bytes::{Buf, BufMut, Bytes};
use rand::{Rng, seq::index};

use crate::position::STATE_BYTES;

const CHECKPOINT_MAGIC: &[u8; 4] = b"RBF1";
const SAMPLE_HEADER_BYTES: usize = 2;
const MIN_SAMPLE_BYTES: usize = SAMPLE_HEADER_BYTES + STATE_BYTES + 2 + 4;

fn take_sample(frame: &mut Bytes) -> Result<Bytes> {
    ensure!(frame.len() >= SAMPLE_HEADER_BYTES, "truncated sample header");
    let size = usize::from(frame.get_u16_le());
    ensure!(
        size >= MIN_SAMPLE_BYTES && size - SAMPLE_HEADER_BYTES <= frame.len(),
        "invalid sample length"
    );
    Ok(frame.split_to(size - SAMPLE_HEADER_BYTES))
}

/// 纯内存环形样本池：按整帧拆条入池，支持无放回抽样与序列化恢复。
pub struct ReplayBuffer {
    rows: VecDeque<Bytes>,
    capacity: usize,
    pub received: u64,
    pub sampled: u64,
}

impl ReplayBuffer {
    pub fn new(capacity: usize) -> Result<Self> {
        ensure!(capacity > 0, "replay capacity must be positive");
        Ok(Self {
            rows: VecDeque::new(),
            capacity,
            received: 0,
            sampled: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// 一次性将一整帧样本拆条入池，返回本帧入池的样本数。
    pub fn push_frame(&mut self, mut frame: Bytes) -> Result<usize> {
        let mut count = 0;
        while !frame.is_empty() {
            let row = take_sample(&mut frame)?;
            if self.rows.len() == self.capacity {
                self.rows.pop_front();
            }
            self.rows.push_back(row);
            self.received += 1;
            count += 1;
        }
        Ok(count)
    }

    /// 无放回随机抽取 `count` 条压缩样本（`Bytes::clone` 仅增加引用计数）。
    pub fn sample_rows(&self, rng: &mut impl Rng, count: usize) -> Result<Vec<Bytes>> {
        ensure!(
            count <= self.rows.len(),
            "requested {count} samples from buffer of size {}",
            self.rows.len()
        );
        Ok(index::sample(rng, self.rows.len(), count)
            .iter()
            .map(|i| self.rows[i].clone())
            .collect())
    }

    pub fn record_sampled(&mut self, count: u64) {
        self.sampled += count;
    }

    pub fn save(&self) -> Vec<u8> {
        let mut data = CHECKPOINT_MAGIC.to_vec();
        data.put_u64_le(self.received);
        data.put_u64_le(self.sampled);
        data.put_u64_le(self.rows.len() as u64);
        for row in &self.rows {
            data.put_u16_le((row.len() + SAMPLE_HEADER_BYTES) as u16);
            data.extend_from_slice(row);
        }
        data
    }

    pub fn restore(&mut self, mut data: &[u8]) -> Result<()> {
        ensure!(
            data.len() >= 28 && data.starts_with(CHECKPOINT_MAGIC),
            "invalid replay checkpoint"
        );
        data.advance(CHECKPOINT_MAGIC.len());
        let received = data.get_u64_le();
        let sampled = data.get_u64_le();
        let count = data.get_u64_le();
        ensure!(count <= received, "invalid replay count");

        let mut rows = VecDeque::new();
        for _ in 0..count {
            ensure!(data.len() >= SAMPLE_HEADER_BYTES, "truncated checkpoint row");
            let size = u16::from_le_bytes([data[0], data[1]]) as usize;
            ensure!(
                size >= MIN_SAMPLE_BYTES && size <= data.len(),
                "invalid checkpoint row"
            );
            let row = take_sample(&mut data.copy_to_bytes(size))?;
            if rows.len() == self.capacity {
                rows.pop_front();
            }
            rows.push_back(row);
        }
        ensure!(data.is_empty(), "trailing replay data");

        self.rows = rows;
        self.received = received;
        self.sampled = sampled;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_frame(count: usize) -> Bytes {
        let mut frame = Vec::new();
        for i in 0..count {
            let mut payload = vec![0u8; STATE_BYTES + 2 + 4];
            payload[0] = i as u8;
            frame.put_u16_le((payload.len() + SAMPLE_HEADER_BYTES) as u16);
            frame.extend_from_slice(&payload);
        }
        frame.into()
    }

    #[test]
    fn push_evicts_oldest_and_roundtrips_checkpoint() {
        let mut buf = ReplayBuffer::new(2).unwrap();
        assert_eq!(buf.push_frame(dummy_frame(3)).unwrap(), 3);
        assert_eq!(buf.len(), 2);
        assert_eq!(buf.received, 3);
        assert_eq!(buf.rows[0][0], 1);
        assert_eq!(buf.rows[1][0], 2);

        buf.record_sampled(4);
        let saved = buf.save();

        let mut smaller = ReplayBuffer::new(1).unwrap();
        smaller.restore(&saved).unwrap();
        assert_eq!(smaller.len(), 1);
        assert_eq!(smaller.received, 3);
        assert_eq!(smaller.sampled, 4);
        assert_eq!(smaller.rows[0][0], 2);
    }
}
