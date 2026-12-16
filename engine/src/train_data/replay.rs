use crate::position::SQUARES;
use anyhow::{Result, ensure};
use bytes::{Buf, BufMut, Bytes};
use rand::{Rng, seq::index};
use std::collections::VecDeque;
fn take_row(frame: &mut Bytes) -> Result<Bytes> {
    ensure!(frame.len() >= 2, "truncated sample header");
    let size = usize::from(frame.get_u16_le());
    ensure!(
        size >= crate::position::STATE_BYTES + 8 && size - 2 <= frame.len(),
        "invalid sample length"
    );
    let row = frame.split_to(size - 2);
    // split-v1 用 0 表示红方。入池前统一为 -1，让开局排除和解码使用相同编码。
    if row[SQUARES] == 0 {
        let mut normalized = row.to_vec();
        normalized[SQUARES] = 255;
        return Ok(normalized.into());
    }
    Ok(row)
}

#[derive(Default)]
pub(super) struct ReplayBuffer {
    pub(super) rows: VecDeque<Bytes>,
    pub(super) pending: Bytes,
    pub(super) received: u64,
    pub(super) sampled: u64,
}

impl ReplayBuffer {
    pub(super) fn push(
        &mut self,
        capacity: usize,
        excluded: &std::collections::HashSet<Vec<u8>>,
    ) -> Result<bool> {
        let row = take_row(&mut self.pending)?;
        if excluded.contains(&row[..=SQUARES]) {
            return Ok(false);
        }
        let first = row[SQUARES + 2] == 0;
        if self.rows.len() == capacity {
            self.rows.pop_front();
        }
        self.rows.push_back(row);
        self.received += 1;
        Ok(first)
    }

    pub(super) fn sample(&self, rng: &mut impl Rng, count: usize) -> Vec<&Bytes> {
        index::sample(rng, self.rows.len(), count)
            .iter()
            .map(|i| &self.rows[i])
            .collect()
    }

    pub(super) fn save(&self, data: &mut Vec<u8>) {
        data.put_u64_le(self.received);
        data.put_u64_le(self.sampled);
        data.put_u64_le(self.pending.len() as u64);
        data.extend_from_slice(&self.pending);
        data.put_u64_le(self.rows.len() as u64);
        for row in &self.rows {
            data.put_u16_le((row.len() + 2) as u16);
            data.extend_from_slice(row);
        }
    }

    pub(super) fn load(data: &mut &[u8], capacity: usize) -> Result<Self> {
        ensure!(data.len() >= 32, "truncated replay checkpoint");
        let received = data.get_u64_le();
        let sampled = data.get_u64_le();
        let size = data.get_u64_le() as usize;
        ensure!(size <= data.len() - 8, "invalid pending frame");
        let pending = data.copy_to_bytes(size);
        let count = data.get_u64_le();
        ensure!(count <= received, "invalid replay count");
        let mut rows = VecDeque::new();
        for _ in 0..count {
            ensure!(data.len() >= 2, "truncated checkpoint row");
            let size = u16::from_le_bytes([data[0], data[1]]) as usize;
            ensure!(
                size >= crate::position::STATE_BYTES + 8 && size <= data.len(),
                "invalid checkpoint row"
            );
            if capacity == 0 {
                data.advance(size);
                continue;
            }
            rows.push_back(take_row(&mut data.copy_to_bytes(size))?);
            if rows.len() > capacity {
                rows.pop_front();
            }
        }
        Ok(Self {
            rows,
            pending,
            received,
            sampled,
        })
    }
}
