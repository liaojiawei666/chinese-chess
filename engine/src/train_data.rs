mod replay;
mod sampling;
mod supervised;
#[cfg(test)]
mod tests;

use crate::sample::TrainingBatch;
use anyhow::{Result, ensure};
use bytes::{Buf, BufMut};
use rand::Rng;
use replay::ReplayBuffer;
pub use sampling::Mix;
use sampling::SamplingPolicy;
use std::path::PathBuf;
use supervised::SupervisedReader;
pub struct TrainData {
    excluded: std::collections::HashSet<Vec<u8>>,
    live: ReplayBuffer,
    teacher: ReplayBuffer,
    file: Option<SupervisedReader>,
    policy: SamplingPolicy,
    // 监督文件第二轮起只刷新缓存，不重复增加训练额度。
    first_pass: Option<u64>,
    capacity: usize,
    mirror: f64,
    limit: u64,
    pub games: u64,
}

impl TrainData {
    pub fn new(
        capacity: usize,
        min_size: usize,
        batch: usize,
        reuse: f64,
        mirror: f64,
        limit: u64,
        source: Option<(PathBuf, Mix)>,
    ) -> Result<Self> {
        ensure!(
            batch > 0 && batch <= capacity && limit >= batch as u64,
            "invalid replay batch size or limit"
        );
        ensure!(
            reuse.is_finite() && reuse > 0. && (0.0..=1.).contains(&mirror),
            "invalid replay ratio"
        );
        let (file, mix) = if let Some((path, mix)) = source {
            ensure!(
                (0.0..=1.).contains(&mix.initial)
                    && (0.0..=1.).contains(&mix.stable)
                    && mix.transition > 0,
                "invalid supervised schedule"
            );
            let file = if mix.initial == 0. && mix.stable == 0. {
                None
            } else {
                Some(SupervisedReader::open(path)?)
            };
            (file, mix)
        } else {
            (
                None,
                Mix {
                    initial: 0.,
                    stable: 0.,
                    transition: 1,
                },
            )
        };
        Ok(Self {
            excluded: Default::default(),
            live: ReplayBuffer::default(),
            teacher: ReplayBuffer::default(),
            file,
            first_pass: None,
            capacity,
            policy: SamplingPolicy {
                mix,
                warmup: min_size.min(capacity).min(limit as usize).max(batch),
                batch,
                reuse,
            },
            mirror,
            limit,
            games: 0,
        })
    }

    pub fn size(&self) -> usize {
        self.live.rows.len() + self.teacher.rows.len()
    }
    pub fn received(&self) -> u64 {
        self.live.received + self.first_pass.unwrap_or(self.teacher.received)
    }
    pub fn sampled(&self) -> u64 {
        self.live.sampled + self.teacher.sampled
    }
    pub fn live_received(&self) -> u64 {
        self.live.received
    }
    pub fn teacher_sampled(&self) -> u64 {
        self.teacher.sampled
    }
    pub fn needs_selfplay(&self) -> bool {
        self.policy.needs_selfplay()
    }
    pub fn ratio(&self) -> f64 {
        self.policy.ratio(self.live.received, self.received())
    }
    fn pure_rl(&self) -> bool {
        self.needs_selfplay() && self.received() >= sampling::FADE_END
    }
    fn ready(&self) -> bool {
        if self.pure_rl() {
            return self
                .policy
                .ready(self.live.rows.len(), self.live.sampled, self.live.received)
                && self
                    .policy
                    .ready(self.live.rows.len(), self.sampled(), self.received());
        }
        self.policy
            .ready(self.size(), self.sampled(), self.received())
    }

    pub fn finished(&self) -> bool {
        (self.received() >= self.limit || (!self.needs_selfplay() && self.first_pass.is_some()))
            && !self.ready()
    }

    pub fn exclude_positions(&mut self, keys: Vec<Vec<u8>>) -> Result<()> {
        ensure!(keys.iter().all(|k| k.len() == 91), "invalid arena position");
        self.excluded.extend(keys);
        self.remove_excluded();
        Ok(())
    }

    fn remove_excluded(&mut self) {
        for pool in [&mut self.live, &mut self.teacher] {
            pool.rows.retain(|row| !self.excluded.contains(&row[..91]));
        }
    }

    fn read_teacher(&mut self) -> Result<bool> {
        if self.pure_rl() {
            return Ok(false);
        }
        let Some(file) = self.file.as_mut() else {
            return Ok(false);
        };
        if self.teacher.pending.is_empty() {
            let Some(frame) = file.read()? else {
                ensure!(self.teacher.received > 0, "empty supervised file");
                self.first_pass.get_or_insert(self.teacher.received);
                file.seek(0)?;
                return Ok(false);
            };
            self.teacher.pending = frame;
        }
        let first = self.teacher.push(self.capacity, &self.excluded)?;
        if self.first_pass.is_none() && first {
            self.games += 1;
        }
        Ok(true)
    }

    pub fn next_batch(
        &mut self,
        mut receive: impl FnMut() -> Result<Option<Vec<u8>>>,
    ) -> Result<Option<TrainingBatch>> {
        if self.finished() {
            return Ok(None);
        }
        // 首轮已结束时，重新填充被清空的监督池，不重复增加累计收样数。
        if let Some(first) = self.first_pass {
            let target = self.policy.batch.min(first as usize);
            while !self.pure_rl() && self.teacher.rows.len() < target {
                if !self.read_teacher()? {
                    break;
                }
            }
        }
        // 优先准备一批监督样本，允许第一批自对弈数据到达时立即混合。
        while self.teacher.rows.len() < self.policy.batch
            && self.first_pass.is_none()
            && self.received() < self.limit
        {
            if !self.read_teacher()? {
                break;
            }
        }
        // 每步最多接收一帧，防止自对弈排队时一直占用训练线程。
        if self.needs_selfplay() && self.received() < self.limit {
            if self.live.pending.is_empty() {
                if let Some(frame) = receive()? {
                    self.live.pending = frame.into();
                }
            }
            while !self.live.pending.is_empty() && self.received() < self.limit {
                if self.live.rows.len() == self.capacity && self.ready() {
                    break;
                }
                if self.live.push(self.capacity, &self.excluded)? {
                    self.games += 1;
                }
            }
        }
        while !self.ready() && self.received() < self.limit && self.first_pass.is_none() {
            if !self.read_teacher()? {
                break;
            }
        }
        if !self.ready() {
            return Ok(None);
        }
        let (live, teacher) = self
            .policy
            .counts(&self.live, &self.teacher, self.received());
        ensure!(
            teacher <= self.teacher.rows.len(),
            "insufficient supervised rows"
        );
        // 达到文件末尾后按监督消耗量滚动重读，避免只重复文件末段。
        if let Some(first_pass) = self.first_pass {
            if first_pass > self.capacity as u64 && teacher > 0 {
                let refresh =
                    ((self.teacher.sampled + teacher as u64) as f64 / self.policy.reuse) as u64;
                while self.teacher.received < refresh {
                    self.read_teacher()?;
                }
            }
        }
        let mut rng = rand::thread_rng();
        let mut rows = self.live.sample(&mut rng, live);
        rows.extend(self.teacher.sample(&mut rng, teacher));
        let flips: Vec<_> = (0..self.policy.batch)
            .map(|_| rng.gen_bool(self.mirror))
            .collect();
        let batch = TrainingBatch::unpack(&rows, &flips)?;
        self.live.sampled += live as u64;
        self.teacher.sampled += teacher as u64;
        Ok(Some(batch))
    }

    pub fn snapshot(&self) -> Vec<u8> {
        let mut data = b"MIX1".to_vec();
        data.put_u64_le(self.file.as_ref().map_or(u64::MAX, |s| s.offset));
        data.put_u64_le(self.first_pass.unwrap_or(u64::MAX));
        self.live.save(&mut data);
        self.teacher.save(&mut data);
        data
    }

    pub fn restore(&mut self, mut data: &[u8], reset_replay: bool) -> Result<()> {
        ensure!(
            data.len() >= 20 && data.starts_with(b"MIX1"),
            "invalid mixed replay checkpoint"
        );
        data.advance(4);
        let offset = data.get_u64_le();
        let first_pass = data.get_u64_le();
        let capacity = if reset_replay { 0 } else { self.capacity };
        let mut live = ReplayBuffer::load(&mut data, capacity)?;
        if reset_replay {
            live.pending.clear();
        }
        // 监督文件的未消费帧尾属于文件游标，丢弃会跳过尚未计数的样本。
        let teacher = ReplayBuffer::load(&mut data, capacity)?;
        ensure!(data.is_empty(), "trailing replay data");
        ensure!(
            self.file.is_some() == (offset != u64::MAX),
            "resume with the same supervised source"
        );
        if let Some(file) = self.file.as_mut() {
            file.seek(offset)?;
        }
        self.first_pass = (first_pass != u64::MAX).then_some(first_pass);
        self.live = live;
        self.teacher = teacher;
        self.remove_excluded();
        self.games = 0;
        Ok(())
    }
}
