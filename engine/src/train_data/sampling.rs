use super::ReplayBuffer;

// 混合训练按累计收样数退火，初期混合比例仍按自对弈收样数计算。
const FADE_START: u64 = 30_000_000;
pub(super) const FADE_END: u64 = 50_000_000;

#[derive(Clone, Copy)]
pub struct Mix {
    pub initial: f64,
    pub stable: f64,
    pub transition: u64,
}

pub(super) struct SamplingPolicy {
    pub(super) mix: Mix,
    pub(super) warmup: usize,
    pub(super) batch: usize,
    pub(super) reuse: f64,
}

impl SamplingPolicy {
    pub(super) fn needs_selfplay(&self) -> bool {
        self.mix.initial != 1. || self.mix.stable != 1.
    }
    pub(super) fn ratio(&self, live_received: u64, received: u64) -> f64 {
        let progress = (live_received as f64 / self.mix.transition as f64).min(1.);
        let base = self.mix.initial + (self.mix.stable - self.mix.initial) * progress;
        if !self.needs_selfplay() {
            return base;
        }
        let remaining = FADE_END.saturating_sub(received.max(FADE_START));
        base * (remaining as f64 / (FADE_END - FADE_START) as f64)
    }

    pub(super) fn ready(&self, size: usize, sampled: u64, received: u64) -> bool {
        size >= self.warmup && (sampled + self.batch as u64) as f64 <= received as f64 * self.reuse
    }

    pub(super) fn counts(
        &self,
        live: &ReplayBuffer,
        teacher: &ReplayBuffer,
        received: u64,
    ) -> (usize, usize) {
        let target = (self.ratio(live.received, received) * self.batch as f64).round() as usize;
        let credit = ((live.received as f64 * self.reuse) as u64).saturating_sub(live.sampled);
        let available = live.rows.len().min(credit as usize);
        let live = (self.batch - target.min(teacher.rows.len())).min(available);
        (live, self.batch - live)
    }
}
