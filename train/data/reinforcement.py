from collections.abc import Callable
import math
from threading import Event
from time import monotonic

import config as cfg
from .batch import TrainingBatch
from .replay import ReplayBuffer


class ReinforcementLoader:
    def __init__(self, try_samples: Callable[[int], list[bytes] | None], batch_size: int,
                 max_samples: int, *, capacity=cfg.REPLAY_BUFFER_CAPACITY, min_size=cfg.MIN_REPLAY_SIZE,
                 reuse_ratio=cfg.REUSE_RATIO, pull_size=4096, stopping=None):
        if not callable(try_samples):
            raise ValueError("selfplay requires try_samples")
        if not 0 < batch_size <= capacity or min(max_samples, min_size, pull_size) <= 0:
            raise ValueError("回放参数无效")
        if not math.isfinite(reuse_ratio) or reuse_ratio <= 0 or max_samples * reuse_ratio < 1:
            raise ValueError("复用率无效")
        self.stopping = stopping or Event()
        self.try_samples = try_samples
        self.batch_size = batch_size
        self.max_samples = max_samples
        self.reuse_ratio = reuse_ratio
        self.target = int(max_samples * reuse_ratio)
        self.pull_size = pull_size
        self.warmup = min(capacity, max_samples, max(min_size, batch_size))
        self.replay = ReplayBuffer(capacity)
        self.received_samples = self.sampled_samples = 0

    @property
    def finished(self):
        return self.received_samples == self.max_samples and self.sampled_samples >= self.target

    @property
    def progress(self):
        return self.sampled_samples / self.target

    def state_dict(self):
        return dict(mode="reinforcement", received=self.received_samples, sampled=self.sampled_samples,
                    rows=self.replay.ordered())

    def load_state_dict(self, state):
        if state["mode"] != "reinforcement" or state["received"] > self.max_samples:
            raise ValueError("强化训练配置与检查点不匹配")
        self.received_samples, self.sampled_samples = state["received"], state["sampled"]
        self.replay = ReplayBuffer(self.replay.capacity)
        self.replay.push(state["rows"])
        if len(self.replay) + self.max_samples - self.received_samples < self.warmup:
            raise ValueError("剩余样本不足以填充回放池")

    def next_train_batch(self, *, timeout=None):
        deadline = None if timeout is None else monotonic() + timeout
        while not self.finished and not self.stopping.is_set():
            remaining = self.max_samples - self.received_samples
            rows = self.try_samples(min(self.pull_size, remaining)) if remaining else None
            if rows:
                self.replay.push(rows)
                self.received_samples += len(rows)
            available = int(self.received_samples * self.reuse_ratio) - self.sampled_samples
            count = min(self.batch_size, self.max_samples)
            if self.received_samples == self.max_samples:
                count = min(count, available)
            if count > 0 and len(self.replay) >= self.warmup and available >= count:
                batch = TrainingBatch.from_samples(self.replay.sample(count), cfg.MIRROR_PROBABILITY)
                self.sampled_samples += count
                return batch
            if deadline is not None and monotonic() >= deadline:
                return None
            if not rows:
                self.stopping.wait(0.001)
        return None

    def __iter__(self):
        while (batch := self.next_train_batch()) is not None:
            yield batch
