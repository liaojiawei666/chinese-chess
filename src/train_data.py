"""Training data iterator and the lifetime of its optional inference worker."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from threading import Event
from time import monotonic
from typing import NamedTuple

from chess_engine import TrainData as NativeTrainData

import config as cfg
from inference import Predictor, serve


@dataclass(frozen=True)
class ReplayConfig:
    capacity: int
    min_size: int
    batch_size: int
    reuse_ratio: float
    mirror_probability: float
    max_samples: int

    @classmethod
    def defaults(cls):
        return cls(cfg.REPLAY_BUFFER_CAPACITY, cfg.MIN_REPLAY_SIZE, cfg.TRAIN_BATCH_SIZE,
                   cfg.REUSE_RATIO, cfg.MIRROR_PROBABILITY, cfg.MAX_SAMPLES)


class MixConfig(NamedTuple):
    initial: float
    stable: float
    transition_samples: int


@dataclass(frozen=True)
class TrainStats:
    received_samples: int
    sampled_samples: int
    selfplay_samples: int
    supervised_sampled: int
    replay_size: int
    session_games: int
    moves_played: int
    supervised_ratio: float
    inference_batches: int
    inference_positions: int


class TrainData:
    def __init__(self, *, supervised=None, selfplay=None, predict=None, replay=None,
                 mix=None, stopping=None, excluded=None):
        if selfplay is not None and supervised is not None and mix is None:
            raise ValueError("provide mix when using both supervised and selfplay sources")
        self._data = NativeTrainData(**asdict(replay or ReplayConfig.defaults()),
                                     supervised=supervised, mix=mix)
        if excluded:
            self._data.exclude_positions(list(excluded))
        self._config = selfplay
        self._predict = predict
        self._stopping = stopping or Event()
        self._worker = None
        self._pool = None
        self._totals = (0, 0)
        self._active = False

    @property
    def needs_selfplay(self):
        return self._data.needs_selfplay

    @property
    def received_samples(self):
        return self._data.received_samples

    @property
    def finished(self):
        return self._data.finished

    def stats(self) -> TrainStats:
        d = self._data
        return TrainStats(d.received_samples, d.sampled_samples, d.selfplay_samples,
                          d.supervised_sampled, len(d), d.session_games, d.moves_played,
                          d.supervised_ratio, *self._totals)

    def snapshot(self) -> bytes:
        return self._data.snapshot()

    def restore(self, state: bytes, *, reset_replay=False):
        if self._active:
            raise RuntimeError("restore before entering TrainData")
        self._data.restore(state, reset_replay=reset_replay)

    def _count(self, size):
        batches, positions = self._totals
        self._totals = batches + 1, positions + size

    def __enter__(self):
        if self._active:
            raise RuntimeError("TrainData is already running")
        if self.needs_selfplay and not self.finished:
            if self._config is None or not callable(self._predict):
                raise ValueError("selfplay requires a configuration and a predictor")
            if isinstance(self._predict, Predictor):
                self._predict.prepare()
            self._data.start(asdict(self._config))
            try:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="selfplay")
                self._worker = self._pool.submit(serve, self._data, [self._predict], self._count)
            except BaseException:
                self._data.stop()
                if self._pool:
                    self._pool.shutdown()
                raise
        self._active = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self._active = False
        try:
            self._data.stop()
        finally:
            if self._pool:
                self._pool.shutdown()
                if exc_type is None:
                    self._worker.result()

    def check(self):
        if self._worker is not None and self._worker.done():
            self._worker.result()
            self._data.stop()
            raise RuntimeError("自对弈推理提前退出")

    def next_batch(self, timeout=None):
        """等待一批数据，超时、停止或耗尽时返回 None。"""
        if not self._active:
            raise RuntimeError("use TrainData inside a with block")
        deadline = None if timeout is None else monotonic() + timeout
        while not self._stopping.is_set() and not self.finished:
            self.check()
            batch = self._data.next_train_batch()
            if batch is not None or self.finished:
                return batch
            wait = .01 if deadline is None else min(.01, deadline - monotonic())
            if wait <= 0:
                break
            self._stopping.wait(wait)
        return None

    def __iter__(self):
        return self

    def __next__(self):
        batch = self.next_batch()
        if batch is None:
            raise StopIteration
        return batch
