"""训练数据调度（监督读帧、双池混合）与自对弈推理线程生命周期管理。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from struct import Struct
from threading import Event
from time import monotonic
from typing import NamedTuple

from chess_engine import ReplayBuffer, Selfplay

import config as cfg
from inference import Predictor, serve

FRAME_HEADER = Struct("<I")
MAX_FRAME_BYTES = 64 * 1024 * 1024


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
        return cls(
            cfg.REPLAY_BUFFER_CAPACITY,
            cfg.MIN_REPLAY_SIZE,
            cfg.TRAIN_BATCH_SIZE,
            cfg.REUSE_RATIO,
            cfg.MIRROR_PROBABILITY,
            cfg.MAX_SAMPLES,
        )


class MixConfig(NamedTuple):
    initial: float
    stable: float
    transition_samples: int


@dataclass(frozen=True)
class SelfplayStats:
    games: int = 0
    moves: int = 0
    finished_moves: int = 0
    red_wins: int = 0
    black_wins: int = 0
    draws: int = 0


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
    selfplay: SelfplayStats = SelfplayStats()


class _SupervisedReader:
    """按帧顺序读取监督样本文件，记录字节偏移供断点续训直接 seek。"""

    def __init__(self, path: Path):
        self._file = path.open("rb")
        self._size = path.stat().st_size
        self.offset = 0

    def seek(self, offset: int) -> None:
        if not (0 <= offset <= self._size):
            raise ValueError("supervised file too short")
        self._file.seek(offset)
        self.offset = offset

    def read_frame(self) -> bytes | None:
        header = self._file.read(FRAME_HEADER.size)
        if not header:
            return None
        if len(header) != FRAME_HEADER.size:
            raise ValueError("truncated supervised frame header")
        (size,) = FRAME_HEADER.unpack(header)
        if not (1 <= size <= MAX_FRAME_BYTES):
            raise ValueError("invalid supervised frame size")
        frame = self._file.read(size)
        if len(frame) != size:
            raise ValueError("truncated supervised frame")
        self.offset += FRAME_HEADER.size + size
        return frame


class TrainData:
    def __init__(self, *, supervised=None, selfplay=None, predict=None, replay=None, mix=None, stopping=None):
        if selfplay is not None and supervised is not None and mix is None:
            raise ValueError("provide mix when using both supervised and selfplay sources")
        replay = replay or ReplayConfig.defaults()
        if not (0 < replay.batch_size <= replay.capacity and replay.max_samples >= replay.batch_size):
            raise ValueError("invalid replay batch size or limit")
        if not (math.isfinite(replay.reuse_ratio) and replay.reuse_ratio > 0 and 0 <= replay.mirror_probability <= 1):
            raise ValueError("invalid replay ratio")

        schedule = MixConfig(*mix) if (supervised is not None and mix is not None) else (
            MixConfig(1.0, 1.0, 1) if supervised is not None else MixConfig(0.0, 0.0, 1)
        )
        if not (0 <= schedule.initial <= 1 and 0 <= schedule.stable <= 1 and schedule.transition_samples > 0):
            raise ValueError("invalid supervised schedule")

        self._replay = replay
        self._mix = schedule
        self._warmup = max(replay.batch_size, min(replay.min_size, replay.capacity, replay.max_samples))
        self._live = ReplayBuffer(replay.capacity)
        self._supervised = ReplayBuffer(replay.capacity)
        self._reader = (
            None if (supervised is None or (schedule.initial == 0 and schedule.stable == 0))
            else _SupervisedReader(Path(supervised))
        )
        # 监督文件读完首轮后记录首轮总样本数，后续轮转只刷新池子，不再累加训练进度。
        self._first_pass: int | None = None

        self._selfplay_config = selfplay
        self._predict = predict
        self._stopping = stopping or Event()
        self._selfplay: Selfplay | None = None
        self._worker = None
        self._pool = None
        self._inference_batches = 0
        self._inference_positions = 0
        self._active = False

    def __len__(self) -> int:
        return len(self._live) + len(self._supervised)

    @property
    def needs_selfplay(self) -> bool:
        return self._mix.initial != 1.0 or self._mix.stable != 1.0

    @property
    def received_samples(self) -> int:
        sup = self._first_pass if self._first_pass is not None else self._supervised.received
        return self._live.received + sup

    def _supervised_ratio(self) -> float:
        progress = min(1.0, self._live.received / self._mix.transition_samples)
        return self._mix.initial + (self._mix.stable - self._mix.initial) * progress

    @property
    def _pure_rl(self) -> bool:
        return self.needs_selfplay and self._supervised_ratio() == 0.0

    def _pool_ready(self, size: int, sampled: int, received: int) -> bool:
        return size >= self._warmup and sampled + self._replay.batch_size <= received * self._replay.reuse_ratio

    def _ready(self) -> bool:
        total_sampled = self._live.sampled + self._supervised.sampled
        if self._pure_rl:
            return (
                self._pool_ready(len(self._live), self._live.sampled, self._live.received)
                and self._pool_ready(len(self._live), total_sampled, self.received_samples)
            )
        return self._pool_ready(len(self), total_sampled, self.received_samples)

    @property
    def finished(self) -> bool:
        done = (
            self.received_samples >= self._replay.max_samples
            or (not self.needs_selfplay and self._first_pass is not None)
        )
        return done and not self._ready()

    def stats(self) -> TrainStats:
        sp = SelfplayStats(**self._selfplay.stats()) if self._selfplay is not None else SelfplayStats()
        return TrainStats(
            received_samples=self.received_samples,
            sampled_samples=self._live.sampled + self._supervised.sampled,
            selfplay_samples=self._live.received,
            supervised_sampled=self._supervised.sampled,
            replay_size=len(self),
            session_games=sp.games,
            moves_played=sp.moves,
            supervised_ratio=self._supervised_ratio(),
            inference_batches=self._inference_batches,
            inference_positions=self._inference_positions,
            selfplay=sp,
        )

    def snapshot(self) -> dict:
        return {
            "live": self._live.save(),
            "supervised": self._supervised.save(),
            "offset": None if self._reader is None else self._reader.offset,
            "first_pass": self._first_pass,
        }

    def restore(self, state: dict) -> None:
        if self._active:
            raise RuntimeError("restore before entering TrainData")
        if (self._reader is not None) != (state["offset"] is not None):
            raise RuntimeError("resume with the same supervised source")
        self._live.restore(state["live"])
        self._supervised.restore(state["supervised"])
        if self._reader is not None:
            self._reader.seek(state["offset"])
        self._first_pass = state["first_pass"]

    def _read_supervised_frame(self) -> bool:
        if self._pure_rl or self._reader is None:
            return False
        frame = self._reader.read_frame()
        if frame is None:
            if self._supervised.received == 0:
                raise ValueError("empty supervised file")
            self._first_pass = self._first_pass or self._supervised.received
            self._reader.seek(0)
            return False
        self._supervised.push_frame(frame)
        return True

    def _sample_counts(self) -> tuple[int, int]:
        batch = self._replay.batch_size
        target_sup = round(self._supervised_ratio() * batch)
        credit = max(0, int(self._live.received * self._replay.reuse_ratio) - self._live.sampled)
        live_count = min(batch - min(target_sup, len(self._supervised)), len(self._live), credit)
        return live_count, batch - live_count

    def next_train_batch(self):
        """非阻塞尝试采样一个训练批次；数据未就绪或已耗尽时返回 None。"""
        if self.finished:
            return None
        batch, limit = self._replay.batch_size, self._replay.max_samples

        # 优先预热一批监督样本，让首批自对弈样本到达时可立即混合。
        while len(self._supervised) < batch and self._first_pass is None and self.received_samples < limit:
            if not self._read_supervised_frame():
                break
        # 池子未满或还不够采样时，每步最多收一整帧自对弈样本。
        if (
            self._selfplay is not None
            and self.needs_selfplay
            and self.received_samples < limit
            and (len(self._live) < self._replay.capacity or not self._ready())
        ):
            if (frame := self._selfplay.try_samples()) is not None:
                self._live.push_frame(frame)
        while not self._ready() and self.received_samples < limit and self._first_pass is None:
            if not self._read_supervised_frame():
                break
        if not self._ready():
            return None

        live_count, sup_count = self._sample_counts()
        if sup_count > len(self._supervised):
            raise RuntimeError("insufficient supervised rows")
        # 监督文件读完首轮后按消耗量滚动重读，避免只重复文件末段。
        if self._first_pass is not None and self._first_pass > self._replay.capacity and sup_count > 0:
            refresh = int((self._supervised.sampled + sup_count) / self._replay.reuse_ratio)
            while self._supervised.received < refresh:
                self._read_supervised_frame()

        return ReplayBuffer.sample_mixed(
            [(self._live, live_count), (self._supervised, sup_count)],
            self._replay.mirror_probability,
        )

    def _count(self, size: int) -> None:
        self._inference_batches += 1
        self._inference_positions += size

    def __enter__(self):
        if self._active:
            raise RuntimeError("TrainData is already running")
        if self.needs_selfplay and not self.finished:
            if self._selfplay_config is None or not callable(self._predict):
                raise ValueError("selfplay requires a configuration and a predictor")
            if isinstance(self._predict, Predictor):
                self._predict.prepare()
            self._selfplay = Selfplay(asdict(self._selfplay_config))
            try:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="selfplay")
                self._worker = self._pool.submit(serve, self._selfplay, self._predict, self._count)
            except BaseException:
                self._selfplay.stop()
                self._selfplay = None
                if self._pool:
                    self._pool.shutdown()
                    self._pool = None
                raise
        self._active = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self._active = False
        try:
            if self._selfplay is not None:
                self._selfplay.stop()
        finally:
            if self._pool is not None:
                self._pool.shutdown()
                if exc_type is None and self._worker is not None:
                    self._worker.result()

    def check(self) -> None:
        if self._worker is not None and self._worker.done():
            self._worker.result()
            if self._selfplay is not None:
                self._selfplay.stop()
            raise RuntimeError("自对弈推理提前退出")

    def next_batch(self, timeout=None):
        """等待一批数据，超时、停止或耗尽时返回 None。"""
        if not self._active:
            raise RuntimeError("use TrainData inside a with block")
        deadline = None if timeout is None else monotonic() + timeout
        while not self._stopping.is_set() and not self.finished:
            self.check()
            batch = self.next_train_batch()
            if batch is not None or self.finished:
                return batch
            wait = 0.01 if deadline is None else min(0.01, deadline - monotonic())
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
