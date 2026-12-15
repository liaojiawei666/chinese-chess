import random
import struct
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from threading import Condition

import numpy as np
import torch

import config as cfg
from position import POSITION, decode_position
from unix_socket import UnixSocketClient, FRAME_LENGTH

# 小端 u16，表示单个样本的总字节数，包含该字段自身。
SAMPLE_SIZE = struct.Struct("<H")
RECENT_MOVE_COUNT_OFFSET = cfg.SQUARES + 2  # 棋盘、行棋方、未吃子步数之后
POLICY_ENTRY = np.dtype([("action", "<u2"), ("probability", "<f4")])
VALUE = struct.Struct("<f")


class ReplayBuffer:
    """按写入顺序淘汰旧样本，按累计接收量限制随机采样次数。"""

    def __init__(
        self,
        capacity: int = cfg.REPLAY_BUFFER_CAPACITY,
        min_size: int = cfg.MIN_REPLAY_SIZE,
        reuse_ratio: float = cfg.REUSE_RATIO,
        max_samples: int = cfg.MAX_SAMPLES,
    ):
        self.capacity = capacity
        self.min_size = min(min_size, capacity)
        self.reuse_ratio = reuse_ratio
        self.max_samples = max_samples
        self.samples: list[memoryview] = []
        self._oldest = 0
        self.received_samples = 0
        self.session_games = 0
        self.sampled_samples = 0
        self._batch_size = min(capacity, cfg.TRAIN_BATCH_SIZE)
        self._condition = Condition()
        self._closed = False
        self._stopped = False

    def __len__(self) -> int:
        with self._condition:
            return len(self.samples)

    def state_dict(self) -> dict:
        # 生产者只替换槽位，不改样本内容。锁内仅复制引用，锁外打包。
        with self._condition:
            samples = self.samples.copy()
            state = {
                "oldest": self._oldest,
                "received_samples": self.received_samples,
                "sampled_samples": self.sampled_samples,
            }

        # 沿用 Socket 帧格式，分块以便旧样本逐批淘汰后释放底层内存。
        frames = []
        for start in range(0, len(samples), 1024):
            frame = bytearray()
            for sample in samples[start:start + 1024]:
                frame.extend(SAMPLE_SIZE.pack(SAMPLE_SIZE.size + len(sample)))
                frame.extend(sample)
            frames.append(torch.frombuffer(frame, dtype=torch.uint8))
        state["frames"] = frames
        return state

    def load_state_dict(self, state: dict) -> None:
        """在启动接收线程前恢复，容量变化时按时间顺序保留最新样本。"""
        samples = [sample for frame in state["frames"] for sample in iter_samples(frame.numpy())]
        oldest = state["oldest"]
        if not 0 <= oldest < max(1, len(samples)) or len(samples) > state["received_samples"]:
            raise ValueError("回放缓存的计数或写入位置无效")
        if len(samples) != self.capacity:
            samples = (samples[oldest:] + samples[:oldest])[-self.capacity:]
            oldest = 0
        with self._condition:
            self.samples = samples
            self._oldest = oldest
            self.received_samples = state["received_samples"]
            self.sampled_samples = state["sampled_samples"]
            self.session_games = 0
            self._closed = self._stopped = False

    @property
    def should_stop(self) -> bool:
        return self._stopped or self.received_samples >= self.max_samples

    def add_batch(self, samples: Iterable[memoryview]) -> None:
        """缓存满时先消耗可用的完整批次，允许补齐不足一批的额度。"""
        with self._condition:
            remaining = self.max_samples - self.received_samples
            for sample in islice(samples, remaining):
                while len(self.samples) == self.capacity and self._can_sample(self._batch_size):
                    if self._closed or self.should_stop:
                        return
                    self._condition.notify_all()
                    self._condition.wait()
                if self._closed or self.should_stop:
                    return
                if len(self.samples) < self.capacity:
                    self.samples.append(sample)
                else:
                    self.samples[self._oldest] = sample
                    self._oldest = (self._oldest + 1) % self.capacity
                # Rust 整局结束后按落子顺序发送，仅首个局面的历史着数为零。
                if len(sample) >= POSITION.size and sample[RECENT_MOVE_COUNT_OFFSET] == 0:
                    self.session_games += 1
                self.received_samples += 1
            self._condition.notify_all()

    def _can_sample(self, batch_size: int) -> bool:
        if len(self.samples) < max(self.min_size, batch_size):
            return False

        sample_budget = self.received_samples * self.reuse_ratio
        return self.sampled_samples + batch_size <= sample_budget

    def sample(self, batch_size: int = cfg.TRAIN_BATCH_SIZE) -> list[memoryview] | None:
        """达到样本上限立即停止。普通 EOF 时仍可用完剩余采样额度。"""
        with self._condition:
            if batch_size > self.capacity:
                raise ValueError("训练批次不能超过回放容量")
            if batch_size != self._batch_size:
                self._batch_size = batch_size
                self._condition.notify_all()
            while not self.should_stop and not self._can_sample(batch_size):
                if self._closed:
                    return None
                self._condition.wait()

            if self.should_stop:
                return None

            batch = random.sample(self.samples, batch_size)
            self.sampled_samples += batch_size
            self._condition.notify_all()
            return batch

    def stop(self) -> None:
        """手动停止时唤醒训练线程，不再发放新批次。"""
        with self._condition:
            self._stopped = True
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


def iter_samples(data: bytes | np.ndarray) -> Iterator[memoryview]:
    """切分 Rust 发送的一帧数据，每个视图从 Position 开始，到 value 结束。"""
    batch = memoryview(data)
    offset = 0
    while offset < len(batch):
        (sample_size,) = SAMPLE_SIZE.unpack_from(batch, offset)
        sample_end = offset + sample_size
        if sample_size <= SAMPLE_SIZE.size or sample_end > len(batch):
            raise ValueError("训练样本长度无效")
        yield batch[offset + SAMPLE_SIZE.size : sample_end]
        offset = sample_end


def receive_samples(client: UnixSocketClient, replay_buffer: ReplayBuffer) -> None:
    try:
        while not replay_buffer.should_stop:
            data = client.read_frame()
            if data is None:
                if not replay_buffer.should_stop:
                    raise ConnectionError("自对弈样本连接意外关闭")
                break
            replay_buffer.add_batch(iter_samples(data))
    except Exception:
        replay_buffer.stop()
        raise
    finally:
        replay_buffer.close()


def decode_train_sample(sample, state, legal_actions, target_policy) -> float:
    """原地写入局面、合法动作和目标策略，返回行棋方视角的终局价值。"""
    policy_start, _ = decode_position(sample, 0, state, legal_actions)
    value_start = len(sample) - VALUE.size
    policy = np.frombuffer(sample[policy_start:value_start], dtype=POLICY_ENTRY)

    # 未访问的合法动作也保留在掩码中，目标概率为零。
    target_policy.fill(0)
    target_policy[policy["action"]] = policy["probability"]
    (target_value,) = VALUE.unpack_from(sample, value_start)
    return target_value


def mirror_sample(state, legal_actions, target_policy):
    """左右翻转棋盘，同时翻转动作起点和终点的列。"""
    state[:] = state[:, :, ::-1]
    for actions in (legal_actions, target_policy):
        moves = actions.reshape(cfg.HEIGHT, cfg.WIDTH, cfg.HEIGHT, cfg.WIDTH)
        moves[:] = moves[:, ::-1, :, ::-1]


@dataclass
class SampleSource:
    live: Callable[[], AbstractContextManager[str]]
    supervised: Path | None = None
    skip: int = 0


def load_supervised(path: Path, replay: ReplayBuffer, skip: int):
    """文件使用与自对弈 Socket 相同的帧格式。续训时按样本数跳过。"""
    with path.open("rb") as stream:
        while not replay.should_stop and (header := stream.read(FRAME_LENGTH.size)):
            (size,) = FRAME_LENGTH.unpack(header)
            data = stream.read(size)
            if len(data) != size or not size:
                raise ValueError("监督样本帧损坏")
            samples = list(iter_samples(data))
            if skip < len(samples):
                replay.add_batch(samples[skip:])
            skip = max(0, skip - len(samples))


def train_data_loader(socket_path: str | SampleSource, replay_buffer: ReplayBuffer | None = None):
    """后台接收样本，按需解码随机批次。下一次迭代会复用四个数组。"""
    if replay_buffer is None:
        replay_buffer = ReplayBuffer()
    batch_size = cfg.TRAIN_BATCH_SIZE
    states = np.empty((batch_size, cfg.STATE_CHANNELS, cfg.HEIGHT, cfg.WIDTH), np.int8)
    legal_actions = np.empty((batch_size, cfg.ACTION_SIZE), np.bool_)
    target_policies = np.empty((batch_size, cfg.ACTION_SIZE), np.float32)
    target_wdl = np.empty(batch_size, np.int64)

    client = None
    with ExitStack() as stack, ThreadPoolExecutor(1) as worker:
        def produce():
            nonlocal client
            try:
                path = socket_path
                if isinstance(socket_path, SampleSource):
                    if socket_path.supervised:
                        load_supervised(socket_path.supervised, replay_buffer, socket_path.skip)
                    if replay_buffer.should_stop:
                        replay_buffer.close()
                        return
                    path = stack.enter_context(socket_path.live())
                client = stack.enter_context(UnixSocketClient(path))
                receive_samples(client, replay_buffer)
            except Exception:
                replay_buffer.stop()
                raise

        receiver = worker.submit(produce)
        try:
            while (batch := replay_buffer.sample(batch_size)) is not None:
                for index, sample in enumerate(batch):
                    value = decode_train_sample(
                        sample, states[index], legal_actions[index], target_policies[index]
                    )
                    if random.random() < cfg.MIRROR_PROBABILITY:
                        mirror_sample(states[index], legal_actions[index], target_policies[index])
                    # Rust 胜、和、负为 1、0、-1，交叉熵类别依次为 0、1、2。
                    target_wdl[index] = 1 - int(value)
                if replay_buffer.should_stop:
                    break
                yield states, legal_actions, target_policies, target_wdl
        finally:
            # 训练提前结束时，先解除阻塞读取，再等待线程退出。
            if not receiver.done():
                replay_buffer.stop()
                if client is not None:
                    client.stop_reading()
            receiver.result()
