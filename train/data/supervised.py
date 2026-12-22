from pathlib import Path
import random

import config as cfg
from .batch import TrainingBatch
from .sample import read_frame


class SupervisedLoader:
    """按整帧填充打乱块，每轮遍历一次文件，保留最后不足一批的样本。"""

    def __init__(self, path: Path, batch_size: int, epochs=1, *, block_size=16384, limit=None):
        self.path = path
        self.size = path.stat().st_size
        if not self.size or min(batch_size, epochs, block_size) <= 0:
            raise ValueError("监督文件为空或批次配置无效")
        self.batch_size = batch_size
        self.epochs = epochs
        self.block_size = max(block_size, batch_size)
        self.limit = limit
        self.pending_bytes = self.epoch = self.offset = self.sampled_samples = 0
        self.pending = []

    @property
    def received_samples(self):
        return self.sampled_samples

    @property
    def finished(self):
        return self.epoch >= self.epochs or (self.limit is not None and self.sampled_samples >= self.limit)

    @property
    def progress(self):
        return (self.epoch + (self.offset - self.pending_bytes) / self.size) / self.epochs

    def state_dict(self):
        return dict(mode="supervised", path=str(self.path.resolve()), size=self.size,
                    epoch=self.epoch, offset=self.offset, pending=self.pending.copy(),
                    sampled=self.sampled_samples)

    def load_state_dict(self, state):
        if (state["mode"] != "supervised" or state["path"] != str(self.path.resolve())
                or state["size"] != self.size):
            raise ValueError("监督训练数据与检查点不匹配")
        self.epoch, self.offset = state["epoch"], state["offset"]
        self.pending = state["pending"].copy()
        self.pending_bytes = sum(len(row) + 2 for row in self.pending)
        self.sampled_samples = state["sampled"]

    def next_train_batch(self):
        if self.finished:
            return None
        count = self.batch_size
        if self.limit is not None:
            count = min(count, self.limit - self.sampled_samples)
        if len(self.pending) < count and self.offset < self.size:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                while len(self.pending) < self.block_size and stream.tell() < self.size:
                    rows = read_frame(stream)
                    if not rows:
                        raise ValueError("监督训练文件提前结束")
                    self.pending.extend(rows)
                self.offset = stream.tell()
            self.pending_bytes = sum(len(row) + 2 for row in self.pending)
            random.shuffle(self.pending)

        rows = self.pending[-count:]
        del self.pending[-count:]
        self.pending_bytes -= sum(len(row) + 2 for row in rows)
        self.sampled_samples += len(rows)
        if not self.pending and self.offset == self.size:
            self.epoch += 1
            self.offset = 0
        return TrainingBatch.from_samples(rows, cfg.MIRROR_PROBABILITY)

    def __iter__(self):
        while not self.finished:
            yield self.next_train_batch()
