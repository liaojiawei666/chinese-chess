import random


class ReplayBuffer:
    """压缩样本环形池，按索引无放回抽样。"""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("回放容量必须为正")
        self.capacity = capacity
        self.samples: list[bytes] = []
        self.cursor = 0

    def __len__(self):
        return len(self.samples)

    def push(self, rows):
        for row in rows:
            if len(self) < self.capacity:
                self.samples.append(row)
            else:
                self.samples[self.cursor] = row
            self.cursor = (self.cursor + 1) % self.capacity

    def sample(self, count: int):
        return random.sample(self.samples, count)

    def ordered(self):
        return self.samples[self.cursor:] + self.samples[:self.cursor]
