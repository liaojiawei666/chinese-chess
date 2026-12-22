from dataclasses import dataclass
import torch

import config as cfg

# 一方最多 16 枚棋子，每枚至多有 89 个目标格。
MAX_MOVES = 16 * (cfg.SQUARES - 1)


@dataclass(slots=True)
class InferInputBatch:
    batch_id: int
    states: torch.Tensor
    legal_actions: torch.Tensor
    legal_action_counts: torch.Tensor
    upload_done: torch.cuda.Event | None = None

    def arrays(self):
        return self.states.numpy(), self.legal_actions.numpy(), self.legal_action_counts.numpy()

    def wait_on(self, stream):
        stream.wait_event(self.upload_done)
        for tensor in (self.states, self.legal_actions, self.legal_action_counts):
            tensor.record_stream(stream)


@dataclass(slots=True)
class InferOutputBatch:
    batch_id: int
    values: torch.Tensor
    legal_probs: torch.Tensor


class InferInputBuffer:
    def __init__(self, batch_size, capacity=4, *, pin_memory=True):
        self.max_batch_size = batch_size
        # 与 Rust 的槽位布局一致，每行依次存放 states、actions、counts。
        state_bytes = batch_size * cfg.STATE_CHANNELS * cfg.SQUARES
        action_count = batch_size * MAX_MOVES
        stride = state_bytes + 2 * (action_count + batch_size)
        self.storage = torch.zeros((capacity, stride), dtype=torch.uint8, pin_memory=pin_memory)
        self.states = self.storage[:, :state_bytes].view(torch.int8).view(
            capacity, batch_size, cfg.STATE_CHANNELS, cfg.HEIGHT, cfg.WIDTH
        )
        moves = self.storage[:, state_bytes:].view(torch.int16)
        self.actions = moves[:, :action_count]
        self.counts = moves[:, action_count:]

    def __len__(self):
        return len(self.states)

    def _batch(self, index, batch_id, n, m):
        return InferInputBatch(
            batch_id, self.states[index, :n],
            self.actions[index, :m], self.counts[index, :n],
        )


class InferOutputBuffer:
    def __init__(self, batch_size, capacity=4, *, pin_memory=True):
        self.max_batch_size = batch_size
        stride = 4 * batch_size * (1 + MAX_MOVES)
        self.storage = torch.zeros((capacity, stride), dtype=torch.uint8, pin_memory=pin_memory)
        rows = self.storage.view(torch.float32)
        self.values = rows[:, :batch_size]
        self.legal_probs = rows[:, batch_size:]

    def __len__(self):
        return len(self.values)

    def _batch(self, index, batch_id, n, m):
        return InferOutputBatch(batch_id, self.values[index, :n], self.legal_probs[index, :m])
