import random
from typing import NamedTuple

import torch
from chess_engine import unpack_samples

from .position import state_to_features


class TrainingBatch(NamedTuple):
    states: torch.Tensor
    legal: torch.Tensor
    policy: torch.Tensor
    values: torch.Tensor

    @classmethod
    def from_samples(cls, rows, mirror_probability=0.0):
        flips = [random.random() < mirror_probability for _ in rows] if mirror_probability else None
        return cls(*map(torch.from_numpy, unpack_samples(rows, flips)))

    def to_features(self, device, dtype):
        return (state_to_features(self.states, device, dtype), self.legal.to(device),
                self.policy.to(device), self.values.to(device))
