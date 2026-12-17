import math

import torch
from einops import rearrange
from torch import nn

import config as cfg


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.relu(features + self.residual(features))


class PolicyHead(nn.Module):
    """分别提取起点和终点特征，用缩放点积为每对格子打分。"""

    def __init__(self, channels: int = cfg.HIDDEN_CHANNELS):
        super().__init__()
        self.origin = nn.Conv2d(channels, cfg.POLICY_CHANNELS, kernel_size=1)
        self.destination = nn.Conv2d(channels, cfg.POLICY_CHANNELS, kernel_size=1)
        self.scale = 1 / math.sqrt(cfg.POLICY_CHANNELS)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        origins = rearrange(self.origin(features), "b c h w -> b (h w) c")
        destinations = rearrange(self.destination(features), "b c h w -> b (h w) c")

        # i 是起点，j 是终点。展平后与 Rust 的 action = i * 90 + j 一致。
        scores = torch.einsum("b i c, b j c -> b i j", origins, destinations)
        return rearrange(scores, "b i j -> b (i j)") * self.scale


class WDLHead(nn.Module):
    """按行棋方视角输出胜、和、负三个 logits。"""

    def __init__(self, channels: int = cfg.HIDDEN_CHANNELS):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, cfg.VALUE_CHANNELS, kernel_size=1, bias=False),
            nn.BatchNorm2d(cfg.VALUE_CHANNELS),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(cfg.VALUE_CHANNELS * cfg.SQUARES, cfg.VALUE_HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(cfg.VALUE_HIDDEN_SIZE, 3),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


class PolicyValueNet(nn.Module):
    def __init__(self, blocks: int = cfg.RESIDUAL_BLOCKS, channels: int = cfg.HIDDEN_CHANNELS):
        super().__init__()
        self.input_block = nn.Sequential(
            nn.Conv2d(cfg.INPUT_CHANNELS, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.residual_blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.policy_head = PolicyHead(channels)
        self.wdl_head = WDLHead(channels)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.input_block(states)
        features = self.residual_blocks(features)
        return self.policy_head(features), self.wdl_head(features)
