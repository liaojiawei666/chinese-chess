import torch
from torch import nn

import config as cfg
from .common import PolicyHead, ResidualBlock, WDLHead


class PolicyValueNet(nn.Module):
    arch = "resnet"
    policy_head_type: type[nn.Module] = PolicyHead

    def __init__(self, blocks: int = cfg.RESIDUAL_BLOCKS, channels: int = cfg.HIDDEN_CHANNELS):
        super().__init__()
        self.config = cfg.ModelConfig(self.arch, blocks, channels)
        self.input_block = nn.Sequential(
            nn.Conv2d(cfg.INPUT_CHANNELS, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.residual_blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.policy_head = self.policy_head_type(channels)
        self.wdl_head = WDLHead(channels)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.input_block(states)
        features = self.residual_blocks(features)
        return self.policy_head(features), self.wdl_head(features)
