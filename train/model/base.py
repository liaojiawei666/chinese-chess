"""ResNet 基线，使用全连接层预测全部起终点组合。"""
from torch import nn

import config as cfg
from .resnet import PolicyValueNet


class LinearPolicyHead(nn.Sequential):
    def __init__(self, channels: int):
        super().__init__(
            nn.Conv2d(channels, 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * cfg.SQUARES, cfg.ACTION_SIZE),
        )


class BasePolicyValueNet(PolicyValueNet):
    arch = "base"
    policy_head_type = LinearPolicyHead
