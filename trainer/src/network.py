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

    def __init__(self):
        super().__init__()
        self.origin = nn.Conv2d(cfg.HIDDEN_CHANNELS, cfg.POLICY_CHANNELS, kernel_size=1)
        self.destination = nn.Conv2d(cfg.HIDDEN_CHANNELS, cfg.POLICY_CHANNELS, kernel_size=1)
        self.scale = 1 / math.sqrt(cfg.POLICY_CHANNELS)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        origins = rearrange(self.origin(features), "b c h w -> b (h w) c")
        destinations = rearrange(self.destination(features), "b c h w -> b (h w) c")

        # i 是起点，j 是终点。展平后与 Rust 的 action = i * 90 + j 一致。
        scores = torch.einsum("b i c, b j c -> b i j", origins, destinations)
        return rearrange(scores, "b i j -> b (i j)") * self.scale


class WDLHead(nn.Module):
    """按行棋方视角输出胜、和、负三个 logits。"""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(cfg.HIDDEN_CHANNELS, cfg.VALUE_CHANNELS, kernel_size=1, bias=False),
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
    def __init__(self):
        super().__init__()
        self.input_block = nn.Sequential(
            nn.Conv2d(cfg.INPUT_CHANNELS, cfg.HIDDEN_CHANNELS, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(cfg.HIDDEN_CHANNELS),
            nn.ReLU(),
        )
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(cfg.HIDDEN_CHANNELS) for _ in range(cfg.RESIDUAL_BLOCKS)]
        )
        self.policy_head = PolicyHead()
        self.wdl_head = WDLHead()

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.input_block(states)
        features = self.residual_blocks(features)
        return self.policy_head(features), self.wdl_head(features)


def estimate_network_cost(
    model: PolicyValueNet,
    *,
    dtype: torch.dtype = torch.bfloat16,
    infer_batch_size: int = cfg.InferenceConfig.batch_size,
    train_batch_size: int | None = None,
) -> dict[str, int | float]:
    """静态估算网络开销，不执行前向。显存不含框架缓存、算子工作区和网络外的数据。"""
    if train_batch_size is None:
        train_batch_size = cfg.TRAIN_BATCH_SIZE
    squares = cfg.SQUARES
    parameters = sum(p.numel() for p in model.parameters())
    element_bytes = dtype.itemsize
    stem = model.input_block[0]
    channels = stem.out_channels
    policy_channels = model.policy_head.origin.out_channels
    value_channels = model.wdl_head.layers[0].out_channels
    value_hidden = model.wdl_head.layers[4].out_features

    # 本网络的卷积都保持棋盘尺寸。策略头还要计算所有起终点对的点积。
    macs = squares * squares * policy_channels
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            macs += squares * layer.weight.numel()
        elif isinstance(layer, nn.Linear):
            macs += layer.weight.numel()

    # 推理只保留当前算子需要的张量，按各阶段同时存活的主要张量估算。
    inputs = squares * stem.in_channels
    features = squares * channels
    policy = squares * squares
    value = squares * value_channels
    infer_elements = inputs + max(
        3 * features,  # 残差连接、分支输入和输出
        features + 2 * squares * policy_channels + 2 * policy,  # 点积及缩放
        features + policy + 2 * value,
    )

    # 训练为反向传播保留卷积输出和激活，每个残差块包含两组卷积。
    train_elements = (
        inputs + (2 + 4 * len(model.residual_blocks)) * features
        + 2 * squares * policy_channels + policy
        + 2 * value + value_hidden + 3
    )
    infer_fixed = parameters * element_bytes
    train_fixed = parameters * 4 * 4  # FP32 参数、梯度、AdamW 一阶和二阶矩
    infer_sample = infer_elements * element_bytes
    train_sample = train_elements * element_bytes
    mib = 1024 ** 2
    return {
        "parameters": parameters,
        "input_kib": inputs * element_bytes / 1024,
        "infer_flops_per_sample": 2 * macs,
        "train_flops_per_sample": 6 * macs,  # 前向、输入梯度、权重梯度
        "infer_fixed_mib": infer_fixed / mib,
        "train_fixed_mib": train_fixed / mib,
        "infer_mib_per_sample": infer_sample / mib,
        "train_mib_per_sample": train_sample / mib,
        "infer_batch_mib": (infer_fixed + infer_sample * infer_batch_size) / mib,
        "train_batch_mib": (train_fixed + train_sample * train_batch_size) / mib,
        "infer_batch_flops": 2 * macs * infer_batch_size,
        "train_batch_flops": 6 * macs * train_batch_size,
    }
