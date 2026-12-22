import math

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

import config as cfg
from .common import PolicyHead, ResidualBlock, WDLHead


def _build_rel_pos_index(height: int, width: int) -> torch.Tensor:
    """预计算 (H*W, H*W) 格子对的 2D 相对坐标查表索引。"""
    rows = torch.arange(height)
    cols = torch.arange(width)
    grid_r, grid_c = torch.meshgrid(rows, cols, indexing="ij")
    coords = torch.stack((grid_r.flatten(), grid_c.flatten()), dim=1)  # (N, 2)
    rel = coords[:, None, :] - coords[None, :, :]  # (N, N, 2)
    rel[:, :, 0] += height - 1
    rel[:, :, 1] += width - 1
    return rel[:, :, 0] * (2 * width - 1) + rel[:, :, 1]


def hybrid_attention_indices(blocks: int) -> set[int]:
    """返回混合主干中使用 AttentionBlock 的块索引集合。"""
    if blocks < 3:
        return {blocks - 1}
    return set(range(2, blocks, 3))


class AttentionBlock(nn.Module):
    """Pre-LN 1x1 卷积 QKV 多头自注意力（带 2D 相对位置偏置）+ FFN。"""

    def __init__(
        self,
        channels: int,
        num_heads: int = cfg.ATTENTION_HEADS,
        ffn_ratio: int = cfg.ATTENTION_FFN_RATIO,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) 必须能被 num_heads ({num_heads}) 整除")
        self.num_heads = num_heads
        self.norm1 = nn.GroupNorm(1, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

        rel_table_size = (2 * cfg.HEIGHT - 1) * (2 * cfg.WIDTH - 1)
        self.rel_pos_bias_table = nn.Parameter(torch.zeros(num_heads, rel_table_size))
        self.register_buffer(
            "rel_pos_index",
            _build_rel_pos_index(cfg.HEIGHT, cfg.WIDTH),
            persistent=False,
        )

        self.norm2 = nn.GroupNorm(1, channels)
        hidden = channels * ffn_ratio
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )

        proj_std = 0.02 * residual_scale
        nn.init.normal_(self.proj.weight, std=proj_std)
        nn.init.zeros_(self.proj.bias)
        nn.init.normal_(self.ffn[2].weight, std=proj_std)
        nn.init.zeros_(self.ffn[2].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        _, _, height, width = features.shape
        qkv = self.qkv(self.norm1(features))
        q, k, v = rearrange(
            qkv,
            "b (three nh hd) h w -> three b nh (h w) hd",
            three=3,
            nh=self.num_heads,
        )
        bias = self.rel_pos_bias_table[:, self.rel_pos_index].unsqueeze(0).to(dtype=q.dtype)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        attn = rearrange(attn, "b nh (h w) hd -> b (nh hd) h w", h=height, w=width)
        features = features + self.proj(attn)
        return features + self.ffn(self.norm2(features))


class HybridPolicyValueNet(nn.Module):
    """ResNet + Attention 替换版混合主干网络。"""

    def __init__(
        self,
        blocks: int = cfg.RESIDUAL_BLOCKS,
        channels: int = cfg.HIDDEN_CHANNELS,
        num_heads: int = cfg.ATTENTION_HEADS,
        ffn_ratio: int = cfg.ATTENTION_FFN_RATIO,
    ):
        super().__init__()
        self.config = cfg.ModelConfig("hybrid", blocks, channels, num_heads, ffn_ratio)
        self.input_block = nn.Sequential(
            nn.Conv2d(cfg.INPUT_CHANNELS, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, channels, cfg.HEIGHT, cfg.WIDTH))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        attn_indices = hybrid_attention_indices(blocks)
        residual_scale = 1.0 / math.sqrt(2 * blocks)
        self.blocks = nn.Sequential(
            *[
                AttentionBlock(
                    channels,
                    num_heads=num_heads,
                    ffn_ratio=ffn_ratio,
                    residual_scale=residual_scale,
                )
                if idx in attn_indices
                else ResidualBlock(channels)
                for idx in range(blocks)
            ]
        )
        self.policy_head = PolicyHead(channels)
        self.wdl_head = WDLHead(channels)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.input_block(states)
        features = features + self.pos_embed.to(dtype=features.dtype)
        features = self.blocks(features)
        return self.policy_head(features), self.wdl_head(features)
