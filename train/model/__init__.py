import config as cfg
from .base import BasePolicyValueNet
from .common import PolicyHead, ResidualBlock, WDLHead
from .hybrid import AttentionBlock, HybridPolicyValueNet, hybrid_attention_indices
from .resnet import PolicyValueNet

__all__ = [
    "BasePolicyValueNet",
    "PolicyHead",
    "ResidualBlock",
    "WDLHead",
    "AttentionBlock",
    "HybridPolicyValueNet",
    "hybrid_attention_indices",
    "PolicyValueNet",
    "build_model",
    "Model",
]

Model = PolicyValueNet | HybridPolicyValueNet


def build_model(config: cfg.ModelConfig) -> Model:
    if config.arch == "hybrid":
        return HybridPolicyValueNet(config.blocks, config.channels, config.num_heads, config.ffn_ratio)
    cls = BasePolicyValueNet if config.arch == "base" else PolicyValueNet
    return cls(config.blocks, config.channels)
